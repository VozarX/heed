"""place_on, place_at, push_to in the simulator (ground truth), plus the camera checks on a fake model."""
import numpy as np
import pytest

from smartarm.core import FailureCode, Relation, check_camera, check_truth
from smartarm.hardware.sim_arm import SimArm
from smartarm.perception.worldmodel import WorldModel
from smartarm.skills import ClassicalSkills


@pytest.fixture(scope="module")
def rig():
    with SimArm() as arm:
        yield arm, ClassicalSkills(arm)


def scene(rig, seed, keep=()):
    """A fresh layout with every object not in `keep` parked at the far side, out of the way of the arm's fan."""
    arm, sk = rig
    arm.world.reset(seed)
    sk.recover({})
    sk._miss.clear()
    far = [(0.40, -0.28), (0.40, 0.28), (0.45, 0.0), (0.45, -0.15), (0.45, 0.15), (0.38, 0.0)]
    for name, (x, y) in zip([n for n in arm.world.object_cfg if n not in keep], far):
        arm.world.put_object(name, x, y)
    arm.world.step(0.4)
    return arm, sk


def pick_ok(sk, name):
    """The pick skill misses now and then (about 1 in 12, phase 1 results); a second try uses another jaw direction. These tests are about placing."""
    r = sk.pick({"object": name})
    if not r.succeeded and r.failure_code is FailureCode.GRASP_MISSED:
        sk.recover({})
        r = sk.pick({"object": name})
    assert r.succeeded, r.to_text()


# ---- place_on ---------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [102, 103, 104])
def test_blocks_stack_three_high(rig, seed):
    arm, sk = scene(rig, seed, keep=("blue_block", "green_block", "purple_block"))
    pick_ok(sk, "green_block")
    r = sk.place_on({"target": "blue_block"})
    assert r.succeeded, r.to_text()
    pick_ok(sk, "purple_block")
    r = sk.place_on({"target": "green_block"})
    assert r.succeeded, r.to_text()
    w = arm.world
    assert check_truth(Relation("on", "green_block", "blue_block"), w)[0] and check_truth(Relation("on", "purple_block", "green_block"), w)[0]
    z = w.object_poses()["purple_block"].position[2]
    assert abs(z - (0.015 + 2 * 0.03)) < 0.006            # the third block's centre is two block-heights above its resting height
    assert not check_truth(Relation("on", "purple_block", "table"), w)[0]


def test_place_on_reports_missing_pieces(rig):
    arm, sk = scene(rig, 102, keep=("blue_block", "green_block"))
    assert sk.place_on({"target": "blue_block"}).failure_code is FailureCode.ERROR            # nothing held
    pick_ok(sk, "green_block")
    real, sk.plan_locate = sk.plan_locate, (lambda name: None)
    try:
        assert sk.place_on({"target": "blue_block"}).failure_code is FailureCode.NOT_DETECTED
    finally:
        sk.plan_locate = real
    sk.recover({})


def _heights(arm, name, run):
    """The object's height at every step while `run` does something."""
    w, out, real = arm.world, [], arm.world.step
    def step(*a, **k):
        r = real(*a, **k)
        out.append(float(w.object_poses()[name].position[2]))
        return r
    w.step = step
    try:
        return run(), out
    finally:
        w.step = real


@pytest.mark.parametrize("how", ["place_on", "recover"])
def test_an_object_is_put_down_on_the_table_never_dropped(rig, how):
    arm, sk = scene(rig, 102, keep=("blue_block", "green_block"))
    pick_ok(sk, "green_block")
    r, z = _heights(arm, "green_block", (lambda: sk.place_on({"target": "table"})) if how == "place_on" else (lambda: sk.recover({})))
    assert r.succeeded, r.to_text()
    w = arm.world
    assert check_truth(Relation("on", "green_block", "table"), w)[0] and sk.held is None
    falls = [a - b for a, b in zip(z, z[1:])]
    assert max(falls) < 0.02                                   # one 30 Hz step: a fall from the carrying height moves far more than this
    assert min(np.linalg.norm(w.object_poses()["green_block"].position[:2] - w.object_poses()["blue_block"].position[:2]), 1) > 0.05


# ---- place_at -------------------------------------------------------------------------------
@pytest.mark.parametrize("name,region", [("apple", "left_half"), ("orange", "right_half"), ("banana", "left_half")])
def test_place_at_puts_an_object_in_a_free_spot_of_the_region(rig, name, region):
    arm, sk = scene(rig, 104, keep=(name, "blue_block"))
    arm.world.put_object(name, 0.22, 0.02)                 # a spot the pick skill handles for every shape
    arm.world.put_object("blue_block", 0.26, -0.10)
    arm.world.step(0.4)
    pick_ok(sk, name)
    r = sk.place_at({"region": region})
    assert r.succeeded, r.to_text()
    assert check_truth(Relation("in_region", name, region), arm.world)[0]


def test_place_at_says_so_when_the_region_is_unknown_or_full(rig):
    arm, sk = scene(rig, 104, keep=("apple",))
    pick_ok(sk, "apple")
    assert sk.place_at({"region": "moon"}).failure_code is FailureCode.ERROR
    assert sk.place_at({}).failure_code is FailureCode.ERROR
    real, sk._others = sk._others, (lambda name: [(np.array([x, y]), 0.03) for x in np.arange(0.0, 0.5, 0.04) for y in np.arange(-0.4, 0.4, 0.04)])
    try:
        assert sk.place_at({"region": "left_half"}).failure_code is FailureCode.COLLISION
    finally:
        sk._others = real
    sk.recover({})


@pytest.mark.parametrize("seed", [102, 104])
def test_aligned_row_along_x(rig, seed):
    arm, sk = scene(rig, seed, keep=("blue_block", "green_block", "purple_block"))
    for n, xy in (("purple_block", (0.26, 0.09)), ("green_block", (0.26, -0.10)), ("blue_block", (0.22, -0.06))):   # off the line
        arm.world.put_object(n, *xy)
    arm.world.step(0.4)
    objs = ["purple_block", "green_block", "blue_block"]
    for k, o in enumerate(objs):
        pick_ok(sk, o)
        r = sk.place_at({"align": {"axis": "x", "index": k, "objs": objs}})
        assert r.succeeded, r.to_text()
    assert check_truth(Relation("aligned", objs=tuple(objs), axis="x"), arm.world)[0]
    assert not check_truth(Relation("aligned", objs=tuple(reversed(objs)), axis="x"), arm.world)[0]


def test_line_spots_are_reachable_and_apart(rig):
    _arm, sk = rig
    for axis in ("x", "y"):
        spots = [sk.line_spot({"axis": axis, "index": k, "objs": ["a", "b", "c"]}, "blue_block") for k in range(3)]
        assert all(sk.in_reach(s) for s in spots), (axis, spots)
        assert all(np.linalg.norm(a - b) >= 0.05 for a, b in zip(spots, spots[1:]))


# ---- push_to -----------------------------------------------------------------------------------
def test_push_to_slides_a_flat_object_into_a_region(rig):
    arm, sk = scene(rig, 104, keep=("blue_block",))
    arm.world.put_object("blue_block", 0.26, 0.04)       # in the left half, clear of the containers; the right half is 9 cm away
    arm.world.step(0.3)
    assert not check_truth(Relation("in_region", "blue_block", "right_half"), arm.world)[0]
    r = sk.push_to({"object": "blue_block", "region": "right_half"})
    assert r.succeeded, r.to_text()
    assert check_truth(Relation("in_region", "blue_block", "right_half"), arm.world)[0]


def test_push_to_is_a_no_op_when_already_there(rig):
    arm, sk = scene(rig, 104, keep=("blue_block",))
    arm.world.put_object("blue_block", 0.22, -0.12)
    arm.world.step(0.3)
    r = sk.push_to({"object": "blue_block", "region": "right_half"})
    assert r.succeeded and "already" in r.visual_diff
    assert sk.push_to({"object": "blue_block", "region": "moon"}).failure_code is FailureCode.ERROR


# ---- camera checks (a fake model: no rendering) ----------------------------------------------
class FakeCand:
    def __init__(self, label, x, y, top=0.03):
        self.label, self.centroid, self.top_z = label, np.array([x, y, top / 2]), top
        self.mask = np.ones((5, 5), bool)


class FakeView(WorldModel):
    """A WorldModel whose snapshot is a fixed list of table candidates."""

    def __init__(self, world, cands):
        self.world, self.cands = world, cands
        self.top, self.xy, self.stack, self.area = {}, {}, {}, {}
        self._snap = None

    def snapshot(self):
        return None, self.cands, {}


def test_camera_in_region_and_aligned(world):
    m = FakeView(world, [FakeCand("apple", 0.2, -0.15), FakeCand("a", 0.17, 0.0), FakeCand("b", 0.225, 0.004), FakeCand("c", 0.28, -0.003)])
    assert check_camera(Relation("in_region", "apple", "right_half"), m)[0]
    assert not check_camera(Relation("in_region", "apple", "left_half"), m)[0]
    assert not check_camera(Relation("in_region", "ghost", "left_half"), m)[0]                 # not seen
    assert check_camera(Relation("aligned", objs=("a", "b", "c"), axis="x"), m)[0]
    assert not check_camera(Relation("aligned", objs=("c", "b", "a"), axis="x"), m)[0]


def test_camera_on_needs_the_stack_to_reach_its_full_height(world):
    base = FakeCand("blue_block", 0.2, 0.0, 0.03)
    m = FakeView(world, [base, FakeCand("green_block", 0.2, 0.1, 0.03), FakeCand("purple_block", 0.2, -0.1, 0.03)])
    m.snapshot()
    for c in m.cands:                                    # what the camera saw before anything was stacked
        m.top[c.label], m.xy[c.label] = c.top_z, c.centroid[:2]
    m.cands = [FakeCand("blue_block", 0.2, 0.0, 0.06)]    # green is now on blue: one blob, two blocks high
    assert m.confirm_on("green_block", "blue_block")
    assert check_camera(Relation("on", "green_block", "blue_block"), m)[0]
    assert not check_camera(Relation("on", "purple_block", "green_block"), m)[0]             # never stacked
    m.cands = [FakeCand("blue_block", 0.2, 0.0, 0.06)]
    assert not m.confirm_on("purple_block", "green_block")                                   # the blob is only 2 high: purple is missing
    m.cands = [FakeCand("blue_block", 0.2, 0.0, 0.09)]
    assert m.holds_on("purple_block", "green_block")[0]                                      # 3 high now
    assert not check_camera(Relation("on", "purple_block", "table"), m)[0]


# ---- camera only (oracle names: isolates the skills and the camera checks from the namer) -----------------------
def camera_scene(rig, seed):
    from smartarm.evaluation import _camera_stack

    arm, _sk = scene(rig, seed, keep=("blue_block", "green_block", "purple_block"))
    for n, xy in (("purple_block", (0.26, 0.09)), ("green_block", (0.26, -0.10)), ("blue_block", (0.22, -0.06))):
        arm.world.put_object(n, *xy)
    arm.world.step(0.4)
    sk, _model, ex = _camera_stack(arm, arm.world, {"namer": "oracle"})
    sk.recover({})
    return arm.world, sk, ex


def goal_of(w, d):
    from smartarm.core import GoalGraph

    return GoalGraph.from_dict(d, set(w.object_cfg), set(w.containers), set(w.regions))


@pytest.mark.parametrize("seed", [102, 103])
def test_camera_only_tower_of_three(rig, seed):
    w, sk, ex = camera_scene(rig, seed)
    g = goal_of(w, {"version": 2, "goal": [{"rel": "on", "obj": "purple_block", "to": "green_block"},
                                           {"rel": "on", "obj": "green_block", "to": "blue_block"}], "order": [[1, 0]]})
    rep = ex.run(g)
    assert rep.success, rep.summary()
    assert check_truth(Relation("on", "green_block", "blue_block"), w)[0] and check_truth(Relation("on", "purple_block", "green_block"), w)[0]
    assert sk.truth_reads == 0                            # never read the true pose


def test_camera_only_region_and_row(rig):
    w, sk, ex = camera_scene(rig, 102)
    rep = ex.run(goal_of(w, {"version": 2, "goal": [{"rel": "in_region", "obj": "blue_block", "to": "left_half"}]}))
    assert rep.success and check_truth(Relation("in_region", "blue_block", "left_half"), w)[0]
    objs = ["purple_block", "green_block"]
    rep = ex.run(goal_of(w, {"version": 2, "goal": [{"rel": "aligned", "objs": objs, "axis": "x"}]}))
    assert rep.success, rep.summary()
    assert check_truth(Relation("aligned", objs=tuple(objs), axis="x"), w)[0] and sk.truth_reads == 0


def test_camera_check_notices_when_a_stacked_block_is_knocked_off(rig):
    w, sk, ex = camera_scene(rig, 102)
    rep = ex.run(goal_of(w, {"version": 2, "goal": [{"rel": "on", "obj": "green_block", "to": "blue_block"}]}))
    assert rep.success
    sk.recover({})
    w.put_object("green_block", 0.26, -0.10)               # knock it off again: the camera must see the relation is no longer true
    w.step(0.4)
    assert ex.state.holds(Relation("on", "green_block", "blue_block")) == (False, 0.8)


# ---- a flat card, and push_to from the camera ------------------------------------------------------------------
def test_push_to_moves_a_flat_card(rig):
    from smartarm.sim.novel import novel_config
    from smartarm.sim.world import SimWorld

    w = SimWorld(novel_config())
    with SimArm(world=w) as arm:
        sk = ClassicalSkills(arm)
        for xy in ((0.26, 0.04), (0.22, 0.03)):               # the second one slides short and needs the second sweep
            w.reset(1, ["card"])
            sk.recover({})
            w.put_object("card", *xy, yaw=0.4)
            w.step(0.4)
            r = sk.push_to({"object": "card", "region": "right_half"})
            assert r.succeeded, r.to_text()
            assert check_truth(Relation("in_region", "card", "right_half"), w)[0]


def test_camera_only_push_to(rig):
    from smartarm.evaluation import _camera_stack

    arm, _ = scene(rig, 102, keep=("blue_block",))
    arm.world.put_object("blue_block", 0.26, 0.04)
    arm.world.step(0.4)
    sk, _model, ex = _camera_stack(arm, arm.world, {"namer": "oracle"})
    sk.recover({})
    r = sk.push_to({"object": "blue_block", "region": "right_half"})
    assert r.succeeded, r.to_text()
    assert check_truth(Relation("in_region", "blue_block", "right_half"), arm.world)[0] and sk.truth_reads == 0
