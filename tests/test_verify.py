"""1.7.5 verify, retry, singulate: a lift is judged by looking again, a miss is retried another way, touching objects are pushed apart."""
import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from smartarm.core import FailureCode
from smartarm.hardware.sim_arm import SimArm
from smartarm.perception import GenericLocator, SamRefiner, SelfLabelLog, SimPromptSegmenter
from smartarm.skills import ClassicalSkills


@pytest.fixture(scope="module")
def arm():
    with SimArm() as a:
        yield a


def rig(arm, tmp_path=None, **kw):
    w = arm.world
    planner = GenericLocator(w)
    log = SelfLabelLog(tmp_path) if tmp_path is not None else None
    return ClassicalSkills(arm, plan_locate=planner, scanner=GenericLocator(w), label_log=log, **kw)


def fresh(arm, sk, seed):
    arm.world.reset(seed)
    sk.recover({})


def test_lift_is_judged_by_a_rescan_and_agrees_with_ground_truth(arm, tmp_path):
    sk = rig(arm, tmp_path)
    for name in ("banana", "blue_block", "apple"):
        fresh(arm, sk, 101)
        r = sk.pick({"object": name})
        assert r.succeeded and "blob gone" in r.visual_diff, (name, r.visual_diff)
        assert sk.last_verdict == {"held": True, "truth": True}
        assert sk.held is not None and sk.held.name == name


def test_every_verified_lift_is_saved_as_a_self_labelled_example(arm, tmp_path):
    sk = rig(arm, tmp_path)
    fresh(arm, sk, 102)
    assert sk.pick({"object": "banana"}).succeeded
    (path,) = sorted(tmp_path.glob("*.npz"))
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    assert meta["kind"] == "lift" and meta["name"] == "banana"
    assert z["rgb"].shape[:2] == z["depth"].shape == z["mask"].shape and z["mask"].sum() > 100
    assert path.name.startswith("00000_lift_banana")


def test_a_blob_left_on_the_table_means_not_held(arm):
    class Sees:                                               # a scanner that still sees something where the object stood
        def __init__(self, where, top=0.04):
            self.where, self.top = where, top

        def scan(self):
            return None, [SimpleNamespace(centroid=np.array([*self.where, 0.02]), top_z=self.top)]
    sk = rig(arm)
    est = SimpleNamespace(position=np.array([0.2, 0.05, 0.02]), half_height=0.02)
    sk.scanner = Sees((0.2, 0.06))
    assert sk._verify_lift(est, True) == (False, False)
    sk.scanner = Sees((0.2, 0.05), top=0.12)               # the lifted object hangs right above its old spot: not a blob left behind
    assert sk._verify_lift(est, True) == (True, True)
    sk.scanner = Sees((0.3, -0.1))
    assert sk._verify_lift(est, True) == (True, True)
    assert sk._verify_lift(est, False) == (False, None)       # jaws closed on nothing: no scan needed


def test_after_a_miss_the_next_grasp_uses_a_different_jaw_direction(arm):
    w = arm.world
    sk = rig(arm)
    good = sk._plan_locate

    class Wrong:                                              # first look is 25 mm off: the jaws close on air
        def __init__(self):
            self.calls = 0
            self.last_frame, self.last_candidates = None, None

        def __call__(self, name):
            e = good(name)
            self.calls += 1
            if self.calls == 1:
                e = dataclasses.replace(e, position=e.position + np.array([0.025, 0.0, 0.0]))
            return e
    sk._plan_locate = Wrong()
    fresh(arm, sk, 101)
    r1 = sk.pick({"object": "blue_block"})
    assert not r1.succeeded and r1.failure_code == FailureCode.GRASP_MISSED
    az1 = sk.last_az
    assert sk._miss["blue_block"][0] == 1
    sk.recover({})
    r2 = sk.pick({"object": "blue_block"})
    assert r2.succeeded and sk.last_az is not None
    assert abs((sk.last_az - az1 + math.pi) % (2 * math.pi) - math.pi) > math.radians(12)     # not the direction that just missed
    assert "blue_block" not in sk._miss                                                       # success clears the memory


def test_self_label_log_numbers_files_and_keeps_a_margin(tmp_path):
    m = np.zeros((60, 80), bool)
    m[20:30, 30:50] = True
    cand = SimpleNamespace(mask=m, centroid=np.array([0.2, 0.0, 0.02]), top_z=0.03, yaw=0.5, length=0.04, width=0.02,
                           sources={"depth"}, label=None, ambiguous=False)
    frame = SimpleNamespace(rgb=np.zeros((60, 80, 3), np.uint8), depth=np.ones((60, 80), np.float32))
    log = SelfLabelLog(tmp_path, margin=4)
    p0, p1 = log.save("lift", "a", frame, cand), log.save("push", "b", frame, cand, free_gap_mm=17)
    assert p0.name.startswith("00000_") and p1.name.startswith("00001_push_b")
    z = np.load(p1)
    assert list(z["box"]) == [26, 16, 54, 34] and z["mask"].shape == (18, 28) and json.loads(str(z["meta"]))["free_gap_mm"] == 17
    assert SelfLabelLog(tmp_path).count == 2                  # a new log continues the numbering


def touching_pair(w):
    w.reset(100)
    for i, n in enumerate(("apple", "orange", "banana", "purple_block")):
        w.put_object(n, 1.0 + 0.3 * i, 1.0, -0.2, 0.0)       # off the table
    th = math.radians(53)
    w.put_object("blue_block", 0.175, -0.028, None, th)
    w.put_object("green_block", 0.175 + 0.0302 * math.cos(th), -0.028 + 0.0302 * math.sin(th), None, th)


def test_touching_blocks_are_flagged_pushed_apart_and_then_picked(arm, tmp_path):
    w = arm.world
    scanner = GenericLocator(w, refiner=SamRefiner(SimPromptSegmenter(w)))
    sk = ClassicalSkills(arm, plan_locate=GenericLocator(w), scanner=scanner, label_log=SelfLabelLog(tmp_path))
    touching_pair(w)
    sk.recover({})
    _f, cands = scanner.scan()
    assert len(cands) == 1 and cands[0].ambiguous and len(cands[0].parts) == 2        # one cluster, known to be two objects
    res = sk.singulate()
    assert res.succeeded, res.visual_diff
    sk.recover({})
    _f, after = scanner.scan()
    assert len(after) == 2 and not any(c.ambiguous for c in after)
    p = w.object_poses()
    assert np.linalg.norm(p["blue_block"].position[:2] - p["green_block"].position[:2]) > 0.05
    for name in ("blue_block", "green_block"):
        assert sk.pick({"object": name}).succeeded, name
        sk.recover({})
        w.put_object(name, 0.45, -0.25, None, 0.0)
    assert [f.name.split("_")[1] for f in sorted(tmp_path.glob("*.npz"))].count("push") == 1      # the push was logged too


def test_singulate_leaves_a_clear_table_alone(arm):
    w = arm.world
    sk = ClassicalSkills(arm, plan_locate=GenericLocator(w), scanner=GenericLocator(w, refiner=SamRefiner(SimPromptSegmenter(w))))
    w.reset(100)
    sk.recover({})
    r = sk.singulate()
    assert r.succeeded and "nothing touches" in r.visual_diff


def test_no_push_is_planned_towards_walls_or_out_of_reach(arm):
    sk = rig(arm)
    near_bin = SimpleNamespace(parts=[np.array([0.16, 0.085]), np.array([0.19, 0.085])])      # beside the bin wall at y = 0.1
    plans = sk.plan_separation(near_bin, [], half_width=0.015)
    for point, d, gap in plans:
        land = point + sk.push_distance * d
        assert gap >= 0.004 and sk.in_reach(land)
    far = SimpleNamespace(parts=[np.array([0.45, 0.28]), np.array([0.48, 0.28])])             # out of reach: nothing to plan
    assert sk.plan_separation(far, [], half_width=0.015) == []
