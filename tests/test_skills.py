"""Scripted pick/place against the simulator. Each test runs a few seconds of physics."""
import math

import mujoco
import numpy as np
import pytest

from smartarm.core import FailureCode
from smartarm.hardware.sim_arm import SimArm
from smartarm.skills import ClassicalSkills


@pytest.fixture(scope="module")
def rig():
    with SimArm() as arm:
        yield arm, ClassicalSkills(arm)


def fresh(rig, seed):
    arm, sk = rig
    arm.world.reset(seed)
    sk.recover({})
    return arm, sk


@pytest.mark.parametrize("name", ["blue_block", "orange", "banana", "apple"])
def test_pick_and_place_each_kind_of_object(rig, name):
    """One of each shape (box, ball, capsule): picked, carried and left inside its goal container."""
    arm, sk = fresh(rig, 100)
    goal = arm.world.object_cfg[name]["goal"]
    assert not arm.world.is_in_container(name, goal)
    r = sk.pick({"object": name})
    assert r.succeeded, r.to_text()
    assert r.post[f"in_gripper({name})"][0]
    p = sk.place({"container": goal})
    assert p.succeeded, p.to_text()
    assert arm.world.is_in_container(name, goal)


def test_missing_object_is_reported_not_guessed(rig):
    arm, sk = fresh(rig, 100)
    real, sk.locate = sk.locate, (lambda name: None)
    try:
        r = sk.pick({"object": "apple"})
    finally:
        sk.locate = real
    assert r.failure_code is FailureCode.NOT_DETECTED


def test_place_without_holding_anything_is_an_error(rig):
    arm, sk = fresh(rig, 100)
    r = sk.place({"container": "bowl"})
    assert not r.succeeded and r.failure_code is FailureCode.ERROR


def test_neighbours_in_the_way_give_a_collision_not_a_bad_grasp(rig):
    """Surround a block with objects just outside its faces: every approach direction is blocked."""
    arm, sk = fresh(rig, 100)
    w = arm.world
    m, d = w.model, w.data
    target = sk.locate("blue_block")
    ring = ["apple", "orange", "green_block", "purple_block"]
    for k, other in enumerate(ring):
        a = target.yaw + k * math.pi / 2
        pos = target.position + 0.05 * np.array([math.cos(a), math.sin(a), 0])
        adr = m.jnt_qposadr[m.body_jntadr[m.body(f"obj_{other}").id]]
        d.qpos[adr:adr + 3] = [pos[0], pos[1], w.object_cfg[other]["_rest_z"] + 0.001]
        d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    r = sk.pick({"object": "blue_block"})
    assert r.failure_code is FailureCode.COLLISION, r.to_text()
    assert "blocked" in r.visual_diff
    assert arm.get_joint_state().position[5] > arm.gripper_closed + 0.5  # it never closed on anything


def test_pads_are_what_touches_objects(rig):
    """Regression for the scene: jaw meshes must not collide with objects (their convex hulls fill the gap)."""
    arm, _ = rig
    m = arm.world.model
    pads = {m.geom(g).name for g in range(m.ngeom) if m.geom(g).name.endswith("_pad")}
    assert pads == {"gripper_pad", "moving_jaw_so101_v1_pad"}
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.body(m.geom_bodyid[g]).name in (
            "gripper", "moving_jaw_so101_v1",
        ):
            assert m.geom_contype[g] in (0, 2), "a jaw mesh can collide with objects"


def test_nudge_frees_a_blocked_block(rig):
    """Seed 129 (layouts changed when the banana became a capsule chain; was seed 105): the green block is too close to a neighbour to grasp; one nudge makes it pickable."""
    arm, sk = fresh(rig, 129)
    first = sk.pick({"object": "green_block"})
    assert first.failure_code is FailureCode.COLLISION, first.to_text()
    sk.recover({})
    n = sk.nudge({"object": "green_block"})
    assert n.succeeded, n.to_text()
    moved = np.linalg.norm(np.array(n.pose_after[:2]) - np.array(n.pose_before[:2]))
    assert 0.015 < moved < 0.12
    sk.recover({})
    assert sk.pick({"object": "green_block"}).succeeded


def test_nudge_reports_when_no_push_helps(rig):
    """Seed 120: no 3.5-5 cm push makes the blue block graspable; nudge says so and does not move the arm."""
    arm, sk = fresh(rig, 120)
    q0 = arm.get_joint_targets().copy()
    n = sk.nudge({"object": "blue_block"})
    assert not n.succeeded and n.failure_code is FailureCode.COLLISION
    assert np.allclose(arm.get_joint_targets(), q0)


def test_capsule_yaw_follows_long_axis():
    """Regression: the banana's long axis is the body's x axis, so its heading must follow the body yaw."""
    import math
    from smartarm.skills.ground_truth import yaw_of
    for deg in (-150, -40, 0, 70, 130):
        h = math.radians(deg) / 2
        q = [math.cos(h), 0.0, 0.0, math.sin(h)]          # pure rotation about world z
        assert abs((yaw_of(q, "capsule") - math.radians(deg) + math.pi) % (2 * math.pi) - math.pi) < 1e-6
