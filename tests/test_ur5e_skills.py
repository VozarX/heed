"""Row 5.2: the scripted pick and place on the UR5e + 2F-85 scene (arm profile `ur5e`). Each test runs a few seconds of physics."""
import math

import numpy as np
import pytest

from smartarm.config import load_config
from smartarm.hardware.sim_arm import SimArm
from smartarm.kinematics import ArmKinematics
from smartarm.skills import ClassicalSkills


@pytest.fixture(scope="module")
def rig():
    with SimArm(cfg=load_config(arm="ur5e")) as arm:
        yield arm, ClassicalSkills(arm)


def fresh(rig, seed):
    arm, sk = rig
    arm.world.reset(seed)
    sk.recover({})
    return arm, sk


def test_ik_reaches_the_table_straight_down():
    cfg = load_config(arm="ur5e")
    with SimArm(cfg=cfg) as arm:
        kin = ArmKinematics.from_cfg(arm.world.model, cfg)
        assert len(kin.qadr) == 5                      # pan, lift, elbow, wrist 1, wrist 2; wrist 3 is the roll
        for xy in ([0.30, 0.20], [0.45, -0.40], [0.60, 0.0], [0.30, -0.25]):
            sol = kin.solve_top_down(np.array([*xy, 0.05]))
            assert sol is not None, xy
            assert sol[1] < 1.0                        # degrees of tilt
            tip, axis = kin.tip_and_axis(sol[0])
            assert np.allclose(tip, [*xy, 0.05], atol=0.002)
            assert axis[2] < -0.999


def test_gripper_model_matches_the_scene(rig):
    arm, sk = fresh(rig, 100)
    assert 78 < sk._max_gap_mm() < 85                  # the 2F-85 opens to about 8 cm in the model
    assert math.isclose(sk._gap_mm(sk._q_for_gap(40.0)), 40.0, abs_tol=0.5)
    assert 0.004 <= sk.jaw_clearance < 0.012
    # a 44 mm apple needs less than a full opening; a wider gap means a smaller joint value for this gripper
    class E:                                            # minimal estimate: only the width matters here
        half_width = 0.022
    assert 0.0 < sk._opening_for(E()) < 1.0


@pytest.mark.parametrize("name,seed", [("blue_block", 100), ("orange", 100), ("apple", 1001), ("banana", 1000)])
def test_pick_and_place_each_kind_of_object(rig, name, seed):
    """Box, two balls and the thin capsule: picked, carried and left inside the goal container."""
    arm, sk = fresh(rig, seed)
    goal = arm.world.object_cfg[name]["goal"]
    r = sk.pick({"object": name})
    assert r.succeeded, r.to_text()
    p = sk.place({"container": goal})
    assert p.succeeded, p.to_text()
    assert arm.world.is_in_container(name, goal)
