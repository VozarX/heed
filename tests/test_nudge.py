import numpy as np

from smartarm.config import load_config
from smartarm.hardware.sim_arm import SimArm
from smartarm.marking import jitter_mask, mark_target
from smartarm.nudge import Nudger


def test_nudge_moves_the_motors_but_not_the_recorded_target():
    with SimArm(cfg=load_config(arm="ur5e")) as arm:
        arm.world.reset(2000)
        arm.stop()
        n = Nudger(arm, std=0.1, seed=1, min_height=-10.0, require_open=False, rate=100.0)
        n.start(floor=0.0)
        q = arm.get_joint_targets()
        for _ in range(30):
            arm.set_joint_targets(q)
            arm.wait(1 / 30)
        ctrl = arm.world.data.ctrl[arm.world.arm_act] / arm.world.ctrl_scale
        assert np.allclose(arm.get_joint_targets(), q)                 # the action label stays clean
        assert np.abs(ctrl - q)[:3].max() > 0.01 and np.allclose(ctrl[3:], q[3:])
        n.stop()
        arm.set_joint_targets(q)
        arm.wait(1 / 30)                                               # the motors glide to a new target over one control period
        assert np.allclose(arm.world.data.ctrl[arm.world.arm_act] / arm.world.ctrl_scale, q)


def test_no_nudge_near_the_table():
    with SimArm(cfg=load_config(arm="ur5e")) as arm:
        arm.world.reset(2000)
        arm.stop()
        n = Nudger(arm, std=0.1, seed=1, min_height=10.0, require_open=False, rate=100.0)
        n.start(floor=0.0)
        for _ in range(10):
            arm.set_joint_targets(arm.get_joint_targets())
            arm.wait(1 / 30)
        assert n.peak == 0.0


def test_mark_tints_only_the_masked_pixels_and_keeps_small_objects():
    rgb = np.zeros((40, 40, 3), np.uint8)
    mask = np.zeros((40, 40), bool)
    mask[10:13, 10:13] = True
    out = mark_target(rgb, mask)
    assert out[mask][:, 0].min() > 100 and out[~mask].max() == 0
    assert all(jitter_mask(mask, s).sum() >= mask.sum() for s in range(20))
