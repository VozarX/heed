import numpy as np
import pytest

from smartarm.hardware.sim_arm import SimArm
from smartarm.kinematics import ArmKinematics


@pytest.fixture()
def arm():
    a = SimArm()
    yield a
    a.close()


def test_move_reaches_target(arm):
    kin = ArmKinematics(arm.world.model)
    target = np.array([0.18, 0.05, 0.08])
    q4, tilt = kin.solve_top_down(target)
    arm.move_to_joints(np.concatenate([q4, [0.0, arm.gripper_open]]))
    arm.wait(0.5)
    assert np.linalg.norm(arm.get_ee_pose().position - target) < 0.01
    assert tilt < 20


def test_targets_are_clipped_to_limits(arm):
    arm.set_joint_targets(np.full(6, 10.0))
    assert np.all(arm.get_joint_targets() <= arm.upper_limits + 1e-9)
    arm.set_joint_targets(np.full(6, -10.0))
    assert np.all(arm.get_joint_targets() >= arm.lower_limits - 1e-9)


def test_speed_limit_is_respected(arm):
    q = arm.get_joint_targets()
    q[0] += 1.2
    t0 = arm.world.data.time
    arm.move_to_joints(q, duration=0.01)  # asks for far too fast
    assert arm.world.data.time - t0 >= 1.875 * 1.2 / arm.max_joint_speed - 0.05


def test_gripper_range_and_direction(arm):
    arm.set_gripper(0.0)
    arm.wait(0.3)
    closed = arm.get_joint_state().position[-1]
    arm.set_gripper(1.0)
    arm.wait(0.3)
    assert arm.get_joint_state().position[-1] - closed > 1.5


def test_ik_does_not_disturb_simulation(arm):
    before = arm.world.data.qpos.copy()
    ArmKinematics(arm.world.model).solve_top_down(np.array([0.2, 0.0, 0.08]))
    assert np.array_equal(before, arm.world.data.qpos)


def test_follow_path_ends_on_target_and_respects_the_speed_limit(arm):
    q0 = arm.get_joint_targets()
    a = q0 + np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
    b = a + np.array([0.0, 0.4, -0.2, 0.0, 0.0, 0.0])
    t0 = arm.world.data.time
    arm.follow_path([a, b])
    elapsed = arm.world.data.time - t0
    assert np.allclose(arm.get_joint_targets(), arm.clip(b))
    assert elapsed >= 1.875 * (0.3 + 0.4) / arm.max_joint_speed - 0.05
