"""ArmInterface backed by the MuJoCo tidy-table world."""
from __future__ import annotations

import mujoco
import numpy as np

from smartarm.config import load_config
from smartarm.hardware.base import ArmInterface, CameraFrame, JointState, Pose
from smartarm.sim.world import SimWorld


class SimArm(ArmInterface):
    def __init__(self, world: SimWorld | None = None, cfg: dict | None = None):
        self.cfg = cfg or (world.cfg if world else load_config())
        self.world = world or SimWorld(self.cfg)
        m = self.world.model
        arm = self.cfg["arm"]
        names = self.world.joint_names
        jr = np.array([m.jnt_range[m.joint(n).id] for n in names])
        super().__init__(
            lower_limits=jr[:, 0],
            upper_limits=jr[:, 1],
            gripper_closed=jr[-1, 0] if arm.get("gripper_closed") is None else arm["gripper_closed"],
            gripper_open=jr[-1, 1] if arm.get("gripper_open") is None else arm["gripper_open"],
            max_joint_speed=arm["max_joint_speed"],
            control_hz=self.cfg["sim"]["control_hz"],
            joint_names=names,
        )
        self._site = m.site(arm.get("tip_site", "gripperframe")).id

    def close(self) -> None:
        self.world.close()

    def get_joint_state(self) -> JointState:
        w = self.world
        return JointState(
            position=w.data.qpos[w.arm_qpos].copy(),
            velocity=w.data.qvel[w.arm_dof].copy(),
            timestamp=float(w.data.time),
        )

    def get_ee_pose(self) -> Pose:
        d = self.world.data
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, d.site_xmat[self._site])
        return Pose(d.site_xpos[self._site].copy(), quat)

    def get_frames(self, depth: bool = False) -> dict[str, CameraFrame]:
        return {name: self.world.render(name, depth) for name in self.cfg["sim"]["cameras"]}

    def _write_targets(self, q: np.ndarray) -> None:
        self.world.data.ctrl[self.world.arm_act] = q * self.world.ctrl_scale

    def wait(self, seconds: float) -> None:
        self.world.step(seconds)

    def stop(self) -> None:
        self.set_joint_targets(self.get_joint_state().position)
