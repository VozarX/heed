"""Kinematics for the SO-101 (or any arm model with the same joint names), built on MuJoCo.

The solver works on its own scratch MjData, so calling it never disturbs a running simulation.
The same model file gives forward/inverse kinematics for the real arm later.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

# pan, lift, elbow, wrist_flex place the tip; wrist_roll and the gripper do not
POSITION_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


class ArmKinematics:
    def __init__(self, model: mujoco.MjModel, site: str = "gripperframe", tool_body: str = "gripper"):
        self.model = model
        self.data = mujoco.MjData(model)  # scratch copy, private to the solver
        self.site = model.site(site).id
        self.tool_body = model.body(tool_body).id
        self.qadr = [model.joint(n).qposadr[0] for n in POSITION_JOINTS]
        self.dadr = [model.joint(n).dofadr[0] for n in POSITION_JOINTS]
        self.lo, self.hi = model.jnt_range[[model.joint(n).id for n in POSITION_JOINTS]].T

    def tool_axis(self) -> np.ndarray:
        """Approach direction of the gripper (points from the wrist toward the fingertips)."""
        return -self.data.xmat[self.tool_body].reshape(3, 3)[:, 2]

    def tip_and_axis(self, q4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.qadr] = q4
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.tool_axis()

    def solve_top_down(
        self,
        target: np.ndarray,
        rng: np.random.Generator | None = None,
        restarts: int = 5,
        iters: int = 150,
        prefer_upright: bool = True,
        tol: float = 0.001,
        allow_tilt: bool = True,
    ) -> tuple[np.ndarray, float] | None:
        """Joint angles (pan, lift, elbow, wrist_flex) that put the fingertips on `target`.

        Task-priority IK: reach the position first, then use the spare freedom to point the
        gripper straight down. Returns (q4, tilt_degrees) for the most upright solution found,
        or None if the position is unreachable. A 5-joint arm cannot always do both: if no upright
        solution exists and allow_tilt is True, the best tilted one is returned (check the tilt!).
        """
        rng = rng or np.random.default_rng(0)
        m, d = self.model, self.data
        down = np.array([0, 0, -1.0])
        eye = np.eye(len(self.qadr))
        best: tuple[np.ndarray, float] | None = None
        for _ in range(restarts):
            q = np.array([math.atan2(target[1], target[0]), *rng.uniform(self.lo[1:], self.hi[1:]) * 0.7])
            for _ in range(iters):
                d.qpos[self.qadr] = q
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mujoco.mj_jacSite(m, d, jp, jr, self.site)
                a = self.tool_axis()
                Jp, Ja = jp[:, self.dadr], -_skew(a) @ jr[:, self.dadr]
                Jp_pinv = Jp.T @ np.linalg.inv(Jp @ Jp.T + 1e-5 * np.eye(3))
                dq = Jp_pinv @ (target - d.site_xpos[self.site])
                if prefer_upright:
                    N = eye - Jp_pinv @ Jp
                    JaN = Ja @ N
                    dq2 = JaN.T @ np.linalg.solve(JaN @ JaN.T + 1e-2 * np.eye(3), (down - a) - Ja @ dq)
                    dq = dq + N @ dq2
                q = np.clip(q + np.clip(dq, -0.25, 0.25), self.lo, self.hi)
            tip, a = self.tip_and_axis(q)
            if np.linalg.norm(target - tip) < tol:
                tilt = math.degrees(math.acos(float(np.clip(a @ down, -1, 1))))
                if best is None or tilt < best[1]:
                    best = (q.copy(), tilt)
                if tilt < 3:
                    break
        if best is None and prefer_upright and allow_tilt:
            return self.solve_top_down(target, rng, restarts, iters, prefer_upright=False, tol=tol)
        return best
