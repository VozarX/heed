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
    """Defaults describe the SO-101. Other arms pass their own joint names and frames (see ArmKinematics.from_cfg and the `grasp:` section of
    configs/arms/<name>.yaml): `ik_joints` place the tip (and tilt the tool), `roll_joint` turns the gripper about its approach axis."""

    def __init__(self, model: mujoco.MjModel, site: str = "gripperframe", tool_body: str = "gripper", ik_joints=POSITION_JOINTS,
                 roll_joint: str = "wrist_roll", tool_axis_site=None, jaw_axis_site=None, limits=None, pan_offset: float = 0.0):
        self.model = model
        self.data = mujoco.MjData(model)  # scratch copy, private to the solver
        self.site = model.site(site).id
        self.tool_body = model.body(tool_body).id if tool_body else -1
        self.tool_axis_site = None if tool_axis_site is None else np.asarray(tool_axis_site, float)     # tool approach axis in the site frame (None: -z of tool_body)
        self.jaw_axis_site = np.asarray(jaw_axis_site if jaw_axis_site is not None else [0, 0, 1], float)  # axis the jaws close along, in the site frame
        self.pan_offset = pan_offset
        names = list(ik_joints)
        self.qadr = [model.joint(n).qposadr[0] for n in names]
        self.dadr = [model.joint(n).dofadr[0] for n in names]
        self.lo, self.hi = (np.array(a, float) for a in model.jnt_range[[model.joint(n).id for n in names]].T)
        limits = limits or {}
        for i, n in enumerate(names):
            if n in limits:
                self.lo[i], self.hi[i] = limits[n]
        self.roll_adr = model.joint(roll_joint).qposadr[0]
        self.roll_lo, self.roll_hi = model.jnt_range[model.joint(roll_joint).id]
        if roll_joint in limits:
            self.roll_lo, self.roll_hi = limits[roll_joint]
        self.roll = 0.0  # wrist roll assumed by every IK call; set it before solving

    @classmethod
    def from_cfg(cls, model: mujoco.MjModel, cfg: dict) -> "ArmKinematics":
        arm, g = cfg["arm"], cfg["arm"].get("grasp") or {}
        return cls(model, site=arm.get("tip_site", "gripperframe"), tool_body=g.get("tool_body", "gripper"),
                   ik_joints=g.get("ik_joints", POSITION_JOINTS), roll_joint=g.get("roll_joint", "wrist_roll"),
                   tool_axis_site=g.get("tool_axis_site"), jaw_axis_site=g.get("jaw_axis_site"),
                   limits=g.get("ik_limits"), pan_offset=g.get("pan_offset", 0.0))

    def tool_axis(self) -> np.ndarray:
        """Approach direction of the gripper (points from the wrist toward the fingertips)."""
        if self.tool_axis_site is not None:
            return self.data.site_xmat[self.site].reshape(3, 3) @ self.tool_axis_site
        return -self.data.xmat[self.tool_body].reshape(3, 3)[:, 2]

    def tip_and_axis(self, q4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.qadr] = q4
        self.data.qpos[self.roll_adr] = self.roll
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.tool_axis()

    def _descend(self, q: np.ndarray, target: np.ndarray, prefer_upright: bool, iters: int) -> np.ndarray:
        """Damped least-squares iterations from q: position first, then (optionally) point the gripper down."""
        m, d = self.model, self.data
        down = np.array([0, 0, -1.0])
        eye = np.eye(len(self.qadr))
        for _ in range(iters):
            d.qpos[self.qadr] = q
            d.qpos[self.roll_adr] = self.roll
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
            step = np.clip(dq, -0.25, 0.25)
            q = np.clip(q + step, self.lo, self.hi)
            if np.abs(step).max() < 1e-6:   # converged (or stuck at a limit): further iterations change nothing
                break
        return q

    def track(self, target: np.ndarray, q_init: np.ndarray, iters: int = 60, tol: float = 0.001):
        """Like solve_top_down but starts from q_init and stays near it: for following a path without
        jumping between IK solutions. Returns (q4, tilt_degrees) or None if it can't get within tol."""
        target = np.asarray(target, float)
        q = self._descend(np.asarray(q_init, float).copy(), target, True, iters)
        tip, a = self.tip_and_axis(q)
        if np.linalg.norm(target - tip) >= tol:
            # the 'stay upright' term can leave a ~1 mm residual near the edge of the workspace;
            # finish with position-only steps (tilt is checked by the caller)
            q = self._descend(q, target, False, 30)
            tip, a = self.tip_and_axis(q)
        if np.linalg.norm(target - tip) >= tol:
            return None
        return q, math.degrees(math.acos(float(np.clip(a @ np.array([0, 0, -1.0]), -1, 1))))

    def jaw_axis(self, q4: np.ndarray, roll: float) -> np.ndarray:
        """World direction along which the jaws close (the gripper frame's z axis)."""
        self.data.qpos[self.qadr] = q4
        self.data.qpos[self.roll_adr] = roll
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xmat[self.site].reshape(3, 3) @ self.jaw_axis_site

    def roll_for_azimuth(self, q4: np.ndarray, azimuths, near: float = 0.0, signed: bool = False) -> tuple[float, float]:
        """Wrist roll that makes the jaws close along one of the horizontal directions `azimuths` (rad).

        By default a direction and its opposite count as the same grasp; with signed=True the jaw axis must
        point the given way (which side the fixed pad is on matters when planning where the tip stands).
        Prefers small roll changes from `near`. Returns (roll, error_degrees).
        """
        period = 2 * math.pi if signed else math.pi
        lo, hi = self.roll_lo + 0.05, self.roll_hi - 0.05

        def scan(rolls, best):
            for r in rolls:
                ax = self.jaw_axis(q4, r)
                a = math.atan2(ax[1], ax[0])
                for az in azimuths:
                    err = abs((a - az + period / 2) % period - period / 2) + 2.0 * abs(ax[2])
                    score = err + 0.02 * abs(r - near)
                    if score < best[2]:
                        best = (r, math.degrees(err), score)
            return best

        # coarse (4 deg), then fine (0.25 deg) around the best coarse value: 36x fewer kinematics calls
        best = scan(np.linspace(lo, hi, 91), (0.0, 1e9, 1e9))
        step = (hi - lo) / 90
        best = scan(np.clip(np.linspace(best[0] - step, best[0] + step, 33), lo, hi), best)
        return best[0], best[1]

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
        down = np.array([0, 0, -1.0])
        best: tuple[np.ndarray, float] | None = None
        for _ in range(restarts):
            q = np.array([math.atan2(target[1], target[0]) + self.pan_offset, *rng.uniform(self.lo[1:], self.hi[1:]) * 0.7])
            q[0] = np.clip(q[0], self.lo[0], self.hi[0])
            q = self._descend(q, target, prefer_upright, iters)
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
