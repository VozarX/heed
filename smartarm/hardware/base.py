"""Hardware abstraction.

Everything above this layer (planner, skills, perception) talks to an ArmInterface
and never to MuJoCo or a motor bus directly. Moving from simulation to the real
SO-101 (or to a different lab arm) means writing one new subclass.

Conventions
- Joint order: the arm joints, then the gripper (always last). JOINT_NAMES is the SO-101 / LeRobot order; other arms set
  `joint_names` from their profile (configs/arms/).
- All joint values are radians; the gripper is the last joint.
- Poses are in the arm base frame, metres, quaternions as (w, x, y, z).
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
N_JOINTS = len(JOINT_NAMES)


@dataclass(frozen=True)
class JointState:
    position: np.ndarray  # (6,) rad
    velocity: np.ndarray  # (6,) rad/s
    timestamp: float  # seconds (sim time in simulation)


@dataclass(frozen=True)
class Pose:
    position: np.ndarray  # (3,) metres
    quaternion: np.ndarray  # (4,) w, x, y, z


@dataclass(frozen=True)
class CameraFrame:
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray | None  # (H, W) float32 metres, None if not requested / unavailable
    intrinsics: np.ndarray | None  # 3x3 pinhole matrix in pixels
    timestamp: float


def _min_jerk(s: float) -> float:
    """Smooth 0 -> 1 profile with zero velocity and acceleration at both ends."""
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class ArmInterface(ABC):
    """What the rest of the system may ask of an arm."""

    joint_names = JOINT_NAMES

    def __init__(
        self,
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
        gripper_closed: float,
        gripper_open: float,
        max_joint_speed: float = 1.5,
        control_hz: float = 30.0,
        limit_margin: float = 0.02,
        joint_names: tuple[str, ...] | None = None,
    ):
        if joint_names is not None:
            self.joint_names = tuple(joint_names)
        self.lower_limits = np.asarray(lower_limits, dtype=float) + limit_margin
        self.upper_limits = np.asarray(upper_limits, dtype=float) - limit_margin
        self.gripper_closed = float(gripper_closed)
        self.gripper_open = float(gripper_open)
        self.max_joint_speed = float(max_joint_speed)  # rad/s, enforced in move_to_joints
        self.control_hz = float(control_hz)
        self._targets: np.ndarray | None = None

    # ---- lifecycle -------------------------------------------------------
    def connect(self) -> None:
        """Open the connection / start the simulation. Default: nothing to do."""

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- state ------------------------------------------------------------
    @abstractmethod
    def get_joint_state(self) -> JointState: ...

    @abstractmethod
    def get_ee_pose(self) -> Pose:
        """Pose of the gripper tip frame."""

    @abstractmethod
    def get_frames(self, depth: bool = False) -> dict[str, CameraFrame]:
        """Latest image from every camera, keyed by camera name."""

    # ---- commands ---------------------------------------------------------
    @abstractmethod
    def _write_targets(self, q: np.ndarray) -> None:
        """Send clipped joint position targets to the actuators."""

    @abstractmethod
    def wait(self, seconds: float) -> None:
        """Let time pass (advances physics in sim, sleeps on hardware)."""

    @abstractmethod
    def stop(self) -> None:
        """Hold the current position. Hardware subclasses should also be able to cut torque."""

    def clip(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=float), self.lower_limits, self.upper_limits)

    def get_joint_targets(self) -> np.ndarray:
        if self._targets is None:
            self._targets = self.get_joint_state().position.copy()
        return self._targets.copy()

    def set_joint_targets(self, q: np.ndarray) -> None:
        """Non-blocking: set position targets, clipped to the joint limits."""
        q = self.clip(q)
        self._targets = q
        self._write_targets(q)

    def move_to_joints(self, q: np.ndarray, duration: float | None = None) -> None:
        """Blocking, smooth move. Never faster than max_joint_speed."""
        q0 = self.get_joint_targets()
        q1 = self.clip(q)
        biggest = float(np.max(np.abs(q1 - q0)))
        # a min-jerk move peaks at 1.875x its average speed
        slowest = 1.875 * biggest / self.max_joint_speed
        duration = max(duration or 0.0, slowest, 1.0 / self.control_hz)
        steps = math.ceil(duration * self.control_hz)
        for i in range(1, steps + 1):
            self.set_joint_targets(q0 + (q1 - q0) * _min_jerk(i / steps))
            self.wait(1.0 / self.control_hz)

    def follow_path(self, waypoints, duration: float | None = None) -> None:
        """Blocking: pass smoothly through joint waypoints (N, 6), starting from the current targets.

        One min-jerk profile over the whole path, never faster than max_joint_speed: the slowest joint
        decides, as in move_to_joints.
        """
        qs = np.vstack([self.get_joint_targets(), *[self.clip(q) for q in np.atleast_2d(waypoints)]])
        seg = np.max(np.abs(np.diff(qs, axis=0)), axis=1)
        total = float(seg.sum())
        if total < 1e-9:
            return
        duration = max(duration or 0.0, 1.875 * total / self.max_joint_speed, 1.0 / self.control_hz)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        steps = math.ceil(duration * self.control_hz)
        for i in range(1, steps + 1):
            s = _min_jerk(i / steps) * total
            k = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg) - 1)
            frac = 0.0 if seg[k] == 0 else (s - cum[k]) / seg[k]
            self.set_joint_targets(qs[k] + (qs[k + 1] - qs[k]) * frac)
            self.wait(1.0 / self.control_hz)

    def set_gripper(self, opening: float, duration: float = 0.5) -> None:
        """opening: 0 = fully closed, 1 = fully open."""
        opening = float(np.clip(opening, 0.0, 1.0))
        q = self.get_joint_targets()
        q[-1] = self.gripper_closed + opening * (self.gripper_open - self.gripper_closed)
        self.move_to_joints(q, duration)
