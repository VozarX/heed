"""Recovery demonstrations: nudge the arm off its path while recording, and keep the expert's clean target as the action (the DART idea).

The motors receive target + offset, so the arm (and both cameras) show a slightly wrong pose; the recorded action stays the clean target, so the
data says "from here, go back to the path". The offset is a smooth bump on the first three joints, applied only while the tip is well above the
table and (for a pick) the gripper is not closing or holding, and it fades out before the descent, so grasps are not disturbed.
"""
from __future__ import annotations

import numpy as np

JOINTS = 3              # shoulder pan, shoulder lift, elbow


class Nudger:
    def __init__(self, arm, std: float, seed: int, min_height: float = 0.08, require_open: bool = True, rate: float = 1.5, ramp_s: float = 0.25):
        self.arm, self.std, self.min_height, self.require_open = arm, float(std), min_height, require_open
        self.rate, self.ramp_s = rate, ramp_s                     # new bumps per second on average; time constant of the fade in/out
        self.rng = np.random.default_rng([seed, 9311])
        self.offset, self.goal, self.until, self.last = np.zeros(JOINTS), np.zeros(JOINTS), 0.0, None
        self.floor = 0.0
        self.count, self.peak = 0, 0.0
        self._write = None

    def start(self, floor: float) -> None:
        """`floor`: height (m) the tip height is measured from, e.g. the target's resting z."""
        self.floor, self._write = floor, self.arm._write_targets
        self.arm._write_targets = self._nudged                    # instance attribute shadows the method; arm._targets stays clean

    def stop(self) -> None:
        if self._write is not None:
            del self.arm._write_targets
            self._write = None

    def allowed(self) -> bool:
        if self.arm.get_ee_pose().position[2] - self.floor < self.min_height:
            return False
        if not self.require_open:
            return True
        span = abs(self.arm.gripper_open - self.arm.gripper_closed)
        return abs(self.arm.get_joint_targets()[-1] - self.arm.gripper_closed) > 0.15 * span

    def _nudged(self, q: np.ndarray) -> None:
        now = float(self.arm.world.data.time)
        dt = 0.0 if self.last is None else max(0.0, now - self.last)
        self.last = now
        ok = self.allowed()
        if not ok or now > self.until:
            self.goal = np.zeros(JOINTS)
        if ok and now > self.until and self.rng.random() < self.rate * dt:
            self.goal = np.clip(self.rng.normal(0.0, self.std, JOINTS), -2 * self.std, 2 * self.std)
            self.until = now + float(self.rng.uniform(0.3, 0.8))
            self.count += 1
        tau = self.ramp_s if ok else self.ramp_s / 3              # fade out fast when the descent starts
        self.offset += (self.goal - self.offset) * min(1.0, dt / tau)
        self.peak = max(self.peak, float(np.abs(self.offset).max()))
        out = np.array(q, float)
        out[:JOINTS] += self.offset
        self._write(self.arm.clip(out))
