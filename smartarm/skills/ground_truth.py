"""Simulation-only stand-ins for perception: read object poses and relations straight from MuJoCo.

They let us build and score the classical skills before the camera pipeline exists (Phase 1.7 replaces
them). Anything that takes a `locate` callable or a state provider can be switched to perception later.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from smartarm.core import Relation


@dataclass(frozen=True)
class ObjectEstimate:
    name: str
    position: np.ndarray   # centre, world frame, metres
    yaw: float             # rotation about world z, rad (for a capsule: direction of its long axis)
    kind: str              # sphere | box | capsule | generic (from geometry alone)
    half_height: float     # centre to top
    resting_z: float       # centre height when lying on the table
    half_width: float      # half the object's size across the jaws (sphere/capsule radius, box half-side)
    half_length: float = 0.0   # half the size along `yaw` (generic estimates only; 0 = unknown)
    fill: float = 0.0          # footprint area / its smallest enclosing rectangle (generic only): ~1 flat-sided, ~0.79 round


def yaw_of(quat, kind: str = "box") -> float:
    """Heading about world z. Boxes and spheres: the rotation of the body's x axis. A capsule's geom is rotated so its long
    axis is the body's x axis (world.py), so its heading is that axis projected onto the table."""
    if kind == "capsule":
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(quat, float))
        axis = R.reshape(3, 3)[:, 0]   # the capsule geom is laid along the body's x axis (see world.py)
        return math.atan2(axis[1], axis[0])
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class GroundTruthLocator:
    def __init__(self, world):
        self.world = world

    def __call__(self, name: str) -> ObjectEstimate | None:
        pose = self.world.object_poses().get(name)
        if pose is None:
            return None
        o = self.world.object_cfg[name]
        size = o["size"]
        if o["kind"] == "compound":      # bounding half extents; the estimate is box-like
            return ObjectEstimate(name, pose.position.copy(), yaw_of(pose.quaternion, "box"), "box", size[2], o["_rest_z"], min(size[0], size[1]))
        half_height = size[2] if o["kind"] == "box" else size[0]
        return ObjectEstimate(name, pose.position.copy(), yaw_of(pose.quaternion, o["kind"]), o["kind"], half_height, o["_rest_z"], size[0])


class GroundTruthState:
    """Executive state provider: is `inside(obj, container)` true right now?"""

    def __init__(self, world):
        self.world = world

    def holds(self, relation: Relation) -> tuple[bool, float]:
        if relation.rel != "inside":
            raise ValueError(f"unsupported relation {relation.rel!r}")
        return self.world.is_in_container(relation.obj, relation.to), 1.0
