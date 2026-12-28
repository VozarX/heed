"""Simulation-only stand-ins for perception: read object poses and relations straight from MuJoCo.

They let us build and score the classical skills before the camera pipeline exists (Phase 1.7 replaces
them). Anything that takes a `locate` callable or a state provider can be switched to perception later.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from smartarm.core import Relation, check_truth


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
    grasp_z: float | None = None   # fingertip height chosen by a grasp finder; None: `pick` works it out from the height
    open_extra: float | None = None   # how much wider than the object the jaws open (m), chosen by a grasp finder where a neighbour is close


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
        return check_truth(relation, self.world)

    def where(self, name: str) -> str:
        w = self.world
        for c in w.containers:
            if w.is_in_container(name, c):
                return f"in the {c}"
        return "fallen off the table" if w.object_poses()[name].position[2] < -0.02 else "on the table"

    def snapshot(self) -> dict:
        """name -> (where, position) for everything on the table, for the check on what a step did to the other objects (core/watch.py)."""
        w, poses = self.world, self.world.object_poses()
        here = {n: p.position for n, p in poses.items() if p.position[2] > 0 or n in getattr(self, "_seen", ())}
        self._seen = set(here)                    # what falls off the table stays in the list; what is parked out of sight never enters it
        out = {}
        for n, p in here.items():
            where = self.where(n)
            if where == "on the table":
                below = next((o for o in here if o != n and check_truth(Relation("on", n, o), w)[0]), None)
                where = f"on top of {below}" if below else where
            out[n] = (where, tuple(float(v) for v in p))
        return out

    def evidence(self, relation: Relation) -> str:
        """The numbers behind check_truth for the relations that have a simple measure."""
        w = self.world
        if relation.rel == "inside":
            c, p = w.containers[relation.to], w.object_poses()[relation.obj].position
            d = p[:2] - c["center"]
            margin = (c["inner_radius"] - float(np.hypot(*d))) if c["shape"] == "circle" else float(np.min(c["inner_half"] - np.abs(d)))
            return (f"{relation.obj} centre {abs(margin) * 100:.1f} cm {'inside' if margin >= 0 else 'outside'} the {relation.to} rim, "
                    f"{(p[2] - c['floor_z']) * 100:.1f} cm above its floor")
        if relation.rel in ("on", "in_region", "aligned"):
            ps = w.object_poses()
            names = list(relation.objs) or [relation.obj]
            return "; ".join(f"{n} at x={ps[n].position[0]:.2f} y={ps[n].position[1]:.2f} z={ps[n].position[2]:.3f}" for n in names if n in ps)
        return ""
