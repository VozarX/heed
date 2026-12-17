"""Things on the table that are never objects to pick: the bin, the bowl and the arm itself.

A fixture is an "ignore" region, in two kinds:
  * containers: 3D volumes (footprint on the table, up to a little above the rim). A pixel is ignored when its world point lies inside.
    Objects already inside a container are left out on purpose, the tidy task only wants loose objects.
  * the arm: a per-frame pixel mask (in simulation, the arm's own geoms rendered at the current joint state; on hardware the same
    render from the arm model at the measured joint angles, plus a few pixels of margin for calibration error).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import ndimage


class FixtureRegistry:
    def __init__(self, containers: list[dict], arm_mask: Callable[[], np.ndarray] | None = None, margin: float = 0.010,
                 above_rim: float = 0.020, arm_grow_px: int = 4):
        """containers: dicts with shape 'circle' (center, outer_radius) or 'box' (center, outer_half), and rim_z (metres).
        margin: the volume is this much wider than the container's outer wall. above_rim: and this much taller than its rim."""
        self.containers, self.arm_mask_fn = containers, arm_mask
        self.margin, self.above_rim, self.arm_grow_px = margin, above_rim, arm_grow_px

    @classmethod
    def from_world(cls, world, camera: str = "overhead", **kw) -> "FixtureRegistry":
        cfg, vols = world.cfg["sim"]["containers"], []
        for name, c in world.containers.items():
            wall = cfg[name]["wall"]
            if c["shape"] == "circle":
                vols.append(dict(name=name, shape="circle", center=c["center"], outer=c["inner_radius"] + wall, rim_z=c["rim_z"]))
            else:
                vols.append(dict(name=name, shape="box", center=c["center"], outer=c["inner_half"] + wall, rim_z=c["rim_z"]))
        return cls(vols, arm_mask=lambda: world.render_arm_mask(camera), **kw)

    def container_mask(self, points: np.ndarray) -> np.ndarray:
        """(H, W) bool for a (H, W, 3) array of world points (NaN where depth is missing)."""
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        out = np.zeros(x.shape, bool)
        for c in self.containers:
            dx, dy = x - c["center"][0], y - c["center"][1]
            if c["shape"] == "circle":
                inside = np.hypot(dx, dy) <= c["outer"] + self.margin
            else:
                inside = (np.abs(dx) <= c["outer"][0] + self.margin) & (np.abs(dy) <= c["outer"][1] + self.margin)
            out |= inside & (z <= c["rim_z"] + self.above_rim)
        return out

    def arm_pixels(self) -> np.ndarray | None:
        if self.arm_mask_fn is None:
            return None
        m = self.arm_mask_fn()
        return ndimage.binary_dilation(m, iterations=self.arm_grow_px) if self.arm_grow_px else m

    def mask(self, points: np.ndarray) -> np.ndarray:
        """Everything to ignore in this frame: container volumes plus the arm."""
        m = self.container_mask(points)
        a = self.arm_pixels()
        return m if a is None else (m | a)
