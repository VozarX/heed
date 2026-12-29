"""What a RealSense D435i would make of the simulator's perfect depth picture.

    world_view = RealDepth(seed)          # one per scene
    frame = world_view(world.render("overhead", depth=True), world.render_masks("overhead").values())

The numbers were measured on the 12 desk photos of Dec 26-28 (143 objects, camera 0.575 m above the desk, fx 613, median of several pictures):
    slow waves    the flat table is uneven by 2.3 mm rms; neighbours err together (correlation 0.64 at 8 pixels, 0.3 at 16)
    bow           on top of that the table looks bent by 8 mm from one side of the picture to the other
    holes         5% of a typical object's pixels have no depth, more than a third for one in ten (dark, shiny, clear); 6-8% of the table, 15% close to an edge
    smear         at an object's edge depth goes from top to table over about 15 pixels
Errors of a stereo camera are errors in how far the two pictures are shifted, so in metres they grow with the square of the distance: at 1.2 m the first two are
4.4 times larger. That law is textbook, not measured by us. Not modelled: glass (seen through), and differences between cameras.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..hardware.base import CameraFrame

AT, FX = 0.575, 613.0
OBJECT_HOLES = ((0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0), (0.0, 0.001, 0.01, 0.052, 0.171, 0.374, 0.75))      # quantiles of the share of an object without depth


def _waves(rng, shape, sigma: float) -> np.ndarray:
    """Smooth noise with standard deviation 1."""
    w = ndimage.gaussian_filter(rng.normal(size=shape), sigma)
    return w / w.std()


class RealDepth:
    def __init__(self, seed: int = 0, strength: float = 1.0, waves: float = 0.0023, bow: float = 0.008, smear_px: float = 3.5, holes: bool = True):
        """strength scales waves and bow (0: only holes and smear). The bow belongs to the camera and stays the same from look to look, the rest is new each time."""
        self.rng, self.strength, self.waves, self.bow, self.smear_px, self.holes = np.random.default_rng([seed, 435]), strength, waves, bow, smear_px, holes
        self.bend = self.rng.normal(size=3)
        self.dark: dict = {}

    def __call__(self, frame: CameraFrame, objects=()) -> CameraFrame:
        rng, d, px = self.rng, frame.depth.astype(float), frame.intrinsics[0, 0] / FX            # px: errors counted in pixels follow the picture's scale
        h, w = d.shape
        v, u = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
        out = 1.0 / ndimage.gaussian_filter(1.0 / d, self.smear_px * px)                         # the matching window sees both sides of an edge
        bend = self.bend[0] * u * u + self.bend[1] * v * v + self.bend[2] * u * v
        bend = self.bow * (bend - bend.mean()) / max(np.ptp(bend), 1e-9)
        err = self.waves * (0.45 * _waves(rng, d.shape, 2.0 * px) + 0.89 * _waves(rng, d.shape, 7.5 * px))
        out = out + self.strength * (err + bend) * (d / AT) ** 2
        if self.holes:
            step = np.hypot(ndimage.sobel(d, 0), ndimage.sobel(d, 1)) / 8 > 0.006
            near = ndimage.distance_transform_edt(~step) < 8 * px
            p = np.where(near, 0.15, 0.065)
            for k, m in enumerate(objects):
                if m.any():
                    share = self.dark.setdefault(k, float(np.interp(rng.uniform(), *OBJECT_HOLES)))     # a thing is as hard to see at the next look
                    p[m] = share
            rank = _waves(rng, d.shape, 4.0 * px)
            from scipy.stats import norm
            out[norm.cdf(rank) < p] = np.nan
        return CameraFrame(frame.rgb, out.astype(np.float32), frame.intrinsics, frame.timestamp)
