"""Detectors turn an RGB-D frame and an object name into a mask. Everything downstream (pose, grasp) only needs the mask.

`Detector.detect(frame, names)` returns {name: boolean mask or None}. Implementations:
  SimSegmentationDetector - perfect masks from the simulator's labels. Measures the geometry (mask -> pose) on its own,
                      before a real detector exists. (A colour rule was tried and dropped: the rendered colours are washed
                      out by the lighting, so it matched badly and would say nothing about a real detector.)
  (later) OWLv2/Grounding DINO + SAM2 behind the same interface.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from ..hardware.base import CameraFrame


class Detector(Protocol):
    def detect(self, frame: CameraFrame, names: list[str]) -> dict[str, "np.ndarray | None"]: ...


class SimSegmentationDetector:
    """Perfect masks from the simulator's labels: the upper bound for any detector + SAM2 pipeline. Lets us measure
    how accurate the mask -> pose geometry is, separately from how good a detector is."""

    def __init__(self, world, camera: str = "overhead", min_pixels: int = 15):
        self.world, self.camera, self.min_pixels = world, camera, min_pixels

    def detect(self, frame: CameraFrame, names: list[str]) -> dict:
        masks = self.world.render_masks(self.camera)
        out = {}
        for n in names:
            m = masks[n]
            out[n] = m if m.sum() >= self.min_pixels else None
        return out


class SimPromptSegmenter:
    """Stand-in for SAM2 in tests and offline runs: a point prompt returns the simulator's mask of the object under that pixel
    (an oracle that is right when SAM would be). `grow` dilates every mask by that many pixels, to imitate a loose SAM."""

    def __init__(self, world, camera: str = "overhead", grow: int = 0):
        self.world, self.camera, self.grow = world, camera, grow

    def segment_points(self, rgb, points, boxes=None):
        from scipy import ndimage
        masks = list(self.world.render_masks(self.camera).values())
        out = []
        for x, y in points:
            m = next((m for m in masks if m[int(y), int(x)]), np.zeros(rgb.shape[:2], bool))
            out.append(ndimage.binary_dilation(m, iterations=self.grow) if self.grow and m.any() else m)
        return out
