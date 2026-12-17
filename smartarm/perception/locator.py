"""PerceptionLocator: the same `locate(name) -> ObjectEstimate` the skills already use, but from the overhead RGB-D camera.

Pipeline per object: render RGB-D -> detector gives a mask -> back-project the masked depth to world points ->
fit the shape named by the object's kind (sphere / box / capsule) -> ObjectEstimate. Sizes are measured, not read
from the config, so an unseen apple is handled as long as the detector finds it. Kind comes from the object class
(a sphere stays a sphere); the table plane height is known from the scene.
"""
from __future__ import annotations

import math

import numpy as np

from ..skills.ground_truth import ObjectEstimate
from .detectors import Detector, SimSegmentationDetector
from .geometry import axis_yaw, backproject, fit_sphere, min_area_rect


class PerceptionLocator:
    def __init__(self, world, detector: Detector | None = None, camera: str = "overhead", top_band: float = 0.004,
                 ground_margin: float = 0.003, depth_noise: float = 0.0, seed: int = 0):
        """ground_margin: points this close to the table are dropped (a loose mask bleeds onto the table and would drag
        the fit). depth_noise: std (m) of Gaussian noise added to the depth image, to test a real camera's quality."""
        self.world, self.camera, self.top_band, self.ground_margin = world, camera, top_band, ground_margin
        self.depth_noise, self.rng = depth_noise, np.random.default_rng(seed)
        t = world.cfg["sim"]["table"]
        self.table_z = t["center"][2] + t["half_size"][2]
        self.detector = detector or SimSegmentationDetector(world, camera)
        self.last_mask: np.ndarray | None = None

    def __call__(self, name: str) -> ObjectEstimate | None:
        frame = self.world.render(self.camera, depth=True)
        if self.depth_noise:
            frame = type(frame)(frame.rgb, frame.depth + self.rng.normal(0, self.depth_noise, frame.depth.shape).astype(np.float32),
                                frame.intrinsics, frame.timestamp)
        mask = self.detector.detect(frame, [name])[name]
        self.last_mask = mask
        if mask is None:
            return None
        cam_pos, cam_rot = self.world.camera_pose(self.camera)
        pts = backproject(frame.depth, frame.intrinsics, cam_pos, cam_rot, mask)
        pts = pts[pts[:, 2] > self.table_z + self.ground_margin]
        if len(pts) < 10:
            return None
        return self.estimate(name, pts)

    def estimate(self, name: str, pts: np.ndarray) -> ObjectEstimate:
        kind = self.world.object_cfg[name]["kind"]
        # The highest point of a noisy depth image is an outlier, so take a high percentile instead: a box's top face is
        # most of its mask (80th), a capsule's top is only a ridge (98th).
        if kind == "sphere":
            c, r = fit_sphere(pts)
            return ObjectEstimate(name, c, 0.0, kind, r, r, r)
        z_top = float(np.percentile(pts[:, 2], 80 if kind == "box" else 98))
        top = pts[pts[:, 2] > z_top - self.top_band]
        if kind == "box":
            ctr, yaw, half = min_area_rect(top[:, :2])
            hh = (z_top - self.table_z) / 2
            return ObjectEstimate(name, np.array([*ctr, self.table_z + hh]), yaw % (math.pi / 2), kind, hh, hh, float(half[1]))
        # capsule: lying on its side, its axis is horizontal at height z_top - r. The silhouette length is 2(L + r), width 2r.
        yaw = axis_yaw(top[:, :2])
        u = np.array([math.cos(yaw), math.sin(yaw)])
        along, across = pts[:, :2] @ u, pts[:, :2] @ np.array([-u[1], u[0]])
        # Width and centre come from a thin slab around the middle: the jaws close across the object there, and a slightly
        # bent object (a banana) is wider over its whole silhouette than it is thick.
        mid = (along.max() + along.min()) / 2
        slab = np.abs(along - mid) < 0.008
        a_s = across[slab] if slab.sum() >= 20 else across
        r = float((a_s.max() - a_s.min()) / 2)
        ctr = u * mid + np.array([-u[1], u[0]]) * (a_s.max() + a_s.min()) / 2
        r_geom = (z_top - self.table_z) / 2          # a capsule resting on the table: top is 2r above it
        return ObjectEstimate(name, np.array([*ctr, self.table_z + r_geom]), yaw, kind, r_geom, r_geom, r)
