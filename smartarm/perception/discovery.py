"""Geometry-first discovery (checklist 1.7.1): every object sticking up from the table becomes a candidate, with no name needed.

    disc = TableDiscovery.from_world(world)          # fixtures + camera calibration + empty-table reference
    candidates = disc(world.render("overhead", depth=True))

Steps: back-project the depth image -> RANSAC table plane -> height above the plane per pixel -> ignore fixtures (bin, bowl, arm)
-> threshold the height map, clean up, cluster (connected components) -> per-cluster geometry. A second cue catches flat
things (a tissue, a card) that never reach the height threshold: pixels whose colour differs from an empty-table reference image.
Nothing here uses an object's name, size or kind. The sim's table height is not an input; the plane is fitted from the depth image.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from ..hardware.base import CameraFrame
from .fixtures import FixtureRegistry
from .geometry import axis_yaw

_EIGHT = np.ones((3, 3), bool)


@dataclass
class Candidate:
    id: str                              # "c0", "c1", ... stable within one frame
    mask: np.ndarray                     # (H, W) bool
    points: np.ndarray                   # (N, 3) world points of the mask
    centroid: np.ndarray                 # (3,) world metres: footprint mean, mean height
    top_z: float                         # 95th percentile of point heights (world z)
    yaw: float                           # long axis of the footprint (PCA), rad, mod pi
    length: float                        # footprint extent along the long axis, m
    width: float                         # and across it, m
    sources: set = field(default_factory=set)   # {"depth"}, {"rgb"} or both
    ambiguous: bool = False              # depth and SAM disagree (1.7.2)
    label: str | None = None             # filled in by the namer (1.7.4)
    label_score: float = 0.0
    destination: str | None = None       # where the namer says it goes (container name); None = leave it alone
    touch: bool = True                   # False when the action is leave or ask (1.7.4, 1.7.7)
    action: str = "tidy"                  # tidy | leave | ask
    shares: dict | None = None           # the namer's share per label, for debugging
    why: str = ""                         # the namer's reason when a labelled candidate is not tidied (below_tau, margin, geometry, ...)
    parts: list | None = None            # when ambiguous because two objects touch: world xy of each (1.7.2 split probes)


def world_points(frame: CameraFrame, cam_pos: np.ndarray, cam_rot: np.ndarray) -> np.ndarray:
    """(H, W, 3) world point of every pixel, NaN where the depth is missing. Camera convention as geometry.backproject."""
    d, K = frame.depth.astype(float), frame.intrinsics
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    ok = np.isfinite(d) & (d > 0)
    dd = np.where(ok, d, np.nan)
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * dd, -(v - K[1, 2]) / K[1, 1] * dd, -dd], axis=-1)
    return cam_pos + pc @ cam_rot.T


def fit_plane(points: np.ndarray, iters: int = 300, tol: float = 0.002, max_points: int = 30000, seed: int = 0):
    """RANSAC plane through the dominant flat surface of (N, 3) points: returns (unit normal pointing up, offset d) with
    n.p + d = 0, so n.p + d is the signed height above the plane. Refined by least squares on the inliers."""
    rng = np.random.default_rng(seed)
    P = points[np.isfinite(points).all(axis=1)]
    if len(P) < 50:
        raise ValueError("not enough depth points to fit a table plane")
    if len(P) > max_points:
        P = P[rng.choice(len(P), max_points, replace=False)]
    best_n, best_d, best_cnt = None, 0.0, -1
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        d = -n @ a
        cnt = int((np.abs(P @ n + d) < tol).sum())
        if cnt > best_cnt:
            best_n, best_d, best_cnt = n, d, cnt
    inl = P[np.abs(P @ best_n + best_d) < tol]
    c0 = inl.mean(axis=0)
    n = np.linalg.svd(inl - c0, full_matrices=False)[2][-1]    # direction of least variance
    if n[2] < 0:
        n = -n
    return n, float(-n @ c0)


MIN_AREA, RGB_MIN_AREA = 0.6e-4, 1.7e-4      # m^2 on the table: smaller clusters are noise


class TableDiscovery:
    def __init__(self, fixtures: FixtureRegistry, cam_pos: np.ndarray, cam_rot: np.ndarray, reference_rgb: np.ndarray | None = None,
                 min_height: float = 0.006, min_area_px: int | None = None, rgb_threshold: float = 40.0, rgb_min_area_px: int | None = None,
                 rgb_exclude_px: int = 8, refiner=None):
        """min_height: how far above the table plane a point must be (about 3x the 2 mm depth noise we test with).
        min_area_px, rgb_min_area_px: smaller clusters are noise. None: 0.6 cm^2 and 1.7 cm^2 on the table, whatever the camera's height
        (40 and 120 px at 0.5 m, where a pixel is 1.2 mm; 9 and 27 px at 1.2 m).
        reference_rgb: image of the empty table for the colour cue; rgb_threshold: colour distance (0-441) that counts as changed;
        rgb_exclude_px: the colour cue ignores this many pixels around depth clusters (shadows, soft edges)."""
        self.fixtures, self.cam_pos, self.cam_rot, self.reference_rgb = fixtures, cam_pos, cam_rot, reference_rgb
        self.min_height, self.min_area_px = min_height, min_area_px
        self.rgb_threshold, self.rgb_min_area_px, self.rgb_exclude_px = rgb_threshold, rgb_min_area_px, rgb_exclude_px
        self.plane: tuple[np.ndarray, float] | None = None
        self.refiner = refiner       # e.g. SamRefiner (1.7.2): called as refiner(frame, cands, self, P, height) after clustering

    @classmethod
    def from_world(cls, world, camera: str = "overhead", use_reference: bool = True, **kw) -> "TableDiscovery":
        """Fixtures from the world's containers and arm; the camera calibration and the empty-table reference from the sim.
        Call again after the containers move (the reference image shows them). use_reference=False: depth only, no empty-table image
        (a real table has none; flat items under 6 mm are then missed)."""
        fx = FixtureRegistry.from_world(world, camera=camera)
        fx.arm_mask_fn = lambda: world.render_arm_mask(camera)
        pos, rot = world.camera_pose(camera)
        return cls(fx, pos, rot, reference_rgb=world.render_without_objects(camera).rgb if use_reference else None, **kw)

    def __call__(self, frame: CameraFrame) -> list[Candidate]:
        P = world_points(frame, self.cam_pos, self.cam_rot)
        valid = np.isfinite(P).all(axis=-1)
        px = (float(np.median(frame.depth[valid])) / frame.intrinsics[0, 0]) ** 2 if valid.any() else 1.44e-6      # table area under one pixel
        min_area = self.min_area_px if self.min_area_px is not None else max(8, round(MIN_AREA / px))
        rgb_min_area = self.rgb_min_area_px if self.rgb_min_area_px is not None else max(20, round(RGB_MIN_AREA / px))
        ignore = self.fixtures.mask(P) | ~valid
        flat = P[~ignore]
        self.plane = fit_plane(flat if len(flat) > 500 else P[valid])
        n, d = self.plane
        height = np.where(valid, P @ n + d, 0.0)

        depth_mask = ndimage.binary_opening((height > self.min_height) & ~ignore, structure=_EIGHT)
        cands = self._clusters(depth_mask, P, frame, min_area, {"depth"})
        if self.reference_rgb is not None:
            diff = np.linalg.norm(frame.rgb.astype(float) - self.reference_rgb.astype(float), axis=-1)
            near = ndimage.binary_dilation(depth_mask, iterations=self.rgb_exclude_px)
            rgb_mask = ndimage.binary_opening((diff > self.rgb_threshold) & ~ignore & ~near & (height < self.min_height), structure=_EIGHT)
            cands += self._clusters(rgb_mask, P, frame, rgb_min_area, {"rgb"})
        if self.refiner is not None:
            cands = self.refiner(frame, cands, self, P, height)
        for i, c in enumerate(cands):
            c.id = f"c{i}"
        return cands

    def _candidate(self, m: np.ndarray, P: np.ndarray, sources: set) -> Candidate:
        pts = P[m]
        xy = pts[:, :2]
        yaw = axis_yaw(xy) if len(xy) > 2 else 0.0
        u = np.array([math.cos(yaw), math.sin(yaw)])
        along, across = xy @ u, xy @ np.array([-u[1], u[0]])
        return Candidate(
            id="", mask=m, points=pts, centroid=pts.mean(axis=0), top_z=float(np.percentile(pts[:, 2], 95)),
            yaw=yaw % math.pi, length=float(along.max() - along.min()), width=float(across.max() - across.min()),
            sources=set(sources),
        )

    def _clusters(self, mask: np.ndarray, P: np.ndarray, frame: CameraFrame, min_area: int, sources: set) -> list[Candidate]:
        labels, n = ndimage.label(mask, structure=_EIGHT)
        out = []
        for k in range(1, n + 1):
            m = labels == k
            if m.sum() < min_area:
                continue
            out.append(self._candidate(m, P, sources))
        return sorted(out, key=lambda c: -c.mask.sum())
