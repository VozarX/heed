"""PerceptionLocator: the same `locate(name) -> ObjectEstimate` the skills already use, but from the overhead RGB-D camera.

Pipeline per object: render RGB-D -> detector gives a mask -> back-project the masked depth to world points ->
fit the shape named by the object's kind (sphere / box / capsule) -> ObjectEstimate. Sizes are measured, not read
from the config, so an unseen apple is handled as long as the detector finds it. Kind comes from the object class
(a sphere stays a sphere); the table plane height is known from the scene.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..skills.ground_truth import ObjectEstimate
from .detectors import Detector, SimSegmentationDetector
from scipy.spatial import ConvexHull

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


def estimate_from_candidate(name: str, cand, plane, slab: float = 0.008) -> ObjectEstimate:
    """Shape-free ObjectEstimate (checklist 1.7.3) from a discovery candidate: no kind, no config size.

    position: the middle of the footprint along its long axis, centred across a thin slab there (so a curved object such as a
    banana is held at the middle of its curve, not at its centroid), at half the height of the top above the table.
    yaw: the long axis. half_width: half the footprint width across the long axis in that slab. kind: "generic"."""
    n, d = plane
    pts = cand.points
    # Flat-sided footprints (blocks, boxes, cards) fill their smallest enclosing rectangle; round or curved ones do not.
    # For the first kind the rectangle gives the true face axes (a square footprint has no meaningful PCA axis).
    rc, ry, rh = min_area_rect(pts[:, :2])
    fill = float(ConvexHull(pts[:, :2]).volume / max(4 * rh[0] * rh[1], 1e-12))
    if fill > 0.9:
        if rh[0] < rh[1]:
            ry, rh = ry + math.pi / 2, rh[::-1]
        yaw, half_w, half_l, ctr_xy = ry % math.pi, float(rh[1]), float(rh[0]), rc
    else:
        yaw = cand.yaw
        u = np.array([math.cos(yaw), math.sin(yaw)])
        v = np.array([-u[1], u[0]])
        along, across = pts[:, :2] @ u, pts[:, :2] @ v
        mid = (along.max() + along.min()) / 2
        in_slab = np.abs(along - mid) < slab
        a = across[in_slab] if in_slab.sum() >= 20 else across
        half_w = float((a.max() - a.min()) / 2)
        half_l = float((along.max() - along.min()) / 2)
        ctr_xy = u * mid + v * (a.max() + a.min()) / 2
    table_z = -(d + n[0] * ctr_xy[0] + n[1] * ctr_xy[1]) / n[2]
    zc = (cand.top_z + table_z) / 2
    return ObjectEstimate(name, np.array([*ctr_xy, zc]), yaw, "generic", cand.top_z - zc, zc, half_w, half_l, fill)


@dataclass
class Target:
    """One thing on the table that the Executive may be asked to tidy."""
    id: str                      # the known object's name, or "<label>_<k>" for categories and unknowns
    label: str                   # what the namer called it ("unknown" if it could not)
    destination: str | None      # container it goes to; None for the do-not-touch list
    touch: bool
    estimate: ObjectEstimate     # grasp target, from geometry only
    candidate: object            # the discovery Candidate (mask, points, sources, ambiguous)


class GenericLocator:
    """`locate(name)` from geometry alone: run discovery, then hand back the candidate that belongs to `name`.

    Which candidate is `name` is the namer's job (1.7.4). Until it exists, the association uses the object's true position
    (nearest candidate) and nothing else: the estimate itself never reads the object's kind, size or pose."""

    def __init__(self, world, camera: str = "overhead", depth_noise: float = 0.0, seed: int = 0, max_assoc: float = 0.03,
                 namer=None, refiner=None, by_label: bool = False, use_reference: bool = True, outliner=None, real_depth=None, repair: bool = True):
        """namer: a CandidateNamer (1.7.4) for `locate_all`; refiner: a SamRefiner (1.7.2). by_label: `locate(name)` finds the
        target whose id is `name` (the namer decides which candidate that is) instead of the one nearest the object's true position."""
        self.world, self.camera, self.depth_noise, self.max_assoc = world, camera, depth_noise, max_assoc
        self.namer, self.refiner, self.by_label, self.use_reference, self.outliner = namer, refiner, by_label, use_reference, outliner
        self.repair = repair
        self.real_depth = real_depth       # sim/realsense.py RealDepth: the simulator's depth with a real camera's errors, which discovery then repairs
        self.rng = np.random.default_rng(seed)
        self.last_candidates: list = []
        self.last_targets: list[Target] = []
        self.last_plane = None
        self.last_frame = None

    def _discover(self, quick: bool = False):
        """quick: a look after a grasp, for heights only. An outliner that takes seconds (`slow`) is left out of it."""
        outliner = None if quick and getattr(self.outliner, "slow", False) else self.outliner
        from .discovery import TableDiscovery
        disc = TableDiscovery.from_world(self.world, self.camera, use_reference=self.use_reference and self.outliner is None, refiner=self.refiner, outliner=outliner, repair=self.repair and self.real_depth is not None)   # containers may have moved since the last call
        frame = self.world.render(self.camera, depth=True)
        if self.depth_noise:
            frame = type(frame)(frame.rgb, frame.depth + self.rng.normal(0, self.depth_noise, frame.depth.shape).astype(np.float32),
                                frame.intrinsics, frame.timestamp)
        if self.real_depth is not None:
            frame = self.real_depth(frame, self.world.render_masks(self.camera).values())
        self.last_candidates = cands = disc(frame)
        self.last_plane, self.last_frame = disc.plane, frame
        return frame, cands, disc

    def scan(self):
        """(frame, candidates) from a fresh look at the table; with a namer the candidates are labelled. What `ClassicalSkills` re-scans with."""
        frame, cands, _ = self._discover()
        if self.namer is not None:
            cands = self.namer(frame, cands)
        return frame, cands

    def locate_all(self) -> list[Target]:
        """Every candidate on the table with its label, destination and grasp target (the namer is required for labels)."""
        frame, cands, disc = self._discover()
        if self.namer is not None:
            cands = self.namer(frame, cands)
        seen: dict[str, int] = {}
        out = []
        for c in cands:
            label = c.label or "unknown"
            known = self.namer is not None and label in self.namer.labels.objects
            k = seen[label] = seen.get(label, 0) + 1
            tid = label if known else f"{label}_{k}"
            out.append(Target(tid, label, c.destination, c.touch, estimate_from_candidate(tid, c, disc.plane), c))
        self.last_targets = out
        return out

    def __call__(self, name: str) -> ObjectEstimate | None:
        if self.by_label:
            return next((t.estimate for t in self.locate_all() if t.id == name), None)
        frame, cands, disc = self._discover()
        pose = self.world.object_poses().get(name)
        if pose is None or not cands:
            return None
        dist = [np.linalg.norm(c.centroid[:2] - pose.position[:2]) for c in cands]
        i = int(np.argmin(dist))
        if dist[i] > self.max_assoc:
            return None
        return estimate_from_candidate(name, cands[i], disc.plane)
