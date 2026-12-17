"""SAM2 refinement of discovery candidates (checklist 1.7.2).

Depth finds the objects; SAM2 sharpens their outlines (depth masks are ragged at edges and at oblique faces) and acts as a second
opinion. Per candidate, SAM is prompted with the deepest interior pixel (positive point) plus the mask's bounding box.

    agree      SAM mask overlaps the depth cluster (IoU > min_iou) and covers most of it (>= min_cover) -> it replaces the cluster,
               geometry recomputed
    disagree   otherwise (e.g. SAM found only one of two touching objects) -> keep the depth mask, ambiguous=True
    split      two probe points near the cluster's two ends give two separate masks that each cover only part of it
               (two touching blocks are one depth cluster; a banana's two ends give the same mask) -> ambiguous=True
    too wide   the cluster's narrow side is wider than max_width    -> ambiguous=True

The backend only has to offer `segment_points(rgb, points, boxes=None) -> list of boolean masks` (one positive (x, y) pixel per
object, optionally one (x0, y0, x1, y1) box per object): HFBackend in openvocab.py wraps SAM2, SimPromptSegmenter in detectors.py
is a stand-in for tests that needs no model. Nothing here uses an object's name or kind.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def interior_point(mask: np.ndarray, within: np.ndarray | None = None) -> tuple[int, int]:
    """(x, y) pixel of the mask that is farthest from its edge (restricted to `within` if given): a safe positive prompt."""
    dt = ndimage.distance_transform_edt(mask)
    if within is not None and (within & mask).any():
        dt = np.where(within, dt, 0)
    r, c = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return int(c), int(r)


def end_points(mask: np.ndarray, frac: float = 0.25) -> list[tuple[int, int]]:
    """One interior pixel near each end of the mask along its long axis (empty if the mask is too short to hold two objects)."""
    rows, cols = np.nonzero(mask)
    xy = np.c_[cols, rows].astype(float)
    c = xy - xy.mean(axis=0)
    w, V = np.linalg.eigh(c.T @ c)
    t = c @ V[:, np.argmax(w)]
    if t.max() - t.min() < 12:
        return []
    out = []
    for sel in (t <= t.min() + frac * (t.max() - t.min()), t >= t.max() - frac * (t.max() - t.min())):
        part = np.zeros_like(mask)
        part[rows[sel], cols[sel]] = True
        out.append(interior_point(mask, part))
    return out


class SamRefiner:
    def __init__(self, backend, min_iou: float = 0.5, min_cover: float = 0.8, split_iou: float = 0.3, split_cover: float = 0.8,
                 max_width: float | None = None, box_margin_px: int = 4, min_height: float = 0.003, min_split_aspect: float = 1.4):
        """min_split_aspect: only a footprint at least this much longer than wide can be two objects side by side (a lone sphere that
        SAM cuts into a lit and a shaded half is not); max_width: metres; a cluster whose narrow side is wider than this is flagged (the jaws could not close on it)."""
        self.backend, self.min_iou, self.min_cover, self.split_iou, self.split_cover = backend, min_iou, min_cover, split_iou, split_cover
        self.max_width, self.box_margin, self.min_height, self.min_split_aspect = max_width, box_margin_px, min_height, min_split_aspect

    def __call__(self, frame, cands, disc, P, height):
        if not cands:
            return cands
        h, w = cands[0].mask.shape
        pts, boxes = [], []
        for c in cands:
            rows, cols = np.nonzero(c.mask)
            pts.append(interior_point(c.mask))
            boxes.append((max(cols.min() - self.box_margin, 0), max(rows.min() - self.box_margin, 0),
                          min(cols.max() + self.box_margin, w - 1), min(rows.max() + self.box_margin, h - 1)))
        sam = self.backend.segment_points(frame.rgb, pts, boxes)
        probes = [end_points(c.mask) for c in cands]
        flat = [p for ps in probes for p in ps]
        if flat and hasattr(self.backend, "segment_options"):
            # one prompt point is ambiguous (a block, or the pair it lies in); SAM's single best mask is usually the pair. Ask for its
            # alternatives and take the part-sized one, so the end probes can tell two touching objects apart
            options = iter(self.backend.segment_options(frame.rgb, flat))
            probe_masks = iter([self._part(next(options), pt, c.mask) for c, ps in zip(cands, probes) for pt in ps])
        else:
            probe_masks = iter(self.backend.segment_points(frame.rgb, flat) if flat else [])
        out = []
        for c, sm, ps in zip(cands, sam, probes):
            sm = np.asarray(sm, bool)
            pm = [np.asarray(next(probe_masks), bool) for _ in ps]
            depth_mask = c.mask
            # SAM must agree with depth in both directions: overlap well AND not leave a big part of the cluster out (a SAM mask that
            # is only one of two touching objects still has IoU 0.5 with the pair, and replacing the pair by it would lose the other)
            cover = float((sm & depth_mask).sum() / max(depth_mask.sum(), 1))
            if _iou(sm, depth_mask) > self.min_iou and cover >= self.min_cover:
                keep = sm & np.isfinite(P).all(axis=-1)
                if "depth" in c.sources:
                    keep &= height > self.min_height          # SAM masks bleed onto the table at their edges
                if keep.sum() >= 20:
                    new = disc._candidate(keep, P, c.sources)
                    new.ambiguous = False
                    c = new
                else:
                    c.ambiguous = True
            else:
                c.ambiguous = True                            # depth and SAM disagree: keep depth's version, say so
            if len(pm) == 2 and c.length >= self.min_split_aspect * max(c.width, 1e-6) and self._split(depth_mask, pm):
                c.ambiguous = True
                c.parts = [P[m & depth_mask][np.isfinite(P[m & depth_mask]).all(axis=1)][:, :2].mean(axis=0) for m in pm]   # world xy of each
            if self.max_width is not None and c.width > self.max_width:
                c.ambiguous = True
            out.append(c)
        return out

    def _part(self, option, point, cluster: np.ndarray) -> np.ndarray:
        """From SAM's alternatives (masks [k,H,W], scores [k]) for one point: the best-scored mask that contains the point, stays
        inside the cluster (>= 90%) and is part-sized (20-80% of it); with none, the best-scored mask of all."""
        masks, scores = np.asarray(option[0], bool), np.asarray(option[1], float)
        total, x, y = max(int(cluster.sum()), 1), point[0], point[1]
        best, best_score = None, -1.0
        for m, sc in zip(masks, scores):
            n = int(m.sum())
            if n and m[y, x] and (m & cluster).sum() >= 0.9 * n and 0.2 <= n / total < 0.8 and sc > best_score:
                best, best_score = m, sc
        return best if best is not None else masks[int(np.argmax(scores))]

    def _split(self, mask: np.ndarray, pm: list[np.ndarray]) -> bool:
        a, b = pm
        cov_a, cov_b = (a & mask).sum() / max(mask.sum(), 1), (b & mask).sum() / max(mask.sum(), 1)
        return bool(_iou(a, b) < self.split_iou and cov_a < self.split_cover and cov_b < self.split_cover and cov_a + cov_b > 0.6)
