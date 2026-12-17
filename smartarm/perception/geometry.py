"""From a depth image and a mask to a 3D object pose. No learning here: this part is plain geometry, and it is
the same whichever detector or segmenter produced the mask (colour rule now, open-vocabulary detector + SAM2 later).

Camera convention (MuJoCo): +x right, +y up, looking along -z; depth is the distance along the optical axis.
"""
from __future__ import annotations

import math

import numpy as np


def backproject(depth: np.ndarray, K: np.ndarray, cam_pos: np.ndarray, cam_rot: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """World-frame points (N, 3) for every pixel of `mask` (or of the whole image) that has a valid depth."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    ok = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        ok &= mask
    u, v, d = u[ok].astype(float), v[ok].astype(float), depth[ok].astype(float)
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * d, -(v - K[1, 2]) / K[1, 1] * d, -d], axis=1)
    return cam_pos + pc @ cam_rot.T


def fit_sphere(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares sphere through points (a visible cap is enough): returns (centre, radius).
    |p|^2 = 2 c.p + (r^2 - |c|^2) is linear in (c, r^2 - |c|^2)."""
    A = np.c_[2 * points, np.ones(len(points))]
    b = (points**2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]
    return c, float(math.sqrt(max(sol[3] + c @ c, 0.0)))


def min_area_rect(xy: np.ndarray, step_deg: float = 1.0) -> tuple[np.ndarray, float, np.ndarray]:
    """Smallest rotated rectangle around 2D points: (centre, yaw in [0, pi), half sizes along (yaw, yaw+90deg))."""
    best = None
    for a in np.arange(0.0, 180.0, step_deg):
        t = math.radians(a)
        R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])   # rows: axis u, axis v
        p = xy @ R.T
        lo, hi = p.min(axis=0), p.max(axis=0)
        area = (hi[0] - lo[0]) * (hi[1] - lo[1])
        if best is None or area < best[0] - 1e-12:
            best = (area, t, (lo + hi) / 2, (hi - lo) / 2, R)
    _, t, mid, half, R = best
    return R.T @ mid, t, half


def axis_yaw(xy: np.ndarray) -> float:
    """Direction of the long axis of a point set (principal component), in [-pi, pi]; mod pi it is the same line."""
    c = xy - xy.mean(axis=0)
    w, V = np.linalg.eigh(c.T @ c)
    a = V[:, np.argmax(w)]
    return math.atan2(a[1], a[0])


def angle_diff(a: float, b: float, period: float = 2 * math.pi) -> float:
    """Smallest signed difference a - b on a circle of the given period."""
    return (a - b + period / 2) % period - period / 2
