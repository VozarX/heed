"""Camera geometry shared by simulation and (later) the real RGB-D cameras.

Convention (MuJoCo / OpenGL style): the camera looks along its -z axis, +x is image-right,
+y is image-up. Pixel (u, v) counts from the top-left corner; depth is the distance along the
optical axis in metres, which is what both MuJoCo and RealSense depth images report.
"""
from __future__ import annotations

import numpy as np


def project(point_world, K, cam_pos, cam_mat) -> tuple[float, float, float]:
    """World point -> (u, v, depth)."""
    p = np.asarray(cam_mat).reshape(3, 3).T @ (np.asarray(point_world) - np.asarray(cam_pos))
    depth = -p[2]
    return K[0, 0] * p[0] / depth + K[0, 2], K[1, 2] - K[1, 1] * p[1] / depth, depth


def deproject(u: float, v: float, depth: float, K, cam_pos, cam_mat) -> np.ndarray:
    """Pixel + depth -> world point."""
    p = np.array([(u - K[0, 2]) / K[0, 0] * depth, -(v - K[1, 2]) / K[1, 1] * depth, -depth])
    return np.asarray(cam_pos) + np.asarray(cam_mat).reshape(3, 3) @ p
