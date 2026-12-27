"""Crop a camera image to the work area before it is shrunk (row 3.2c: small objects were only a few pixels in the full overhead view).

The overhead camera sees the whole table and the floor around it, but objects only ever lie in the spawn fan and the containers.
`view(img, cam_cfg, scale)` is the ONE function that turns a rendered (or, on the real arm, captured) frame into what a policy sees:
with `crop: [x0, y0, x1, y1]` (pixels of the full-resolution frame) and `crop_size: [w, h]` in the camera's config it crops and resizes
to that size; without them it only scales, as before. The recorder, the target snapshot and the closed-loop evaluation all call it, so
training and run time see the same picture. `workspace_box` works out a box from the scene geometry (used once to fill in the config).
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image


def _even(v: float) -> int:
    return int(round(v / 2.0)) * 2


def view(img: np.ndarray, cam_cfg: dict, scale: float = 1.0, use_crop: bool = True) -> np.ndarray:
    """What the policy sees of one camera frame."""
    box, size = cam_cfg.get("crop"), cam_cfg.get("crop_size")
    if use_crop and box and size:
        x0, y0, x1, y1 = (int(v) for v in box)
        img = img[y0:y1, x0:x1]
        w, h = int(size[0]), int(size[1])
        if img.shape[1] != w or img.shape[0] != h:
            img = np.asarray(Image.fromarray(np.ascontiguousarray(img)).resize((w, h), Image.BILINEAR))
        return np.ascontiguousarray(img)
    if scale != 1.0:
        h, w = img.shape[:2]
        img = np.asarray(Image.fromarray(img).resize((int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)))
    return np.ascontiguousarray(img)


def project(world, camera: str, p) -> tuple[float, float]:
    """World point -> pixel (u, v) in the full-resolution image of a fixed camera (MuJoCo looks along the camera's -z)."""
    c = world.cfg["sim"]["cameras"][camera]
    W, H = c["width"], c["height"]
    f = (H / 2) / math.tan(math.radians(world.model.cam_fovy[world.model.camera(camera).id]) / 2)
    pos, rot = world.camera_pose(camera)
    pc = (np.asarray(p, float) - pos) @ rot
    d = -pc[2]
    return pc[0] / d * f + W / 2, -pc[1] / d * f + H / 2


def workspace_points(world, margin: float = 0.05) -> list[np.ndarray]:
    """Corners of the spawn fan and of every container (footprint and rim), grown by `margin`, at table height and rim height."""
    sim = world.cfg["sim"]
    sp = sim["spawn"]
    ox, oy = sp["origin"]
    r0, r1 = sp["radius"]
    a0, a1 = sp["azimuth_deg"]
    pts = []
    for r in (r0 - margin, r1 + margin):
        for a in np.linspace(math.radians(a0), math.radians(a1), 13):
            pts.append([ox + r * math.cos(a), oy + r * math.sin(a), 0.0])
    for c in world.containers.values():
        cx, cy = c["center"]
        ex, ey = (c["inner_radius"], c["inner_radius"]) if c["shape"] == "circle" else tuple(c["inner_half"])
        ex, ey = ex + 0.01 + margin, ey + 0.01 + margin
        for sx in (-1, 1):
            for sy in (-1, 1):
                for z in (0.0, c["rim_z"]):
                    pts.append([cx + sx * ex, cy + sy * ey, z])
    return [np.array(p, float) for p in pts]


def workspace_box(worlds, camera: str = "overhead", margin: float = 0.05, aspect: float = 4 / 3) -> list[int]:
    """Pixel box [x0, y0, x1, y1] holding the work area of every world in `worlds` (e.g. both container presets), widened to `aspect`."""
    us, vs = [], []
    for w in worlds:
        for p in workspace_points(w, margin):
            u, v = project(w, camera, p)
            us.append(u)
            vs.append(v)
    c = worlds[0].cfg["sim"]["cameras"][camera]
    W, H = c["width"], c["height"]
    x0, x1, y0, y1 = max(0.0, min(us)), min(W, max(us)), max(0.0, min(vs)), min(H, max(vs))
    cw, ch = x1 - x0, y1 - y0
    if cw / ch < aspect:
        cw = ch * aspect
    else:
        ch = cw / aspect
    cw, ch = min(cw, W), min(ch, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = min(max(0.0, cx - cw / 2), W - cw)
    y0 = min(max(0.0, cy - ch / 2), H - ch)
    return [_even(x0), _even(y0), _even(x0 + cw), _even(y0 + ch)]
