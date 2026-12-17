"""Convert the fetched YCB scans (scripts/fetch_novel_meshes.py) into visual-only assets for the novel objects.

    python3 -m scripts.prepare_novel_assets [mug can marker lemon snack_box]

The scans are z-up in their natural resting pose (mug 81 mm tall, can 102 mm), so unlike scripts/prepare_visual_asset.py (which lays
everything flat along its long axis) this keeps z up and only turns the object about z. Per object: scale to the size in RECIPES (the
physics shape is much smaller than the real thing: the jaws open ~85 mm), centre the physics shape's origin on x = y = 0, bottom at
-rest_z. Writes assets/visuals/<name>/{mesh.obj,texture.png} and prints the physics numbers the scaled mesh implies, for
configs/novel_objects.yaml.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.prepare_visual_asset import load_obj

ROOT = Path(__file__).resolve().parents[1]
RAW = {"mug": "025_mug", "can": "005_tomato_soup_can-1", "marker": "040_large_marker", "lemon": "014_lemon", "snack_box": "008_pudding_box"}
# height / length (along x after turning) / mean side, metres; yaw: turn the long footprint axis onto x; handle: turn the handle onto +x
RECIPES = {
    "mug": dict(height=0.056, handle=True),
    "can": dict(height=0.070),
    "marker": dict(length=0.100, yaw=True),
    "lemon": dict(mean=0.040),
    "snack_box": dict(length=0.070, yaw=True),
}


def turn_z(w: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    out = w.copy()
    out[:, 0], out[:, 1] = c * w[:, 0] - s * w[:, 1], s * w[:, 0] + c * w[:, 1]
    return out


def body_circle(xy: np.ndarray):
    """Centre and radius of a circle through the points (algebraic least squares). Fed with the rim of the mug (a clean ring: the
    handle hangs lower), it gives the body axis; a fit through the whole body would be pulled towards the handle."""
    A = np.c_[2 * xy, np.ones(len(xy))]
    sol = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)[0]
    return sol[:2], float(np.sqrt(sol[2] + sol[:2] @ sol[:2]))


def convert(name: str) -> None:
    rc = RECIPES[name]
    src = ROOT / "assets" / "_raw" / name / "dl" / RAW[name] / "google_16k"
    v, vt, faces = load_obj(src / "textured.obj")
    w = v - np.array([0.0, 0.0, v[:, 2].min()])                   # bottom on z = 0
    if rc.get("handle"):
        rim = w[:, 2] > 0.96 * w[:, 2].max()
        c, r = body_circle(w[rim, :2])
        w[:, :2] -= c
        far = np.linalg.norm(w[:, :2], axis=1) > 1.3 * r
        w = turn_z(w, -float(np.arctan2(w[far, 1].mean(), w[far, 0].mean())))     # handle onto +x
    elif rc.get("yaw"):
        xy = w[:, :2] - w[:, :2].mean(0)
        _, _, vh = np.linalg.svd(xy, full_matrices=False)
        w = turn_z(w, -float(np.arctan2(vh[0, 1], vh[0, 0])))
        w[:, :2] -= (w[:, :2].max(0) + w[:, :2].min(0)) / 2
    else:
        w[:, :2] -= (w[:, :2].max(0) + w[:, :2].min(0)) / 2
    ext = w.max(0) - w.min(0)
    k = rc["height"] / ext[2] if "height" in rc else rc["length"] / ext[0] if "length" in rc else rc["mean"] / ext.mean()
    w *= k
    ext = w.max(0) - w.min(0)
    rest_z = ext[2] / 2
    w[:, 2] -= rest_z                                              # origin at the middle of the height, bottom at -rest_z
    out = ROOT / "assets" / "visuals" / name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "mesh.obj", "w") as f:
        for p in w:
            f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for t in vt:
            f.write(f"vt {t[0]:.6f} {t[1]:.6f}\n")
        for tri in faces:
            f.write("f " + " ".join(f"{a + 1}/{b + 1}" if b >= 0 else f"{a + 1}" for a, b in tri) + "\n")
    im = Image.open(src / "texture_map.png").convert("RGB")
    im.thumbnail((1024, 1024), Image.LANCZOS)
    im.save(out / "texture.png")
    print(f"{name:10s} scale {k:.3f}  size {1000*ext[0]:.1f} x {1000*ext[1]:.1f} x {1000*ext[2]:.1f} mm  rest_z {rest_z:.4f}  "
          f"x from {1000*w[:, 0].min():.1f} to {1000*w[:, 0].max():.1f}, y from {1000*w[:, 1].min():.1f} to {1000*w[:, 1].max():.1f} mm -> {out}")
    if rc.get("handle"):
        print(f"           rim radius {1000 * r * k:.1f} mm, handle reaches x = {1000 * w[:, 0].max():.1f} mm, body reaches x = {-1000 * w[:, 0].min():.1f} mm on the far side")


if __name__ == "__main__":
    for n in (sys.argv[1:] or list(RECIPES)):
        convert(n)
