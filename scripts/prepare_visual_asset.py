"""Turn a scanned textured mesh (OBJ + PNG) into a visual-only asset for the simulator: long axis along x, lying flat,
bottom at -rest_z (the object body's origin is its physics geom centre), scaled to `--length`, texture downsized.

    python3 -m scripts.prepare_visual_asset banana --obj .../textured.obj --texture .../texture_map.png --length 0.098 --rest-z 0.011

Writes assets/visuals/<name>/{mesh.obj, texture.png}. The physics shape is NOT changed; configs/default.yaml points an object
at the asset with  visual: {mesh: ..., texture: ...}. Licences / sources: assets/visuals/SOURCES.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load_obj(path: Path):
    v, vt, faces = [], [], []
    for line in open(path):
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            v.append([float(x) for x in p[1:4]])
        elif p[0] == "vt":
            vt.append([float(x) for x in p[1:3]])
        elif p[0] == "f":
            idx = [tuple(int(i) - 1 if i else -1 for i in (t.split("/") + ["", ""])[:2]) for t in p[1:]]
            for k in range(1, len(idx) - 1):   # triangulate fans
                faces.append((idx[0], idx[k], idx[k + 1]))
    return np.array(v), np.array(vt), faces


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--obj", required=True)
    ap.add_argument("--texture", required=True)
    ap.add_argument("--length", type=float, required=True, help="target length of the longest bounding-box side, metres")
    ap.add_argument("--rest-z", type=float, required=True, help="height of the physics shape's centre above the table, metres")
    ap.add_argument("--tex-px", type=int, default=1024)
    ap.add_argument("--round", action="store_true",
                    help="nearly round object (apple, orange): its axes are arbitrary, so scale the AVERAGE of the three sides to --length")
    ap.add_argument("--chain", type=int, default=0,
                    help="also write chain.json: this many capsules (radius = --rest-z) following the object's curved centreline, "
                         "for the physics shape (world.py builds them from `chain:` in the config)")
    ap.add_argument("--straighten", type=float, default=0.0,
                    help="remove this share (0-1) of a curved object's bend, so its centreline stays within a few mm of the straight "
                         "physics capsule it is drawn over (the physics shape is not changed)")
    args = ap.parse_args()

    v, vt, faces = load_obj(Path(args.obj))
    c = v.mean(0)
    _, _, vh = np.linalg.svd(v - c, full_matrices=False)   # rows: principal axes, longest first
    R = vh.copy()
    if np.linalg.det(R) < 0:
        R[2] *= -1
    w = (v - c) @ R.T                                       # x = longest, z = thinnest (up)
    ext = w.max(0) - w.min(0)
    w *= args.length / (ext.mean() if args.round else ext[0])
    # centreline of a curved object: y as a quadratic in x. Straighten by shifting y, then put the middle of it on y = 0.
    cx = np.polyfit(w[:, 0], w[:, 1], 2)
    k = np.clip(args.straighten, 0.0, 1.0)
    w[:, 1] -= k * (np.polyval(cx, w[:, 0]) - cx[2])
    w[:, :2] -= (w.max(0)[:2] + w.min(0)[:2]) / 2
    slab = np.abs(w[:, 0]) < 0.008           # the middle, where the jaws close: its centre goes on the physics shape's axis
    w[:, 1] -= (w[slab, 1].max() + w[slab, 1].min()) / 2
    w[:, 2] -= w[:, 2].min() + args.rest_z
    out = ROOT / "assets" / "visuals" / args.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "mesh.obj", "w") as f:
        for p in w:
            f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for t in vt:
            f.write(f"vt {t[0]:.6f} {t[1]:.6f}\n")
        for tri in faces:
            f.write("f " + " ".join(f"{a + 1}/{b + 1}" if b >= 0 else f"{a + 1}" for a, b in tri) + "\n")
    if args.chain:
        import json

        length = float(w[:, 0].max() - w[:, 0].min())
        r, half = args.rest_z, length / 2 - args.rest_z            # capsule axis runs between the rounded ends
        bins = np.linspace(w[:, 0].min(), w[:, 0].max(), 25)
        cx_, cy_ = [], []
        for a, b in zip(bins[:-1], bins[1:]):
            m = (w[:, 0] >= a) & (w[:, 0] < b)
            if m.sum() > 5:
                cx_.append((a + b) / 2)
                cy_.append((w[m, 1].max() + w[m, 1].min()) / 2)    # middle of the visible silhouette in this slice
        coef = np.polyfit(cx_, cy_, 2)
        xs = np.linspace(-half, half, args.chain + 1)
        pts = [[round(float(x), 5), round(float(np.polyval(coef, x) - np.polyval(coef, 0.0)), 5), 0.0] for x in xs]
        json.dump({"radius": r, "points": pts, "note": "body frame; middle of the curve at the origin, tangent along +x"},
                  open(out / "chain.json", "w"), indent=1)
        print("chain", pts)
    im = Image.open(args.texture).convert("RGB")
    if max(im.size) > args.tex_px:
        im.thumbnail((args.tex_px, args.tex_px), Image.LANCZOS)
    im.save(out / "texture.png")
    ext = w.max(0) - w.min(0)
    print(f"{args.name}: {len(w)} vertices, {len(faces)} triangles, size {1000 * ext[0]:.0f} x {1000 * ext[1]:.0f} x {1000 * ext[2]:.0f} mm, "
          f"z from {1000 * w[:, 2].min():.1f} to {1000 * w[:, 2].max():.1f} mm -> {out}")


if __name__ == "__main__":
    main()
