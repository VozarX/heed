"""Row 5.5: can OWLv2 find every object on the table WITHOUT any words? (for "clear the table", or things nobody can name)

In WSL, from the project folder (the photos objects3-5 of Dec 26):
    python3 scripts/desk_anything.py

OWLv2 gives each region an "is this an object" score that does not depend on the text. Per photo: take the regions by that score, drop repeats and parts of
an object already taken, outline each with SAM2, and ask depth whether something solid is there. Compared with the hand-marked boxes of desk_find.py.
  found   marked objects with a region on them (IoU >= 0.5, one region per object)
  false   regions on nothing marked: shadows, handles, printing on the notebook, bare table
PASS, fixed before the first run: at one threshold for all photos, at least 20 of 23 found and at most 2 false in total (the depth-first finder of Dec 26 made 7).
The threshold is also chosen on two photos and tried on the third, so that it is not only judged on the photos it was picked on.
Writes camera_desk/anything_<photo>.png and anything_owlv2.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desk_discovery as dd  # noqa: E402
from desk_find import REGION, TRUTH, openvocab  # noqa: E402

STEPS = [round(0.05 * i, 2) for i in range(1, 17)]
MAX_SHARE = 0.5                     # of the work area: larger regions are the table itself (a notebook lying at an angle fills 0.3)


def inside(a, b) -> float:
    """Share of box a that lies in box b."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)


def regions(boxes, score, floor: float = 0.05, most: int = 40, drop_parts: bool = True) -> list[tuple[float, tuple]]:
    """Best regions first, without repeats and without parts of a region already taken."""
    limit = MAX_SHARE * (REGION[2] - REGION[0]) * (REGION[3] - REGION[1])
    out: list[tuple[float, tuple]] = []
    for i in np.argsort(-score):
        b = tuple(float(v) for v in np.clip(boxes[i], 0, [640, 480, 640, 480]))
        cx, cy, area = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) * (b[3] - b[1])
        if score[i] < floor or len(out) >= most:
            break
        if not (REGION[0] <= cx <= REGION[2] and REGION[1] <= cy <= REGION[3]) or area < 200 or area > limit:
            continue
        if any(openvocab.iou(b, o) > 0.5 or (drop_parts and inside(b, o) > 0.8) for _, o in out):
            continue
        out.append((float(score[i]), b))
    return out


def count(rows, photos, t: float, solid: bool) -> tuple[int, int]:
    found = false = 0
    for p in photos:
        left = dict(TRUTH[p])
        for r in rows:
            if r["photo"] != p or r["score"] < t or (solid and not r["solid"]):
                continue
            hit = max(left, key=lambda n: openvocab.iou(r["box"], left[n]), default=None)
            if hit and openvocab.iou(r["box"], left[hit]) >= 0.5:
                del left[hit]
                found += 1
            else:
                false += 1
    return found, false


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="camera_desk")
    a = ap.parse_args()
    d = Path(a.dir)
    backend = openvocab.HFBackend()
    from PIL import Image, ImageDraw
    from scipy import ndimage

    rows, pics = [], {}
    for photo, truth in TRUTH.items():
        z = np.load(d / f"{photo}.npz")
        rgb = z["rgb"]
        frame = dd.CameraFrame(rgb, z["depth"], z["K"], 0.0)
        pos, rot = dd.table_pose(frame)
        hm = dd.height_map(dd.discovery.world_points(frame, pos, rot)[..., 2])
        boxes, obj, _ = backend.candidates(rgb, ["an object"], top_k=600)
        got = regions(np.asarray(boxes, float), 1 / (1 + np.exp(-np.asarray(obj, float))))
        masks = backend.segment(rgb, [b for _, b in got]) if got else []
        pics[photo] = (rgb, masks)
        for (s, b), m in zip(got, masks):
            near = max(truth, key=lambda n: openvocab.iou(b, truth[n]))
            rows.append(dict(photo=photo, score=round(s, 3), box=[round(v) for v in b], solid=bool(m.sum() > 50 and dd.rises(m, hm)),
                             on=near if openvocab.iou(b, truth[near]) >= 0.5 else None))
    (d / "anything_owlv2.json").write_text(json.dumps(rows, indent=1))

    photos, total = list(TRUTH), sum(len(t) for t in TRUTH.values())
    for p in photos:
        print(f"== {p}: regions by object score")
        for r in [r for r in rows if r["photo"] == p][:16]:
            print(f"  {r['score']:.2f}  {r['on'] or '-- nothing marked':18s} {'' if r['solid'] else '(depth: nothing solid)'}  box {r['box']}")
    best = {}
    for solid in (False, True):
        print(f"== {'only regions where depth agrees' if solid else 'colour image alone'}")
        for t in STEPS:
            f, x = count(rows, photos, t, solid)
            if f:
                print(f"  score >= {t:.2f}: found {f}/{total}, false {x}{'   PASS' if f >= 20 and x <= 2 else ''}")
        best[solid] = max(STEPS, key=lambda t: (lambda c: c[0] - c[1])(count(rows, photos, t, solid)))
        f = x = 0
        for p in photos:                                  # threshold from the other two photos, tried on this one
            rest = [q for q in photos if q != p]
            t = max(STEPS, key=lambda t: (lambda c: c[0] - c[1])(count(rows, rest, t, solid)))
            c = count(rows, [p], t, solid)
            f, x = f + c[0], x + c[1]
        print(f"  threshold picked on two photos, tried on the third: found {f}/{total}, false {x}")

    t = best[False]
    for p in photos:                                      # green = a marked object, red = nothing marked
        rgb, masks = pics[p]
        pic, here = rgb.copy(), [r for r in rows if r["photo"] == p]
        for r, m in zip(here, masks):
            if r["score"] >= t:
                pic[ndimage.binary_dilation(m, iterations=2) & ~m] = (0, 255, 0) if r["on"] else (255, 0, 0)
        im = Image.fromarray(pic).resize((1280, 960))
        dr = ImageDraw.Draw(im)
        for r in here:
            if r["score"] >= t:
                dr.text((2 * r["box"][0], max(2 * r["box"][1] - 14, 0)), f"{r['score']:.2f}", fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
        im.save(d / f"anything_{p}.png")
    print(f"pictures camera_desk/anything_*.png drawn at score >= {t:.2f}")


if __name__ == "__main__":
    main()
