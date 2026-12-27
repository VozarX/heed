"""Row 5.5: can a text-prompted detector find what a command names on real photos? (OWLv2 + SAM2, both already on the laptop)

In WSL, from the project folder (the photos objects3-5 of Dec 26):
    python3 scripts/desk_find.py

For each photo it asks for every object that is there, once with a plain word ("a sponge") and once as a person might say it ("a green sponge"), and for
ten things that are NOT there. HEED would act on the best-scoring box, so that is what is checked:
  found    the best box is on the right object (IoU >= 0.5 with the hand-marked box)
  score    OWLv2's own 0-1 score. It must be high for things that are there and low for things that are not, or HEED cannot tell "not here"
  height   does depth say something solid is there (desk_discovery.rises)?
The boxes, phrases and thresholds in this file were fixed before the first run. Writes camera_desk/find_<photo>.png and find_owlv2.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desk_discovery as dd  # noqa: E402  (also sets up the light smartarm.perception import)

openvocab = dd.importlib.import_module("smartarm.perception.openvocab")

SAY = {"mug": "coffee mug", "pen": "black and white pen", "sponge": "green sponge", "wallet": "black leather wallet", "orange": "orange fruit",
       "box": "small blue box", "notebook": "brown paper notebook", "glass": "clear glass cup"}
ABSENT = ["banana", "apple", "phone", "keys", "scissors", "spoon", "bottle", "remote control", "screwdriver", "toy car"]
TRUTH = {  # x0, y0, x1, y1 in pixels of the 640x480 photo, marked by hand
    "objects3": dict(mug=(62, 258, 241, 375), pen=(141, 131, 235, 261), sponge=(201, 86, 327, 217), wallet=(324, 62, 473, 203), orange=(360, 200, 416, 253),
                     box=(244, 234, 349, 336), notebook=(293, 200, 571, 476)),
    "objects4": dict(mug=(497, 122, 618, 285), pen=(101, 324, 194, 457), sponge=(102, 207, 223, 288), wallet=(199, 69, 343, 202), orange=(411, 143, 462, 198),
                     box=(465, 373, 576, 480), notebook=(213, 257, 430, 480), glass=(403, 268, 501, 350)),
    "objects5": dict(mug=(256, 118, 402, 261), pen=(167, 285, 185, 441), sponge=(146, 98, 271, 231), wallet=(267, 370, 405, 480), orange=(526, 176, 584, 231),
                     box=(178, 316, 272, 413), notebook=(336, 187, 603, 464), glass=(76, 205, 170, 271)),
}
REGION = (75, 0, 600, 480)          # the work area: a towel, a pot and another glass lie outside it, at the left edge


def article(w: str) -> str:
    return w if w in ("keys", "scissors") else ("an " if w[0] in "aeiou" else "a ") + w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="camera_desk")
    a = ap.parse_args()
    d = Path(a.dir)
    backend = openvocab.HFBackend()
    from PIL import Image, ImageDraw
    from scipy import ndimage

    rows = []
    for photo, truth in TRUTH.items():
        z = np.load(d / f"{photo}.npz")
        rgb = z["rgb"]
        frame = dd.CameraFrame(rgb, z["depth"], z["K"], 0.0)
        pos, rot = dd.table_pose(frame)
        hm = dd.height_map(dd.discovery.world_points(frame, pos, rot)[..., 2])
        asks = [(n, "plain", n) for n in truth] + [(n, "said", SAY[n]) for n in truth] + [(None, "absent", w) for w in ABSENT]
        boxes, _, logits = backend.candidates(rgb, [f"a photo of {article(w)}" for _, _, w in asks], top_k=600)
        boxes, prob = np.asarray(boxes, float), 1 / (1 + np.exp(-np.asarray(logits, float)))
        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        ok = (cx >= REGION[0]) & (cx <= REGION[2]) & (cy >= REGION[1]) & (cy <= REGION[3])
        boxes, prob = np.clip(boxes[ok], 0, [640, 480, 640, 480]), prob[ok]
        best = prob.argmax(0)
        masks = backend.segment(rgb, [tuple(boxes[b]) for b in best])
        pic = rgb.copy()
        labels = []
        for (name, kind, words), b, m, q in zip(asks, best, masks, range(len(asks))):
            hit = max(truth, key=lambda t: openvocab.iou(tuple(boxes[b]), truth[t]))
            on = hit if openvocab.iou(tuple(boxes[b]), truth[hit]) >= 0.5 else "nothing marked"
            rows.append(dict(photo=photo, kind=kind, words=words, wanted=name, got=on, found=bool(name and on == name), score=round(float(prob[b, q]), 3),
                             solid=bool(m.sum() > 50 and dd.rises(m, hm)), box=[round(float(v)) for v in boxes[b]]))
            if kind == "said":
                pic[ndimage.binary_dilation(m, iterations=2) & ~m] = (0, 255, 0) if on == name else (255, 0, 0)
                labels.append((boxes[b], f"{words} {prob[b, q]:.2f}"))
        im = Image.fromarray(pic).resize((1280, 960))
        dr = ImageDraw.Draw(im)
        for bx, t in labels:
            dr.text((2 * bx[0], max(2 * bx[1] - 14, 0)), t, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
        im.save(d / f"find_{photo}.png")
        print(f"== {photo}")
        for r in rows:
            if r["photo"] == photo:
                print(f"  {r['kind']:6s} {r['words']:22s} score {r['score']:.2f}  " + (f"{'FOUND' if r['found'] else 'WRONG'} -> {r['got']}" if r["wanted"] else f"best guess: {r['got']}")
                      + ("" if r["solid"] else "  (depth: nothing solid)"))
    (d / "find_owlv2.json").write_text(json.dumps(rows, indent=1))

    print("== summary")
    gone = [r for r in rows if r["kind"] == "absent"]
    for kind in ("plain", "said"):
        here = [r for r in rows if r["kind"] == kind]
        print(f"  {kind}: best box on the right object {sum(r['found'] for r in here)}/{len(here)}")
        for t in (0.1, 0.2, 0.3, 0.4, 0.5):
            act = [r for r in here if r["score"] >= t]
            print(f"     acting at score >= {t}: right {sum(r['found'] for r in act)}/{len(here)}, wrong object {sum(not r['found'] for r in act)}/{len(here)}, "
                  f"acts on something absent {sum(r['score'] >= t for r in gone)}/{len(gone)}")


if __name__ == "__main__":
    main()
