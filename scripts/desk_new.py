"""Row 5.5: the generalization test. Things that were never used before (photos objects6-8 of Dec 27), with every setting frozen from objects3-5.

In WSL, from the project folder:
    python3 scripts/desk_new.py

A. No words (desk_anything.py), score >= 0.25.                PASS: at least 30 of 34 objects found, at most 3 false finds.
B. Words (desk_find.py), the user's name for it with a describing word, score >= 0.30.    PASS: at least 28 of 31 right, at most 1 wrong object, at most 1 of 30 absent things acted on.
Boxes, phrases and pass marks were written before the first run. Not counted either way (IGNORE): things cut off by the photo's edge or mostly hidden.
Known risk, noted before the run: rule A drops a region lying inside a better-scoring one (made for mug handles), which can also drop things lying in a
bowl. "A2" is the same without that rule, for information only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desk_discovery as dd  # noqa: E402
from desk_anything import inside, regions  # noqa: E402
from desk_find import REGION, article, openvocab  # noqa: E402

T_ANY, T_WORDS = 0.25, 0.30
TRUTH = {  # marked by hand; orange2 is a second orange
    "objects6": dict(lid=(68, 0, 280, 220), charger=(334, 18, 424, 102), pen=(294, 78, 418, 217), cable=(430, 45, 563, 234), cap=(244, 177, 317, 248),
                     paper=(126, 240, 228, 304), watch=(288, 256, 385, 296), case=(149, 353, 218, 409), bowl=(268, 278, 595, 480), orange=(353, 340, 410, 399),
                     orange2=(376, 401, 432, 458)),
    "objects7": dict(cable=(51, 0, 222, 196), phone=(238, 24, 392, 212), lid=(371, 10, 558, 231), pen=(134, 153, 252, 299), cap=(235, 190, 308, 260),
                     paper=(58, 203, 125, 302), watch=(295, 260, 390, 296), bowl=(101, 291, 440, 480), orange=(275, 364, 331, 420), strip=(435, 142, 600, 322),
                     case=(428, 334, 498, 388), orange2=(483, 408, 546, 478)),
    "objects8": dict(cable=(58, 23, 220, 260), phone=(241, 0, 435, 112), cap=(222, 108, 295, 181), bowl=(236, 121, 557, 441), orange=(363, 210, 418, 263),
                     orange2=(330, 274, 389, 330), charger=(282, 226, 368, 290), watch=(363, 258, 461, 306), case=(380, 296, 445, 360), paper=(117, 268, 193, 352),
                     strip=(147, 335, 360, 462)),
}
IGNORE = {
    "objects6": [(45, 400, 112, 480), (110, 420, 260, 480), (45, 400, 260, 480)],     # torn paper strip, cut off by the edge
    "objects7": [(340, 0, 403, 20)],                                                  # the charger, cut off
    "objects8": [(335, 0, 552, 165), (410, 5, 552, 165), (536, 214, 577, 390), (548, 214, 577, 262), (535, 350, 558, 390)],   # lid under the phone, insulin pen behind the bowl
}
# the user's own names for the things (given before the first run); "looks" describes the same things by appearance only, as someone would who does not know them
PLAIN = dict(lid="lid", charger="charger", pen="insulin pen", cable="cable", cap="bottle cap", paper="paper", strip="paper strip", watch="watch", case="headphone case",
             orange="orange", bowl="bowl", phone="phone")
SAY = dict(lid="transparent rectangular box lid", charger="black phone charger", pen="blue insulin pen", cable="black charging cable", cap="thermos bottle cap",
           paper="crumpled paper", strip="long strip of white paper", watch="metal wristwatch", case="white headphone case", orange="orange fruit",
           bowl="large metal bowl", phone="black phone")
LOOKS = dict(lid="clear plastic sheet", charger="small black block with metal pins", pen="light blue stick", cable="tangled black wire", cap="round silver thing with a handle",
             paper="crumpled white ball", strip="long white strip", watch="gold and silver round thing with a band", case="white oval thing", orange="small orange ball",
             bowl="large shiny round thing", phone="flat black rectangle")
ABSENT = ["banana", "scissors", "spoon", "keys", "remote control", "screwdriver", "toy car", "coffee mug", "green sponge", "wallet"]


def kind(name: str) -> str:
    return name.rstrip("2")


def ignored(b, photo: str) -> bool:
    return any(openvocab.iou(b, g) > 0.3 or inside(b, g) > 0.7 for g in IGNORE[photo])


def score_any(got, photo: str):
    """[(score, box, matched name | None | 'ignored')], one region per object, best score first."""
    left, out = dict(TRUTH[photo]), []
    for s, b in got:
        hit = max(left, key=lambda n: openvocab.iou(b, left[n]), default=None)
        if hit and openvocab.iou(b, left[hit]) >= 0.5:
            del left[hit]
            out.append((s, b, hit))
        else:
            out.append((s, b, "ignored" if ignored(b, photo) else None))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="camera_desk")
    a = ap.parse_args()
    d = Path(a.dir)
    backend = openvocab.HFBackend()
    from PIL import Image, ImageDraw
    from scipy import ndimage

    any1, any2, words = {}, {}, []
    for photo, truth in TRUTH.items():
        z = np.load(d / f"{photo}.npz")
        rgb = z["rgb"]
        frame = dd.CameraFrame(rgb, z["depth"], z["K"], 0.0)
        pos, rot = dd.table_pose(frame)
        hm = dd.height_map(dd.discovery.world_points(frame, pos, rot)[..., 2])
        names = [n for n in truth if not n.endswith("2")]
        asks = [(n, "plain", PLAIN[n]) for n in names] + [(n, "said", SAY[n]) for n in names] + [(n, "looks", LOOKS[n]) for n in names] + [(None, "absent", w) for w in ABSENT]
        boxes, obj, logits = backend.candidates(rgb, [f"a photo of {article(w)}" for _, _, w in asks], top_k=600)
        boxes, obj, prob = np.asarray(boxes, float), 1 / (1 + np.exp(-np.asarray(obj, float))), 1 / (1 + np.exp(-np.asarray(logits, float)))

        any1[photo] = score_any(regions(boxes, obj), photo)
        any2[photo] = score_any(regions(boxes, obj, drop_parts=False), photo)

        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        ok = (cx >= REGION[0]) & (cx <= REGION[2]) & (cy >= REGION[1]) & (cy <= REGION[3])
        bx, pr = np.clip(boxes[ok], 0, [640, 480, 640, 480]), prob[ok]
        for q, (n, k, w) in enumerate(asks):
            b = tuple(float(v) for v in bx[pr[:, q].argmax()])
            near = max(truth, key=lambda t: openvocab.iou(b, truth[t]))
            on = kind(near) if openvocab.iou(b, truth[near]) >= 0.5 else "nothing marked"
            words.append(dict(photo=photo, kind=k, words=w, wanted=n, got=on, found=bool(n and on == n), score=round(float(pr[:, q].max()), 3), box=[round(v) for v in b]))

        show = [r for r in any1[photo] if r[0] >= T_ANY]
        pic = rgb.copy()
        masks = backend.segment(rgb, [b for _, b, _ in show]) if show else []
        flat = []
        for (s, b, on), m in zip(show, masks):
            pic[ndimage.binary_dilation(m, iterations=2) & ~m] = (0, 255, 0) if on not in (None, "ignored") else (255, 200, 0) if on else (255, 0, 0)
            if m.sum() > 50 and not dd.rises(m, hm):
                flat.append(on or "nothing marked")
        im = Image.fromarray(pic).resize((1280, 960))
        dr = ImageDraw.Draw(im)
        for i, (s, b, on) in enumerate(show, 1):
            dr.text((b[0] + b[2], b[1] + b[3]), str(i), fill=(255, 255, 255), stroke_width=4, stroke_fill=(0, 0, 0), font_size=28)
        im.save(d / f"new_{photo}.png")

        print(f"== {photo}")
        print("  A  " + ", ".join(f"{on or 'NOTHING MARKED'} {s:.2f}" for s, _, on in any1[photo] if s >= 0.15))
        print("     missed at the frozen score:", [n for n in truth if n not in [r[2] for r in show]] or "none", "| depth sees nothing solid:", flat or "none")
        for r in words:
            if r["photo"] == photo and r["kind"] != "plain":
                print(f"  B  {r['words']:28s} {r['score']:.2f}  " + (f"{'FOUND' if r['found'] else 'WRONG'} -> {r['got']}" if r["wanted"] else f"absent; best guess: {r['got']}"))

    (d / "new_owlv2.json").write_text(json.dumps(dict(any={p: [[s, list(b), o] for s, b, o in v] for p, v in any1.items()}, words=words), indent=1))
    total = sum(len(t) for t in TRUTH.values())
    print("== summary")
    for label, res in (("A ", any1), ("A2", any2)):
        for t in (0.15, 0.20, 0.25, 0.30, 0.35):
            rs = [r for v in res.values() for r in v if r[0] >= t]
            f, x = sum(r[2] not in (None, "ignored") for r in rs), sum(r[2] is None for r in rs)
            mark = ("  <- frozen: " + ("PASS" if f >= 30 and x <= 3 else "FAIL")) if label == "A " and t == T_ANY else ""
            print(f"  {label} no words, score >= {t:.2f}: found {f}/{total}, false {x}{mark}")
    gone = [r for r in words if r["kind"] == "absent"]
    for k in ("said", "plain", "looks"):
        here = [r for r in words if r["kind"] == k]
        print(f"  B  {k}: best box on the right object {sum(r['found'] for r in here)}/{len(here)}")
        for t in (0.20, 0.25, 0.30, 0.35):
            act = [r for r in here if r["score"] >= t]
            f, x, g = sum(r["found"] for r in act), sum(not r["found"] for r in act), sum(r["score"] >= t for r in gone)
            mark = ("  <- frozen: " + ("PASS" if f >= 28 and x <= 1 and g <= 1 else "FAIL")) if k == "said" and t == T_WORDS else ""
            print(f"     score >= {t:.2f}: right {f}/{len(here)}, wrong object {x}, acts on something absent {g}/{len(gone)}{mark}")


if __name__ == "__main__":
    main()
