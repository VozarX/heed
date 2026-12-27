"""Row 5.5: can the planner model find the objects itself, instead of OWLv2? All nine photos (objects3-11), 84 hand-marked objects.

In WSL, from the project folder (18 calls to the configured LLM provider, sends the photos):
    python3 scripts/desk_boxes.py

The model gets the plain photo and returns a box and a name for every whole object. Compared with the hand-marked boxes, with and without reasoning, and
with SAM2 tightening each box (SAM2 is needed for the outline either way).
  found    marked objects with a box on them (IoU >= 0.5)       false  boxes on nothing marked (parts, printing, bare table)
  off      distance between the box centre and the marked centre, in cm on the table (about 0.093 cm per pixel at 0.57 m)
Written before the first run: it can REPLACE OWLv2 if it finds at least 76 of 84 with at most 8 false and is at most 1 cm off for 9 of 10 found objects.
If it only finds things OWLv2 missed, it is a second look. OWLv2 on the same photos: strict setting 70 of 84 with 13 false; loose setting misses 3 of the
61 in objects6-11 with 26 false.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desk_real  # noqa: E402,F401  (adds the marks of objects9-11)
import desk_find  # noqa: E402
import desk_new  # noqa: E402
import desk_plan as P  # noqa: E402

TRUTH = {**desk_find.TRUTH, **desk_new.TRUTH}
for _p in desk_find.TRUTH:
    desk_new.TRUTH[_p] = desk_find.TRUTH[_p]
    desk_new.IGNORE.setdefault(_p, [])
CM = 0.093
SYSTEM = "You locate objects in a photo taken from above a table, for a robot arm. Positions must be exact: the robot grasps where you point."
TEXT = """List every separate object on the table that a person could pick up on its own, including containers and things lying inside open containers.
Give whole objects only: no parts, caps, labels, pictures printed on packaging, pieces of food inside a meal, shadows or reflections, and not the table itself.
For each give a tight box [x0, y0, x1, y1]: x from 0 (left edge) to 1000 (right edge), y from 0 (top edge) to 1000 (bottom edge).
Answer with JSON only: {"objects": [{"name": "what it is", "box": [x0, y0, x1, y1]}, ...]}"""


def boxes_from(out: dict) -> list[tuple[str, tuple]]:
    res = []
    for o in out.get("objects") or []:
        b = o.get("box")
        if isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b):
            x0, x1 = sorted((b[0] * 0.64, b[2] * 0.64))
            y0, y1 = sorted((b[1] * 0.48, b[3] * 0.48))
            if x1 - x0 > 2 and y1 - y0 > 2:
                res.append((str(o.get("name", "")), (x0, y0, x1, y1)))
    return res


def compare(boxes, photo: str):
    """Match boxes to marks, best overlap first. (matches [(mark, iou, off_cm, index)], indices on nothing marked)"""
    truth, iou = TRUTH[photo], desk_find.openvocab.iou
    pairs = sorted(((iou(b, t), n, i) for i, b in enumerate(boxes) for n, t in truth.items()), reverse=True)
    used, hit = set(), []
    for v, n, i in pairs:
        if v >= 0.5 and i not in used and n not in [h[0] for h in hit]:
            b, t = boxes[i], truth[n]
            hit.append((n, v, CM * float(np.hypot((b[0] + b[2] - t[0] - t[2]) / 2, (b[1] + b[3] - t[1] - t[3]) / 2)), i))
            used.add(i)
    r = desk_find.REGION
    false = [i for i, b in enumerate(boxes) if i not in used and r[0] <= (b[0] + b[2]) / 2 <= r[2] and not desk_new.ignored(b, photo)]
    return hit, false


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="camera_desk")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--no-sam", action="store_true")
    a = ap.parse_args()
    d = Path(a.dir)
    from PIL import Image, ImageDraw
    from smartarm.llm import LLMClient
    client = LLMClient.from_config(name=a.provider)
    sam = None if a.no_sam else desk_find.openvocab.HFBackend(owl=None)
    print("finder:", client)
    log, total = [], sum(len(t) for t in TRUTH.values())
    table = []
    for think in (False, True):
        hits, tight, false, times, missed, cost = [], [], 0, [], [], 0.0
        print(f"######## reasoning {'on' if think else 'off'}")
        for photo in TRUTH:
            z = np.load(d / f"{photo}.npz")
            rgb = z["rgb"]
            msg = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [P.picture(z["rgb_sharp"] if "rgb_sharp" in z else rgb), {"type": "text", "text": TEXT}]}]
            r = client.chat(msg, max_tokens=12000 if think else 3000, json_mode=True, extra_body={"thinking": {"type": "enabled"}} if think else None)
            try:
                out = json.loads(r.text[r.text.index("{"): r.text.rindex("}") + 1])
            except ValueError:
                out = {}
                print(f"  {photo}: no usable answer ({r.completion_tokens} tokens)")
            got = boxes_from(out)
            hit, bad = compare([b for _, b in got], photo)
            hits += hit
            false += len(bad)
            miss = [n for n in TRUTH[photo] if n not in [h[0] for h in hit]]
            missed += [f"{photo[7:]}:{n}" for n in miss]
            times.append(r.seconds)
            cost += r.cost_usd
            if sam and got:
                masks = sam.segment(rgb, [b for _, b in got])
                snug = [(float(np.nonzero(m)[1].min()), float(np.nonzero(m)[0].min()), float(np.nonzero(m)[1].max()), float(np.nonzero(m)[0].max())) if m.sum() > 20 else b
                        for m, (_, b) in zip(masks, got)]
                tight += compare(snug, photo)[0]
            print(f"  {photo}: found {len(hit)}/{len(TRUTH[photo])}, false {len(bad)} {[got[i][0] for i in bad] or ''}, missed {miss or 'none'}  ({r.seconds:.0f} s)")
            im = Image.fromarray(rgb).resize((1280, 960))
            dr = ImageDraw.Draw(im)
            for i, (n, b) in enumerate(got):
                c = (255, 0, 0) if i in bad else (0, 255, 0)
                dr.rectangle([2 * v for v in b], outline=c, width=3)
                dr.text((2 * b[0] + 4, 2 * b[1] + 2), n, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0), font_size=18)
            im.save(d / f"boxes_{'think_' if think else ''}{photo}.png")
            log.append(dict(photo=photo, think=think, objects=[dict(name=n, box=list(b)) for n, b in got], seconds=r.seconds, tokens=r.completion_tokens))
        off = [h[2] for h in hits]
        near = float(np.mean([v <= 1 for v in off])) if off else 0.0
        ok = len(hits) >= 76 and false <= 8 and near >= 0.9
        table.append(f"  reasoning {'on ' if think else 'off'}: found {len(hits)}/{total}, false {false}; centre off by {np.median(off) if off else 0:.1f} cm (median), "
                     f"{100 * near:.0f}% within 1 cm; overlap {np.mean([h[1] for h in hits]) if hits else 0:.2f}; {np.median(times):.0f} s per photo; {cost:.3f} USD   -> {'CAN REPLACE OWLv2' if ok else 'NOT ENOUGH TO REPLACE OWLv2'}")
        if tight:
            o2 = [h[2] for h in tight]
            table.append(f"      tightened by SAM2: found {len(tight)}/{total}; centre off by {np.median(o2):.1f} cm, {100 * np.mean([v <= 1 for v in o2]):.0f}% within 1 cm; overlap {np.mean([h[1] for h in tight]):.2f}")
        table.append(f"      missed: {missed or 'none'}")
    (d / "boxes_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    print("== summary")
    print("\n".join(table))


if __name__ == "__main__":
    main()
