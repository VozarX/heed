"""Row 5.5: name the objects that desk_discovery.py --sam found on a real photo, with the project's recogniser (SigLIP on greyed crops).

In WSL, from the project folder:
    python3 scripts/desk_naming.py --name objects2
    python3 scripts/desk_naming.py --name objects2 --words "mug,pen,sponge,notebook,box,phone"

Two answers per object:
  name   the best-matching words from a desk vocabulary (with things that are NOT on the table in it, so that a wrong answer is possible)
  HEED   what the project's present rules (configs/default.yaml: its labels, thresholds, personal items) would do: tidy, ask or leave.
         `tidy` for something the rules do not know is a mistake; `ask` is the safe answer.
Shares only compare the listed words with each other: 60% does not mean 60% sure. Writes camera_desk/<name>_named.png and .json.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if "smartarm.perception" not in sys.modules:      # as in desk_discovery.py: skip the package's __init__ (skills, MuJoCo)
    pkg = types.ModuleType("smartarm.perception")
    pkg.__path__ = [str(ROOT / "smartarm" / "perception")]
    sys.modules["smartarm.perception"] = pkg
naming = importlib.import_module("smartarm.perception.naming")
backends = importlib.import_module("smartarm.perception.backends")
from smartarm.config import load_config  # noqa: E402
from smartarm.hardware.base import CameraFrame  # noqa: E402

WORDS = ("mug,drinking glass,pen,sponge,notebook,gift box,phone,keys,wallet,pair of glasses,earbuds case,bank card,scissors,tape measure,remote control,"
         "bottle,bowl,spoon,apple,orange,banana,toy block,envelope,piece of cloth,battery")


def attached_to(i: int, masks, heights) -> int | None:
    """The bigger and taller object that object i touches, if any. Shadows (which borrow height from the object casting them: the depth image smears)
    and parts such as a mug handle look like small objects beside a big one. Nothing should be done with them until the big one has moved and the
    camera has looked again. On the Dec 26 photos this held back all 4 shadows; 2 of them would have been tidied as fruit."""
    from scipy import ndimage
    near = ndimage.binary_dilation(masks[i], iterations=6)
    big = [j for j in range(len(masks)) if j != i and masks[j].sum() > masks[i].sum() and heights[j] > heights[i] and (near & masks[j]).any()]
    return max(big, key=lambda j: masks[j].sum()) if big else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="objects2")
    ap.add_argument("--dir", default="camera_desk")
    ap.add_argument("--words", default=WORDS, help="comma-separated")
    a = ap.parse_args()
    d = Path(a.dir)
    z = np.load(d / f"{a.name}.npz")
    masks = np.load(d / f"{a.name}_sam_masks.npz")["masks"]
    sizes = json.loads((d / f"{a.name}_sam.json").read_text())["objects"]
    rgb = z["rgb"]
    words = [w.strip() for w in a.words.split(",") if w.strip()]

    cfg = load_config()
    labels = backends.siglip_labels(cfg)
    backend = backends.make_siglip_backend(cfg, labels)
    crops = [naming.crop_candidate(rgb, m) for m in masks]
    logits = np.asarray(backend.base.score_crops(crops, [f"a photo of a {w}" for w in words]), float) / backend.temperature
    share = np.exp(logits - logits.max(1, keepdims=True))
    share /= share.sum(1, keepdims=True)

    cands = [types.SimpleNamespace(mask=m, length=s["length_cm"] / 100, width=s["width_cm"] / 100) for m, s in zip(masks, sizes)]
    naming.CandidateNamer(labels, backend)(CameraFrame(rgb, None, None, 0.0), cands)

    heights = [s["height_cm"] for s in sizes]
    for i, c in enumerate(cands):
        j = attached_to(i, masks, heights)
        if j is not None and c.action != "leave":
            c.action, c.why = "look again", f"touches {j}, which is bigger and taller"
    rows = []
    for i, (s, c) in enumerate(zip(sizes, cands)):
        top = np.argsort(-share[i])[:3]
        rows.append(dict(id=i, size_cm=[s["length_cm"], s["width_cm"], s["height_cm"]], top=[[words[j], round(float(share[i, j]), 2)] for j in top],
                         heed=dict(action=c.action, label=c.label, share=round(c.label_score, 2), why=c.why)))
    (d / f"{a.name}_named.json").write_text(json.dumps(rows, indent=2))

    from PIL import Image, ImageDraw
    from scipy import ndimage
    pic = rgb.copy()
    for m in masks:
        pic[ndimage.binary_dilation(m, iterations=2) & ~m] = (255, 0, 255)
    im = Image.fromarray(pic).resize((1280, 960))
    dr = ImageDraw.Draw(im)
    for r, m in zip(rows, masks):
        v, u = np.argwhere(m).mean(0) * 2
        dr.text((u - 40, v - 8), f"{r['id']}: {r['top'][0][0]} {100 * r['top'][0][1]:.0f}%", fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
    im.save(d / f"{a.name}_named.png")
    for r in rows:
        h = r["heed"]
        print(f"{r['id']}  " + "  ".join(f"{w} {100 * p:.0f}%" for w, p in r["top"]) + f"   | HEED now: {h['action']} ({h['label']} {100 * h['share']:.0f}%{', ' + h['why'] if h['why'] else ''})")
    print("saved", (d / f"{a.name}_named.png").resolve())


if __name__ == "__main__":
    main()
