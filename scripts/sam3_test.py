"""Row 5.5 test: does SAM 3 find what a phrase names on REAL table photos, and stay quiet about things that are not there (shadows, mug handles, the pot's edge)?

    pip install -U "transformers>=5" torch pillow numpy        # in a fresh venv: do not touch lr_venv
    huggingface-cli login                                       # the model facebook/sam3 is gated: accept Meta's licence on its Hugging Face page first
    python3 scripts/sam3_test.py                                # every camera_desk/objects*.npz, default phrases
    python3 scripts/sam3_test.py --frames camera_desk/objects3.npz --present "mug,pen,banana" --absent "laptop,scissors"

For each frame and each phrase SAM 3 returns instances (mask, box, score). Writes to --out (default camera_desk/sam3):
  <frame>_sheet.png   one tile per phrase: the photo with the found instances outlined and their scores; phrases with no instance say "none"
  <frame>.json        per phrase: number of instances, scores, areas in pixels, boxes
  summary.md          a table: rows = phrases, columns = frames, cell = count (best score)
Phrases come in three groups so that the answer can be read off the table:
  present   things that are on the table (set with --present; the default is a guess from the earlier naming runs, edit it to match your photos)
  absent    things that are NOT there: any hit is a false alarm
  probes    generic words ("object", "shadow"): what does "find everything" give, and does "shadow" find the shadows?
Nothing here uses the robot or the depth yet: this only asks whether the finder can be trusted by name. Threshold 0.5 as in the model card; --threshold to change.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PRESENT = "mug,bowl,wallet,notebook,envelope,sponge,piece of cloth,orange,pen,banana,bottle,drinking glass"
ABSENT = "laptop,scissors,keys,cat,traffic cone"
PROBES = "object,shadow"
COLORS = [(255, 64, 64), (64, 200, 64), (64, 128, 255), (255, 200, 0), (200, 64, 255), (0, 220, 220), (255, 128, 0), (160, 160, 160)]


def draw_tile(rgb: np.ndarray, masks, boxes, scores, label: str) -> Image.Image:
    """The photo with every instance tinted and outlined, its score at the box corner, the phrase and the count on top."""
    img = Image.fromarray(rgb).convert("RGB")
    base = np.asarray(img).astype(np.float32)
    for i, m in enumerate(masks):
        m = np.asarray(m).astype(bool)
        c = np.array(COLORS[i % len(COLORS)], np.float32)
        base[m] = 0.55 * base[m] + 0.45 * c
        edge = m & ~np.pad(m, 1)[2:, 1:-1] | m & ~np.pad(m, 1)[:-2, 1:-1] | m & ~np.pad(m, 1)[1:-1, 2:] | m & ~np.pad(m, 1)[1:-1, :-2]
        base[edge] = c
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for i, (b, s) in enumerate(zip(boxes, scores)):
        x0, y0 = float(b[0]), float(b[1])
        d.text((x0 + 2, max(y0 - 11, 0)), f"{float(s):.2f}", fill=COLORS[i % len(COLORS)])
    d.rectangle([0, 0, img.width, 14], fill=(0, 0, 0))
    d.text((3, 1), f'"{label}": ' + (f"{len(masks)} found" if len(masks) else "none"), fill=(255, 255, 255))
    return img


def sheet(tiles: list[Image.Image], cols: int = 4) -> Image.Image:
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * w, rows * h), (20, 20, 20))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * w, (i // cols) * h))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="*", default=None, help="camera_desk/*.npz (key 'rgb'); default: camera_desk/objects*.npz")
    ap.add_argument("--present", default=PRESENT)
    ap.add_argument("--absent", default=ABSENT)
    ap.add_argument("--probes", default=PROBES)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default="camera_desk/sam3")
    ap.add_argument("--tile-only", action="store_true", help="skip the model: only test the drawing on fake masks")
    a = ap.parse_args()

    files = [Path(f) for f in a.frames] if a.frames else sorted(p for p in Path("camera_desk").glob("objects*.npz") if re.fullmatch(r"objects\d*", p.stem))   # not objects3_sam_masks.npz
    groups = {"present": [p.strip() for p in a.present.split(",") if p.strip()], "absent": [p.strip() for p in a.absent.split(",") if p.strip()],
              "probes": [p.strip() for p in a.probes.split(",") if p.strip()]}
    phrases = [(g, p) for g, ps in groups.items() for p in ps]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.tile_only:
        rgb = np.load(files[0])["rgb"]
        m = np.zeros(rgb.shape[:2], bool); m[100:200, 150:300] = True
        draw_tile(rgb, [m], [(150, 100, 300, 200)], [0.91], "fake").save(out / "tile_test.png")
        print("wrote", out / "tile_test.png")
        return

    import torch
    from transformers import Sam3Model, Sam3Processor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, flush=True)
    model = Sam3Model.from_pretrained("facebook/sam3").to(dev).eval()
    processor = Sam3Processor.from_pretrained("facebook/sam3")

    table: dict[str, dict[str, str]] = {p: {} for _, p in phrases}
    for f in files:
        rgb = np.load(f)["rgb"]
        image = Image.fromarray(rgb).convert("RGB")
        t0, tiles, rows = time.time(), [], {}
        for group, phrase in phrases:
            inputs = processor(images=image, text=phrase, return_tensors="pt").to(dev)
            with torch.no_grad():
                outputs = model(**inputs)
            res = processor.post_process_instance_segmentation(outputs, threshold=a.threshold, mask_threshold=0.5,
                                                               target_sizes=inputs.get("original_sizes").tolist())[0]
            masks = [m.cpu().numpy() if hasattr(m, "cpu") else np.asarray(m) for m in res["masks"]]
            boxes = [b.cpu().numpy() if hasattr(b, "cpu") else np.asarray(b) for b in res["boxes"]]
            scores = [float(s) for s in res["scores"]]
            rows[phrase] = dict(group=group, n=len(masks), scores=[round(s, 3) for s in scores], areas=[int(m.sum()) for m in masks],
                                boxes=[[round(float(v), 1) for v in b] for b in boxes])
            table[phrase][f.stem] = f"{len(masks)} ({max(scores):.2f})" if scores else "0"
            tiles.append(draw_tile(rgb, masks, boxes, scores, f"{phrase} [{group}]"))
            print(f"{f.stem:10s} {group:8s} {phrase:16s} {len(masks)} found {rows[phrase]['scores']}", flush=True)
        sheet(tiles).save(out / f"{f.stem}_sheet.png")
        (out / f"{f.stem}.json").write_text(json.dumps(dict(frame=str(f), threshold=a.threshold, seconds=round(time.time() - t0), phrases=rows), indent=1))
    names = [f.stem for f in files]
    lines = ["| group | phrase | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for g, p in phrases:
        lines.append(f"| {g} | {p} | " + " | ".join(table[p].get(n, "") for n in names) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
