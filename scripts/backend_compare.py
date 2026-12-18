"""Score every dumped crop with each backend and save the logits, so thresholds can be tuned offline (checklist 1.7.7).

    python3 -m scripts.backend_compare --crops datasets/crops_dev datasets/crops_personal --backends owl,clip,siglip --device cuda --out results/crop_scores.json

Reads <crops>/meta.json and <crops>/crops/*.png (written by scripts.dump_crops), builds the label list from the novel config exactly as the namer does, and writes
{"labels": [...], "queries": [...], "rows": [{"set", "file", "object", ..., "logits": {"owl": [...], "clip": [...], "siglip": [...]}}]}.
Small enough to download (a few hundred crops x ~20 labels x backends); the crops themselves never have to leave Colab.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from smartarm.perception import LabelSet
from smartarm.sim.novel import novel_config

MODELS = {"clip": "openai/clip-vit-large-patch14", "siglip": "google/siglip-base-patch16-224"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", nargs="+", required=True)
    ap.add_argument("--backends", default="owl,clip,siglip")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/crop_scores.json")
    ap.add_argument("--owl", default="google/owlv2-base-patch16-ensemble")
    ap.add_argument("--clip", default=MODELS["clip"])
    ap.add_argument("--siglip", default=MODELS["siglip"])
    args = ap.parse_args()

    labels = LabelSet.from_config(novel_config())
    names = labels.labels
    queries = [labels.query(n) for n in names]
    rows, imgs = [], []
    for d in args.crops:
        meta = json.load(open(Path(d) / "meta.json"))
        for m in meta:
            rows.append(dict(m, set=Path(d).name))
            imgs.append(np.array(Image.open(Path(d) / "crops" / m["file"]).convert("RGB")))
    print(f"{len(rows)} crops, {len(names)} labels", flush=True)

    for b in args.backends.split(","):
        if b == "owl":
            from smartarm.perception.openvocab import HFBackend
            be = HFBackend(owl=args.owl, sam=None, device=args.device)
        else:
            from smartarm.perception.clipscore import CropClassifier
            be = CropClassifier(getattr(args, b), device=args.device)
        out = []
        for i in range(0, len(imgs), 16):
            out.append(be.score_crops(imgs[i:i + 16], queries))
            print(f"{b}: {min(i + 16, len(imgs))}/{len(imgs)}", flush=True)
        z = np.concatenate(out)
        for r, row in zip(rows, z):
            r.setdefault("logits", {})[b] = [round(float(v), 3) for v in row]
        del be
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"labels": names, "queries": queries, "rows": rows}, open(args.out, "w"))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
