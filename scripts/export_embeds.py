"""Export unit-length SigLIP/CLIP embeddings of the dumped crops, so few-shot prototypes can be tuned offline (checklist 1.7.7).

    python3 -m scripts.export_embeds --crops datasets/crops_dev datasets/crops_personal --model google/siglip-base-patch16-224 --device cuda --out results/crop_embeds.npz

Row order matches the rows of results/crop_scores.json (same crops, same order). Saves img (n,d), txt (labels,d), scale, bias, labels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from smartarm.perception import LabelSet
from smartarm.perception.clipscore import CropClassifier
from smartarm.sim.novel import novel_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", nargs="+", required=True)
    ap.add_argument("--model", default="google/siglip-base-patch16-224")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/crop_embeds.npz")
    a = ap.parse_args()
    labels = LabelSet.from_config(novel_config())
    queries = [labels.query(n) for n in labels.labels]
    imgs, keys = [], []
    for d in a.crops:
        for m in json.load(open(Path(d) / "meta.json")):
            imgs.append(np.array(Image.open(Path(d) / "crops" / m["file"]).convert("RGB")))
            keys.append(f"{Path(d).name}/{m['file']}")
    clf = CropClassifier(a.model, a.device)
    img = clf.embed_images(imgs)
    scale, bias = clf.scale_bias()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, img=img.astype(np.float32), txt=clf.embed_texts(queries).astype(np.float32), scale=scale, bias=bias,
                        labels=np.array(labels.labels), keys=np.array(keys))
    print(f"{len(imgs)} crops -> {a.out}  (scale {scale:.2f}, bias {bias:.2f})")


if __name__ == "__main__":
    main()
