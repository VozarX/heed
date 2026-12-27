"""SAM 3 latency benchmark: what does ONE command ("pick up the pen") cost, and what do bf16 and image-embedding reuse buy?

Run on the GPU you care about (Colab T4). Needs HF access to facebook/sam3 and one photo (camera_desk/objects3.npz, key 'rgb').
Times model forward + mask post-processing separately, with GPU syncs, after warm-up. Also checks that bf16 finds the same thing as fp32.

  python scripts/sam3_bench.py [--frame camera_desk/objects3.npz] [--phrase pen] [--runs 10]
"""
from __future__ import annotations

import argparse
import statistics as st
import time

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

PHRASES = ["mug", "bowl", "wallet", "notebook", "envelope", "sponge", "piece of cloth", "orange", "pen", "banana", "bottle", "drinking glass",
           "laptop", "scissors", "keys", "cat", "traffic cone", "object", "shadow"]


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn, runs: int, warm: int = 2) -> tuple[float, float]:
    for _ in range(warm):
        fn()
    sync()
    ts = []
    for _ in range(runs):
        sync(); t = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t)
    return st.median(ts), min(ts)


def iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="camera_desk/objects3.npz")
    ap.add_argument("--phrase", default="pen")
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)
    image = Image.fromarray(np.load(a.frame)["rgb"]).convert("RGB")
    model = Sam3Model.from_pretrained("facebook/sam3").to(dev).eval()
    print("model loaded; loading processor", flush=True)
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    print("processor loaded; timing (a few minutes on a T4)", flush=True)
    rows, found = [], {}

    for dtype_name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        if dtype_name == "bf16" and dev == "cpu":
            break
        model.to(dtype)
        print(f"--- {dtype_name} ---", flush=True)

        def pix():
            return proc(images=image, return_tensors="pt").to(dev)

        def post(outputs, sizes):
            return proc.post_process_instance_segmentation(outputs, threshold=0.5, mask_threshold=0.5, target_sizes=sizes)[0]

        img = pix(); sizes = img["original_sizes"].tolist()
        pv = img["pixel_values"].to(dtype)
        txt = proc(text=a.phrase, return_tensors="pt").to(dev)

        @torch.no_grad()
        def naive():                                       # what sam3_test.py does: image + text every call
            inp = proc(images=image, text=a.phrase, return_tensors="pt").to(dev)
            inp["pixel_values"] = inp["pixel_values"].to(dtype)
            return model(**inp)

        with torch.no_grad():
            ve = model.get_vision_features(pixel_values=pv)

        @torch.no_grad()
        def encode():
            return model.get_vision_features(pixel_values=pv)

        @torch.no_grad()
        def text_only():                                   # image embedding already computed
            return model(vision_embeds=ve, **txt)

        for label, fn in (("one phrase, image+text every call", naive), ("encode image once", encode), ("one more phrase, embedding reused", text_only)):
            med, best = timed(fn, a.runs)
            rows.append((dtype_name, label, med * 1000, best * 1000))
            print(f"[{dtype_name}] {label}: median {med * 1000:.0f} ms", flush=True)
        out = text_only()
        try:
            med, _ = timed(lambda: post(out, sizes), a.runs)
            rows.append((dtype_name, "mask post-processing", med * 1000, _ * 1000))
            r = post(out, sizes)
            found[dtype_name] = (len(r["scores"]), [round(float(s), 3) for s in r["scores"]], [[float(v) for v in b] for b in r["boxes"]])
        except Exception as e:                              # bf16 post-processing may want float tensors
            print(f"[{dtype_name}] post-processing failed: {type(e).__name__}: {e}")
        # all 19 phrases of the earlier test, embedding reused
        def all_phrases():
            with torch.no_grad():
                for p in PHRASES:
                    model(vision_embeds=ve, **proc(text=p, return_tensors="pt").to(dev))
        med, best = timed(all_phrases, max(2, a.runs // 3), warm=1)
        rows.append((dtype_name, f"all {len(PHRASES)} phrases, embedding reused", med * 1000, best * 1000))
        print(f"[{dtype_name}] all {len(PHRASES)} phrases, embedding reused: median {med * 1000:.0f} ms", flush=True)

    print(f"\n| dtype | step (phrase '{a.phrase}') | median ms | best ms |\n|---|---|---|---|")
    for d, l, m, b in rows:
        print(f"| {d} | {l} | {m:.0f} | {b:.0f} |")
    if "fp32" in found and "bf16" in found:
        (n0, s0, b0), (n1, s1, b1) = found["fp32"], found["bf16"]
        same = n0 == n1 and all(iou(x, y) > 0.9 for x, y in zip(b0, b1))
        print(f"\nfp32 found {n0} {s0}; bf16 found {n1} {s1}; same objects (box IoU>0.9): {same}")
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
