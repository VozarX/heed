"""Why does real SAM not flag touching blocks? Prints, per layout, what SAM returns for the pair's box and for the two end probes.

    python3 -m scripts.sam_pair_debug --layouts 6      (headless: xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw ...)
Saves output/sam_debug/seed<N>.png (rgb crop, depth cluster, SAM box mask, probe masks, multimask options for each probe).
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from scripts.singulation_trials import build_pair, iou
from smartarm.hardware.sim_arm import SimArm
from smartarm.perception import GenericLocator
from smartarm.perception.openvocab import HFBackend
from smartarm.perception import SamRefiner
from smartarm.perception.refine import end_points, interior_point


def multimask(b, rgb, point, box=None):
    from PIL import Image
    kw = dict(input_points=[[[[float(point[0]), float(point[1])]]]], input_labels=[[[1]]])
    if box is not None:
        kw["input_boxes"] = [[[float(v) for v in box]]]
    inp = b.sam_proc(images=Image.fromarray(rgb), return_tensors="pt", **kw).to(b.device)
    with b.torch.no_grad():
        out = b.sam(**inp, multimask_output=True)
    m = b.sam_proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0]
    m = np.asarray(m).reshape(-1, *np.asarray(m).shape[-2:]) > 0
    s = out.iou_scores.cpu().numpy().reshape(-1)
    return m, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", type=int, default=6)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--single", default="", help="object name: ordinary layouts (no pair), debug that object's cluster, e.g. orange")
    ap.add_argument("--sam", default="facebook/sam2.1-hiera-tiny")
    a = ap.parse_args()
    os.makedirs("output/sam_debug", exist_ok=True)
    b = HFBackend(owl=None, sam=a.sam, device="cpu")
    rng = np.random.default_rng(1)
    with SimArm() as arm:
        w = arm.world
        loc = GenericLocator(w)
        for seed in range(a.first_seed, a.first_seed + a.layouts):
            if a.single:
                w.reset(seed)
            elif build_pair(w, seed, rng) is None:
                continue
            frame, cands = loc.scan()
            truth = w.render_masks("overhead")
            both = truth[a.single] if a.single else truth["blue_block"] | truth["green_block"]
            pair = [c for c in cands if iou(c.mask, both) > 0.6]
            print(f"\nseed {seed}: {len(cands)} candidates; pair cluster found: {len(pair)}")
            if not pair:
                continue
            c = pair[0]
            m = c.mask
            ys, xs = np.nonzero(m)
            box = (xs.min() - 4, ys.min() - 4, xs.max() + 4, ys.max() + 4)
            pt = interior_point(m)
            print(f"  depth cluster {m.sum()} px, truth pair {both.sum()} px, true blue {truth['blue_block'].sum()} green {truth['green_block'].sum()}")
            bm = b.segment_points(frame.rgb, [pt], [box])[0]
            print(f"  box+point mask: {bm.sum()} px  IoU with cluster {iou(bm, m):.2f}  cover {(bm & m).sum() / m.sum():.2f}")
            rows = [m, bm]
            chosen, ref = [], SamRefiner(b)
            for k, p in enumerate(end_points(m)):
                pm = b.segment_points(frame.rgb, [p])[0]
                inblue, ingreen = bool(truth["blue_block"][p[1], p[0]]), bool(truth["green_block"][p[1], p[0]])
                print(f"  probe {k} at {p} (on blue={inblue}, green={ingreen}): point-only mask {pm.sum()} px, cover of cluster {(pm & m).sum() / m.sum():.2f}, "
                      f"IoU with blue {iou(pm, truth['blue_block']):.2f} green {iou(pm, truth['green_block']):.2f}")
                rows.append(pm)
                mm, sc = multimask(b, frame.rgb, p)
                for j in range(len(mm)):
                    print(f"      multimask {j}: {mm[j].sum()} px score {sc[j]:.2f} IoU blue {iou(mm[j], truth['blue_block']):.2f} green {iou(mm[j], truth['green_block']):.2f}")
                    rows.append(mm[j])
                chosen.append(ref._part((mm, sc), p, m))
            if len(chosen) == 2:
                print(f"  refiner: parts cover {[round(float((q & m).sum() / m.sum()), 2) for q in chosen]}, IoU between parts {iou(*chosen):.2f}, "
                      f"split verdict {ref._split(m, chosen)}; box mask IoU {iou(bm, m):.2f} cover {(bm & m).sum() / m.sum():.2f} -> "
                      f"{'ok' if iou(bm, m) > ref.min_iou and (bm & m).sum() / m.sum() >= ref.min_cover else 'DISAGREES'}")
            try:
                from PIL import Image
                x0, y0, x1, y1 = [int(v) for v in (max(box[0] - 20, 0), max(box[1] - 20, 0), box[2] + 20, box[3] + 20)]
                tiles = [frame.rgb[y0:y1, x0:x1]]
                for r in rows:
                    t = frame.rgb[y0:y1, x0:x1].copy()
                    t[r[y0:y1, x0:x1]] = (0.5 * t[r[y0:y1, x0:x1]] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
                    tiles.append(t)
                Image.fromarray(np.concatenate(tiles, axis=1)).resize((len(tiles) * (x1 - x0) * 3, (y1 - y0) * 3)).save(f"output/sam_debug/seed{seed}.png")
            except Exception as e:
                print("  (no image:", e, ")")


if __name__ == "__main__":
    main()
