"""Dump what the namer sees, once, so every backend and every threshold can be compared offline (checklist 1.7.7).

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python -m scripts.dump_crops --out datasets/crops_dev --first-seed 200 --layouts 100 [--mode personal] [--refine sam --device cuda]

Per layout: discover candidates (depth + RGB, optional SAM2), match each to the true object by mask IoU (truth is only used to write the label
file, never by the namer), and save the greyed crop exactly as the namer crops it. Output:
  <out>/crops/s<seed>_<object>.png   crop (RGB uint8)
  <out>/meta.json                    one row per candidate: seed, truth object, tier, goal, personal flag, footprint length/width/top_z, iou
Unmatched candidates are saved as `extra` (fragments of thin items like glasses end up here; `layout_personal` marks layouts where an extra could be a piece of a personal item). Seeds: dev 200-499 only for tuning; 1000+ is held out (the script says so).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from smartarm.hardware.sim_arm import SimArm
from smartarm.perception import GenericLocator, LabelSet, SamRefiner
from smartarm.perception.naming import crop_candidate
from smartarm.sim.novel import novel_config, reset_novel
from smartarm.skills import ClassicalSkills


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/crops_dev")
    ap.add_argument("--first-seed", type=int, default=200)
    ap.add_argument("--layouts", type=int, default=100)
    ap.add_argument("--mode", choices=["default", "personal"], default="default")
    ap.add_argument("--refine", choices=["none", "sam"], default="none")
    ap.add_argument("--sam", default="facebook/sam2.1-hiera-tiny")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.first_seed >= 1000:
        print("NOTE: seeds >= 1000 are the evaluation set. Do not change thresholds or rules after looking at these numbers.")
    out = Path(args.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    cfg = novel_config()
    personal = set(LabelSet.from_config(cfg).personal_items)
    rows = []
    with SimArm(cfg=cfg) as arm:
        w = arm.world
        refiner = None
        if args.refine == "sam":
            from smartarm.perception.openvocab import HFBackend
            refiner = SamRefiner(HFBackend(owl=None, sam=args.sam, device=args.device))
        scan = GenericLocator(w, refiner=refiner)
        sk = ClassicalSkills(arm, scanner=scan)
        for seed in range(args.first_seed, args.first_seed + args.layouts):
            names = reset_novel(w, seed, mode=args.mode)
            sk.recover({})
            start = {n: p.position.copy() for n, p in w.object_poses().items() if n in names}
            targets = scan.locate_all()
            frame, cands = scan.last_frame, [t.candidate for t in targets]
            truth = w.render_masks("overhead")
            for i, c in enumerate(cands):
                best, bi = None, 0.0
                for n in names:
                    v = iou(c.mask, truth[n])
                    if v > bi:
                        best, bi = n, v
                name = best if best and bi > 0.3 and np.linalg.norm(c.centroid[:2] - start[best][:2]) < 0.03 else "extra"
                o = w.object_cfg.get(name, {}) if name != "extra" else {}
                fn = f"s{seed}_{name}.png" if name != "extra" else f"s{seed}_extra{i}.png"
                Image.fromarray(crop_candidate(frame.rgb, c.mask)).save(out / "crops" / fn)
                rows.append(dict(file=fn, seed=seed, object=name, tier=o.get("tier"), goal=o.get("goal"), personal=name in personal,
                                 length=round(float(c.length), 4), width=round(float(c.width), 4), top_z=round(float(c.top_z), 4), iou=round(bi, 3),
                                 layout_personal=any(n in personal for n in names)))
            print(f"seed {seed}: {len(cands)} candidates", flush=True)
    json.dump(rows, open(out / "meta.json", "w"), indent=1)
    n_p = sum(r["personal"] for r in rows)
    print(f"{len(rows)} crops ({n_p} personal) -> {out}")


if __name__ == "__main__":
    main()
