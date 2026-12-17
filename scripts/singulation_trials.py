"""1.7.5: two blocks lie face to face (one depth cluster). Does the pipeline notice, push them apart and then pick both?

    python3 -m scripts.singulation_trials --layouts 12 [--refine oracle|sam] [--self-labels output/self_labels]

Per layout (seeds from --first-seed): blue and green block touching (0.2 mm gap) at a random heading where the first reset put the
blue block; the other four objects parked far away. Steps: scan (is the pair flagged ambiguous?) -> singulate (push, scan again: two
separate candidates?) -> pick both blocks from the new scan. The sim's own masks stand in for SAM2 with --refine oracle (default);
--refine sam uses the real model. Run headless: xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.singulation_trials
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np

from smartarm.hardware.sim_arm import SimArm
from smartarm.perception import GenericLocator, SamRefiner, SelfLabelLog, SimPromptSegmenter
from smartarm.skills import ClassicalSkills
from smartarm.stats import wilson

ORIGIN = np.array([0.0388, 0.0])      # the spawn fan's centre (configs/default.yaml): pairs stay inside its radius band


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def free_of_containers(w, xy, margin=0.035) -> bool:
    for c in w.containers.values():
        if c["shape"] == "circle":
            if np.linalg.norm(np.asarray(xy) - c["center"]) < c["inner_radius"] + 0.004 + margin:
                return False
        else:
            if (abs(xy[0] - c["center"][0]) < c["inner_half"][0] + 0.004 + margin
                    and abs(xy[1] - c["center"][1]) < c["inner_half"][1] + 0.004 + margin):
                return False
    return True


def build_pair(w, seed, rng):
    w.reset(seed)
    anchor = w.object_poses()["blue_block"].position[:2].copy()
    others = [n for n in w.object_cfg if n not in ("blue_block", "green_block")]
    for _ in range(40):
        th = rng.uniform(0, 2 * math.pi)
        other = anchor + 0.0302 * np.array([math.cos(th), math.sin(th)])
        if (free_of_containers(w, other) and free_of_containers(w, anchor)
                and all(0.135 < np.linalg.norm(q - ORIGIN) < 0.26 for q in (anchor, other))):
            break
    else:
        return None
    for i, n in enumerate(others):                  # the rest of the objects leave the scene (they fall to the floor, far away)
        w.put_object(n, 1.0 + 0.3 * i, 1.0, -0.2, 0.0)
    w.put_object("blue_block", *anchor, None, th)
    w.put_object("green_block", *other, None, th)
    return th


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", type=int, default=12)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--refine", choices=["oracle", "sam"], default="oracle")
    ap.add_argument("--sam", default="facebook/sam2.1-hiera-tiny")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--self-labels", default="")
    ap.add_argument("--tilt", type=float, default=None, help="push direction tilted this many degrees away from the neighbour (default 20)")
    ap.add_argument("--push", type=float, default=None, help="push distance in metres (default 0.055)")
    args = ap.parse_args()

    rng, rows, t0 = np.random.default_rng(1), [], time.time()
    with SimArm() as arm:
        w = arm.world
        if args.refine == "sam":
            from smartarm.perception.openvocab import HFBackend
            backend = HFBackend(owl=None, sam=args.sam, device=args.device)
        else:
            backend = SimPromptSegmenter(w)
        scanner = GenericLocator(w, refiner=SamRefiner(backend))
        planner = GenericLocator(w)
        sk = ClassicalSkills(arm, plan_locate=planner, scanner=scanner, label_log=SelfLabelLog(args.self_labels) if args.self_labels else None)
        if args.tilt is not None:
            sk.push_tilt_deg = args.tilt
        if args.push is not None:
            sk.push_distance = args.push
        for seed in range(args.first_seed, args.first_seed + args.layouts):
            th = build_pair(w, seed, rng)
            if th is None:
                print(f"seed {seed}: no free spot for a pair, skipped")
                continue
            sk.recover({})
            _f, cands = scanner.scan()
            truth = w.render_masks("overhead")
            pair = [c for c in cands if iou(c.mask, truth["blue_block"] | truth["green_block"]) > 0.6]
            flagged = len(pair) == 1 and pair[0].ambiguous and pair[0].parts is not None
            res = sk.singulate()
            sk.recover({})
            _f, cands2 = scanner.scan()
            truth2 = w.render_masks("overhead")
            sep = {}
            for n in ("blue_block", "green_block"):
                sc = [iou(c.mask, truth2[n]) for c in cands2]
                sep[n] = cands2[int(np.argmax(sc))] if sc and max(sc) > 0.5 else None
            two = all(sep.values()) and sep["blue_block"] is not sep["green_block"] and not any(c.ambiguous for c in cands2)
            dist = (float(np.linalg.norm(w.object_poses()["blue_block"].position[:2] - w.object_poses()["green_block"].position[:2]))
                    if two else float("nan"))
            held, why = {}, []
            for n in ("blue_block", "green_block"):
                r = sk.pick({"object": n}) if two else None
                held[n] = bool(r and r.succeeded)
                if r is not None and not r.succeeded:
                    why.append(f"{n[:4]}: {r.failure_code.value}")
                if held[n]:
                    sk.recover({})
                    w.put_object(n, 0.45, -0.25, None, 0.0)       # out of the way, so the second pick is not hindered
            rows.append(dict(seed=seed, flagged=flagged, singulate=res.succeeded, two=two, dist=dist, **{f"held_{k[:4]}": v for k, v in held.items()}))
            print(f"seed {seed} heading {math.degrees(th) % 360:5.0f}: flagged={flagged} singulate={'OK' if res.succeeded else res.failure_code.value}"
                  f" two candidates={two} centre distance {dist*1000:.0f} mm  picks blue={held['blue_block']} green={held['green_block']} {why} | {res.visual_diff}", flush=True)
    n = len(rows)
    def line(label, k):
        lo, hi = wilson(k, n)
        print(f"{label:46s} {k:3d}/{n} = {100*k/max(n,1):5.1f}%  [{lo:.0%}, {hi:.0%}]")
    print(f"\n{n} layouts, refine={args.refine}, {time.time()-t0:.0f} s")
    line("touching pair flagged ambiguous (with parts)", sum(r["flagged"] for r in rows))
    line("separated into two unflagged candidates", sum(r["two"] for r in rows))
    line("both blocks then picked", sum(r["held_blue"] and r["held_gree"] for r in rows))
    d = [r["dist"] for r in rows if r["two"]]
    if d:
        print(f"centre distance after the push: min {1000*min(d):.0f} mm, mean {1000*np.mean(d):.0f} mm")


if __name__ == "__main__":
    main()
