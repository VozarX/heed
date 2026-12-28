"""Shape-diversity suite (row 2.12 / A1): does the pick-and-place work for the SHAPE, not just for the six hero objects?

    HEED_ARM=ur5e xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python -m scripts.shape_suite --trials 56 --split train --mode truth
    ... --mode generic                      # positions and sizes from the overhead camera's geometry-first discovery (no names, no sizes known)

Each trial is one seed: a target plus two distractors from other classes (smartarm/sim/shapes.py); the arm picks the target and puts it in its goal
container. Per shape class: found, picked, placed, with Wilson 95% intervals. Targets cycle through the split's objects class by class.
Seeds: tuning 200-499 with --split train; held-out objects and held-out seeds (10000+) only for the final numbers (never tune on them: the script says so).
Rows are appended to --json (one list), the table to --md.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import numpy as np

from smartarm.config import load_config
from smartarm.hardware.sim_arm import SimArm
from smartarm.perception import GenericLocator
from smartarm.sim.shapes import CLASSES, PerturbedTruth, ShapeTruth, goal_of, objects_of, shape_config, shape_layout
from smartarm.skills import ClassicalSkills
from smartarm.stats import wilson


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def frac(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / max(n, 1):.0f}% ({lo:.0%}-{hi:.0%})"


def run(args) -> list[dict]:
    cfg = shape_config(load_config(arm=args.arm))
    if args.look:
        cfg["arm"]["grasp"]["wrist_look"] = {"enabled": True}
    if args.script:
        cfg["arm"]["grasp"]["depth_pick"] = False
    if args.no_pinch:
        cfg["arm"]["grasp"]["table_pinch"] = False
    pert = None
    rows = []
    with SimArm(cfg=cfg) as arm:
        w = arm.world
        if args.mode == "generic":
            scan = GenericLocator(w)
            sk = ClassicalSkills(arm, plan_locate=GenericLocator(w), scanner=GenericLocator(w))
        else:
            pert = PerturbedTruth(w, args.perturb_cm, args.perturb_deg) if args.perturb_cm > 0 else None
            sk = ClassicalSkills(arm, locate=ShapeTruth(w), plan_locate=pert)
        cls = {o["name"]: o["shape_class"] for o in cfg["sim"]["objects"] if o.get("shape_class")}
        for seed in range(args.first_seed, args.first_seed + args.trials):
            for attempt in range(10):
                target, names = shape_layout(cfg, seed, args.split, attempt=attempt)
                try:
                    w.reset(seed, names)
                    break
                except RuntimeError:           # this draw does not fit on the table: next draw of distractors
                    continue
            else:
                print(f"seed {seed}: no layout fits", flush=True)
                continue
            if pert is not None:
                pert.reseed(seed)
            arm.stop()                      # reset leaves the old joint targets: the first move would swing through the table
            sk.recover({})
            goal = goal_of(cfg, target)
            start = w.object_poses()[target].position.copy()
            row = dict(seed=seed, target=target, shape_class=cls[target], split=args.split, goal=goal, names=names, found=True, picked=False, placed=False)
            if args.mode == "generic":
                targets = scan.locate_all()
                cands = [t.candidate for t in targets]
                truth = w.render_masks("overhead")[target]
                best, bi = None, 0.0
                for i, c in enumerate(cands):
                    v = iou(c.mask, truth)
                    if v > bi:
                        best, bi = i, v
                row["found"] = bool(best is not None and bi > 0.3 and np.linalg.norm(cands[best].centroid[:2] - start[:2]) < 0.03)
                row["iou"] = round(bi, 3)
                sk.recover({})
            if row["found"]:
                r = sk.pick({"object": target})
                row.update(picked=bool(r.succeeded), pick_code=r.failure_code.value if r.failure_code else None, pick_note=(r.visual_diff or "")[:90], look=getattr(sk, "last_look", ""))
                if r.succeeded:
                    p = sk.place({"container": goal})
                    row.update(placed=bool(p.succeeded and w.is_in_container(target, goal)), place_code=p.failure_code.value if p.failure_code else None)
            rows.append(row)
            mark = "P" if row["placed"] else ("p" if row["picked"] else ("-" if row["found"] else "x"))
            print(f"seed {seed}: {row['shape_class']:12s} {target:10s} {mark}  {row.get('pick_code') or ''} {row.get('place_code') or ''} {row.get('look') or ''}", flush=True)
    return rows


def report(rows: list[dict], args, secs: float) -> str:
    out = [f"Shape suite, arm {args.arm}, mode {args.mode}, split {args.split}, seeds {args.first_seed}-{args.first_seed + args.trials - 1}, {len(rows)} trials, {secs:.0f} s", "",
           "| Class | n | found | picked | placed in goal |", "|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in rows:
        by[r["shape_class"]].append(r)
    for c in CLASSES:
        rs = by.get(c, [])
        if rs:
            out.append(f"| {c} | {len(rs)} | {frac(sum(r['found'] for r in rs), len(rs))} | {frac(sum(r['picked'] for r in rs), len(rs))} | {frac(sum(r['placed'] for r in rs), len(rs))} |")
    out.append(f"| **all** | {len(rows)} | {frac(sum(r['found'] for r in rows), len(rows))} | {frac(sum(r['picked'] for r in rows), len(rows))} | {frac(sum(r['placed'] for r in rows), len(rows))} |")
    out += ["", "| Object | class | n | picked | placed | failure codes |", "|---|---|---|---|---|---|"]
    per = defaultdict(list)
    for r in rows:
        per[r["target"]].append(r)
    for n, rs in sorted(per.items(), key=lambda kv: (CLASSES.index(kv[1][0]["shape_class"]), kv[0])):
        codes = defaultdict(int)
        for r in rs:
            for k in ("pick_code", "place_code"):
                if r.get(k):
                    codes[r[k]] += 1
            if not r["found"]:
                codes["NOT_FOUND"] += 1
        out.append(f"| {n} | {rs[0]['shape_class']} | {len(rs)} | {sum(r['picked'] for r in rs)} | {sum(r['placed'] for r in rs)} | {dict(codes) or ''} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="ur5e")
    ap.add_argument("--split", choices=["train", "held"], default="train", help="which objects are the targets (held: final numbers only)")
    ap.add_argument("--mode", choices=["truth", "generic"], default="truth")
    ap.add_argument("--trials", type=int, default=56, help="one trial per seed; targets cycle through the split's objects")
    ap.add_argument("--first-seed", type=int, default=200)
    ap.add_argument("--perturb-cm", type=float, default=0.0, help="truth mode: move the planning estimate by up to this many cm (overhead-camera error)")
    ap.add_argument("--perturb-deg", type=float, default=25.0, help="... and turn its heading by up to this many degrees")
    ap.add_argument("--no-pinch", action="store_true", help="switch the low pinch for thin objects off (the A2 'before')")
    ap.add_argument("--script", action="store_true", help="the box script alone, without the depth grasp finder")
    ap.add_argument("--look", action="store_true", help="wrist-camera look at hover (A3)")
    ap.add_argument("--json", default="")
    ap.add_argument("--md", default="")
    args = ap.parse_args()
    if args.first_seed >= 1000 or args.split == "held":
        print("NOTE: held-out objects or seeds >= 1000: these are the final numbers. Do not change a rule or threshold after looking at them.")
    t0 = time.time()
    rows = run(args)
    if args.json:
        try:
            old = json.load(open(args.json))
        except FileNotFoundError:
            old = []
        json.dump(old + [dict(r, arm=args.arm, mode=args.mode) for r in rows], open(args.json, "w"), indent=1)
    text = report(rows, args, time.time() - t0)
    print("\n" + text)
    if args.md:
        open(args.md, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
