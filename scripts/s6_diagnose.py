"""Row 2.10, stage 0: why does picking an object out of a container fail? One row per object that must come out.

    python -m scripts.s6_diagnose --seeds 200-219 --containers default --out results/s6_diag/default.jsonl
    python -m scripts.s6_diagnose --seeds 200-219 --containers roomy   --out results/s6_diag/roomy.jsonl
    python -m scripts.s6_diagnose --report results/s6_diag/default.jsonl results/s6_diag/roomy.jsonl

For each seed the S6 start state is built (three objects in the right container, one or two in the wrong one, as in evaluation.prepare_resume). Each object in the
WRONG container is then picked on a fresh copy of that start state (so the picks do not disturb each other). Recorded: container, where the object lies (centre /
wall / touching a neighbour), what the pad check said, and whether the pick lifted it. Development seeds only: 6000-6019 stay for the final S6 report.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def seed_list(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def position_class(world, name: str, container: str) -> dict:
    """Where an object lies inside its container: gap to the wall (m), distance to the nearest neighbour inside (m), and a class."""
    c = world.containers[container]
    poses = world.object_poses()
    p = poses[name].position[:2]
    d = p - c["center"]
    if c["shape"] == "circle":
        wall_gap = c["floor_radius"] - float(np.linalg.norm(d))
    else:
        wall_gap = float(min(c["inner_half"][0] - abs(d[0]), c["inner_half"][1] - abs(d[1])))
    half = world.object_cfg[name]["_extent"]
    near = [float(np.linalg.norm(poses[o].position[:2] - p)) - half - world.object_cfg[o]["_extent"]
            for o in poses if o != name and world.is_in_container(o, container)]
    gap = min(near) if near else None
    cls = "touching" if gap is not None and gap < 0.008 else "wall" if wall_gap - half < 0.012 else "centre"
    return {"wall_gap_mm": round(1000 * wall_gap, 1), "neighbour_gap_mm": None if gap is None else round(1000 * gap, 1), "pos_class": cls, "n_inside": len(near) + 1}


def blocked_by(text: str) -> str:
    """Wall, rim, neighbour or floor, from the planner's own message ('blocked by bowl_wall_3, apple_geom')."""
    t = text or ""
    if "blocked by" not in t:
        return ""
    names = t.split("blocked by", 1)[1]
    kinds = set()
    for n in (x.strip() for x in names.split(",")):
        kinds.add("wall" if ("wall" in n) else "floor" if "floor" in n else "other_object")
    return "+".join(sorted(kinds))


def run(args) -> int:
    from smartarm.config import load_config, with_preset
    from smartarm.evaluation import prepare_resume
    from smartarm.hardware.sim_arm import SimArm
    from smartarm.skills import ClassicalSkills

    cfg = with_preset(load_config(), args.containers)
    arm = SimArm(cfg=cfg)
    sk = ClassicalSkills(arm)
    sk.wall_aware = bool(args.wall_aware)
    w = arm.world
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["seed"], r["object"]))
    n = 0
    for seed in seed_list(args.seeds):
        w.reset(seed)
        w.step(0.3)
        sk.recover({})
        info = prepare_resume(w, np.random.default_rng(seed))
        wrong = info["start_wrong_container"]
        for name in wrong:
            if (seed, name) in done:
                continue
            w.reset(seed)
            w.step(0.3)
            sk.recover({})
            prepare_resume(w, np.random.default_rng(seed))        # same start state again
            cont = next(c for c in w.containers if w.is_in_container(name, c))
            row = {"seed": seed, "object": name, "container": cont, "kind": w.object_cfg[name]["kind"], "containers_preset": args.containers, "wall_aware": bool(args.wall_aware),
                   **position_class(w, name, cont)}
            r = sk.pick({"object": name})
            row.update(success=r.status.value == "success", failure=r.failure_code.value if r.failure_code else "", blocked=blocked_by(r.visual_diff),
                       detail=r.visual_diff[:160])
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            n += 1
            print(f"seed {seed} {name:12s} in {cont:4s} {row['pos_class']:8s} n={row['n_inside']} -> {'OK ' if row['success'] else 'FAIL'} {row['failure']} {row['blocked']}", flush=True)
            sk.recover({})
    print(f"{n} picks written to {out}")
    return 0


def report(paths) -> int:
    for p in paths:
        rows = [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
        if not rows:
            continue
        print(f"\n== {p}: {len(rows)} objects that must come out of a container ({rows[0]['containers_preset']} containers)")
        print(f"{'container':10s}{'class':10s}{'n':>4s}{'lifted':>8s}   failures")
        groups = defaultdict(list)
        for r in rows:
            groups[(r["container"], r["pos_class"])].append(r)
            groups[(r["container"], "ALL")].append(r)
        groups[("both", "ALL")] = rows
        for (c, k), rs in sorted(groups.items()):
            ok = sum(r["success"] for r in rs)
            fails = Counter(f"{r['failure']}:{r['blocked']}" if r["blocked"] else r["failure"] for r in rs if not r["success"])
            print(f"{c:10s}{k:10s}{len(rs):4d}{ok:5d}/{len(rs):<3d} {dict(fails)}")
        crowd = [r for r in rows if r["n_inside"] >= 3]
        alone = [r for r in rows if r["n_inside"] <= 1]
        print(f"crowded (3+ inside): {sum(r['success'] for r in crowd)}/{len(crowd)}   alone: {sum(r['success'] for r in alone)}/{len(alone)}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="200-219", help="development seeds only (6000-6019 stay for the final S6 report)")
    ap.add_argument("--containers", default="default", choices=["default", "roomy", "wide", "wide_flat", "wide_straight"])
    ap.add_argument("--out", default="results/s6_diag/default.jsonl")
    ap.add_argument("--wall-aware", type=int, default=1, help="1: inside a container also try jaw directions every 15 degrees (skill default); 0: the old candidates only")
    ap.add_argument("--report", nargs="*", help="print the tables from these files and stop")
    a = ap.parse_args(argv)
    if a.report is not None:
        return report(a.report)
    if any(s >= 1000 for s in seed_list(a.seeds)):
        sys.exit("refusing to diagnose on evaluation seeds (1000+): use development seeds such as 200-219")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
