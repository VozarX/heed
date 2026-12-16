"""Phase 1.2: does the scripted pick actually hold things? Seeded trials over all objects.

    python scripts/grasp_trials.py                 # 54 picks (6 objects x 9 layouts)
    python scripts/grasp_trials.py --layouts 3     # quick check
    python scripts/grasp_trials.py --place         # also place each held object into its goal container

Prints one line per trial and a per-object table. Uses ground-truth object poses (perception comes later), so
this measures the physics and the grasp planner, not the cameras. Run headless with:
    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python scripts/grasp_trials.py
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict

from smartarm.hardware.sim_arm import SimArm
from smartarm.skills import ClassicalSkills


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", type=int, default=9, help="seeds per object")
    ap.add_argument("--first-seed", type=int, default=100, help="seeds 0-99 are for development; trials start at 100")
    ap.add_argument("--place", action="store_true", help="after a successful pick, place into the goal container")
    ap.add_argument("--json", default="", help="write per-trial results to this file")
    args = ap.parse_args()

    rows, t0 = [], time.time()
    with SimArm() as arm:
        sk = ClassicalSkills(arm)
        for seed in range(args.first_seed, args.first_seed + args.layouts):
            for name in list(arm.world.reset(seed)):
                arm.world.reset(seed)
                sk.recover({})
                r = sk.pick({"object": name})
                row = {"seed": seed, "object": name, "pick": r.succeeded, "code": r.failure_code.value if r.failure_code else None,
                       "tilt_deg": round(sk.last_tilt, 1)}
                if args.place and r.succeeded:
                    goal = arm.world.object_cfg[name]["goal"]
                    p = sk.place({"container": goal})
                    row.update(place=p.succeeded, place_code=p.failure_code.value if p.failure_code else None)
                rows.append(row)
                print(f"seed {seed:3d} {name:11s} pick={'OK ' if row['pick'] else row['code']}"
                      + (f" place={'OK' if row.get('place') else row.get('place_code')}" if 'place' in row else ""), flush=True)

    by_obj = defaultdict(list)
    for r in rows:
        by_obj[r["object"]].append(r)
    print("\nobject       picks held        95% CI")
    for name, rs in by_obj.items():
        k = sum(r["pick"] for r in rs); lo, hi = wilson(k, len(rs))
        print(f"{name:11s}  {k:3d}/{len(rs):<3d} {k/len(rs):6.1%}    [{lo:.0%}, {hi:.0%}]")
    k = sum(r["pick"] for r in rows); lo, hi = wilson(k, len(rows))
    print(f"{'ALL':11s}  {k:3d}/{len(rows):<3d} {k/len(rows):6.1%}    [{lo:.0%}, {hi:.0%}]   ({time.time()-t0:.0f} s)")
    if args.place:
        n = sum(r["pick"] for r in rows); kp = sum(bool(r.get("place")) for r in rows); lo, hi = wilson(kp, n)
        print(f"place given a held object: {kp}/{n} {kp/max(n,1):.1%}  [{lo:.0%}, {hi:.0%}]")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
