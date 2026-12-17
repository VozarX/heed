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
from smartarm.perception import GenericLocator, PerceptionLocator, SelfLabelLog
from smartarm.skills import ClassicalSkills
from smartarm.stats import wilson


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", type=int, default=9, help="layouts (seeds); each gives one pick per object")
    ap.add_argument("--first-seed", type=int, default=100, help="seeds 0-99 are for development; trials start at 100")
    ap.add_argument("--place", action="store_true", help="after a successful pick, place into the goal container")
    ap.add_argument("--perception", action="store_true", help="plan from the overhead RGB-D camera (perfect masks) instead of ground truth")
    ap.add_argument("--locator", choices=["truth", "kind", "generic"], default=None,
                    help="where the plan's target comes from: truth (ground truth), kind (depth + shape named by the config), "
                         "generic (depth only, no kind or size; 1.7.3). --perception means --locator kind")
    ap.add_argument("--verify", choices=["truth", "scan"], default="truth",
                    help="how a lift is judged: truth (ground-truth pose) or scan (carry it to the home pose and look again; 1.7.5)")
    ap.add_argument("--self-labels", default="", help="directory for the self-labelled mask + RGB-D crops of every verified lift")
    ap.add_argument("--depth-noise-mm", type=float, default=0.0)
    ap.add_argument("--json", default="", help="write per-trial results to this file")
    args = ap.parse_args()

    rows, t0 = [], time.time()
    with SimArm() as arm:
        mode = args.locator or ("kind" if args.perception else "truth")
        noise = args.depth_noise_mm / 1000
        plan = {"truth": None, "kind": PerceptionLocator(arm.world, depth_noise=noise) if mode == "kind" else None,
                "generic": GenericLocator(arm.world, depth_noise=noise) if mode == "generic" else None}[mode]
        scanner = (plan if isinstance(plan, GenericLocator) else GenericLocator(arm.world, depth_noise=noise)) if args.verify == "scan" else None
        log = SelfLabelLog(args.self_labels) if args.self_labels else None
        sk = ClassicalSkills(arm, plan_locate=plan, scanner=scanner, label_log=log)
        for seed in range(args.first_seed, args.first_seed + args.layouts):
            for name in list(arm.world.reset(seed)):
                arm.world.reset(seed)
                sk.recover({})
                sk.last_verdict = {}
                r = sk.pick({"object": name})
                row = {"seed": seed, "object": name, "pick": r.succeeded, "code": r.failure_code.value if r.failure_code else None,
                       "tilt_deg": round(sk.last_tilt, 1), **{f"verdict_{k}": v for k, v in sk.last_verdict.items()}}
                if args.place and r.succeeded:
                    goal = arm.world.object_cfg[name]["goal"]
                    p = sk.place({"container": goal})
                    row.update(place=p.succeeded, place_code=p.failure_code.value if p.failure_code else None)
                rows.append(row)
                print(f"seed {seed:3d} {name:11s} pick={'OK ' if row['pick'] else row['code']}"
                      + (f" place={'OK' if row.get('place') else row.get('place_code')}" if 'place' in row else ""), flush=True)

    # 1.2 is about physics, so the headline is holds among grasps actually attempted; planner refusals
    # (reach, something in the way) are counted separately and belong to the reach/clutter work
    def attempted(r):
        return r["pick"] or r["code"] == "GRASP_MISSED"

    by_obj = defaultdict(list)
    for r in rows:
        by_obj[r["object"]].append(r)
    print("\nobject       attempted  held   held/attempted   95% CI      refused: reach  blocked")
    for name, rs in list(by_obj.items()) + [("ALL", rows)]:
        att = [r for r in rs if attempted(r)]
        k = sum(r["pick"] for r in att)
        lo, hi = wilson(k, len(att))
        reach = sum(r["code"] == "IK_UNREACHABLE" for r in rs)
        blocked = sum(r["code"] == "COLLISION" for r in rs)
        print(f"{name:11s}  {len(att):6d}   {k:5d}   {k/max(len(att),1):10.1%}      [{lo:.0%}, {hi:.0%}]"
              f"     {reach:10d}  {blocked:7d}")
    k = sum(r["pick"] for r in rows)
    lo, hi = wilson(k, len(rows))
    print(f"all picks (refusals count as failures): {k}/{len(rows)} = {k/len(rows):.1%}  [{lo:.0%}, {hi:.0%}]"
          f"   ({time.time()-t0:.0f} s)")
    if args.place:
        n = sum(r["pick"] for r in rows); kp = sum(bool(r.get("place")) for r in rows); lo, hi = wilson(kp, n)
        print(f"place given a held object: {kp}/{n} {kp/max(n,1):.1%}  [{lo:.0%}, {hi:.0%}]")
    if args.verify == "scan":
        v = [r for r in rows if "verdict_held" in r]
        both, fa, fr = (sum(r["verdict_held"] and r["verdict_truth"] for r in v), sum(r["verdict_held"] and not r["verdict_truth"] for r in v),
                        sum((not r["verdict_held"]) and r["verdict_truth"] for r in v))
        print(f"re-scan verdict vs ground truth over {len(v)} attempted grasps: agree held {both}, agree not held {len(v)-both-fa-fr}, "
              f"false accept (scan says held, truth says not) {fa}, false reject {fr}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
