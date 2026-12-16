"""Phase 1.5: tidy the table end to end with the scripted skills, over seeded episodes.

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python scripts/run_tidy.py --episodes 20

The goal graph is the hero task (apple, orange, banana -> bowl; blocks -> bin), written by hand here; later it
comes from the LLM planner. Ground-truth poses stand in for perception. Reports full success per episode
(all six objects where they belong) and the Executive's step counts.
"""
from __future__ import annotations

import argparse
import json
import time

from smartarm.core import Executive, GoalGraph
from smartarm.hardware.sim_arm import SimArm
from smartarm.skills import ClassicalSkills, GroundTruthState
from scripts.grasp_trials import wilson  # noqa: E402  (same Wilson interval as the grasp trials)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=200, help="seeds 0-99 are development, 100-199 grasp trials")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    out, t0 = [], time.time()
    with SimArm() as arm:
        world = arm.world
        sk = ClassicalSkills(arm)
        ex = Executive(sk.as_dict(), GroundTruthState(world))
        for seed in range(args.first_seed, args.first_seed + args.episodes):
            world.reset(seed)
            sk.recover({})
            goal = GoalGraph.from_dict(
                {"goal": [{"rel": "inside", "obj": n, "to": o["goal"]} for n, o in world.object_cfg.items()]},
                objects=set(world.object_cfg), containers=set(world.containers),
            )
            rep = ex.run(goal)
            tidy = world.tidy_state()
            row = {"seed": seed, "success": rep.success, "placed": sum(tidy.values()), "steps": len(rep.results),
                   "failed_steps": len(rep.failures()), "replans": rep.replans, "unmet": [r.key() for r in rep.unmet],
                   "sim_seconds": round(world.data.time, 1),
                   "nudges": sum(r.skill == "nudge" for r in rep.results),
                   "nudges_ok": sum(r.skill == "nudge" and r.succeeded for r in rep.results)}
            row["failures"] = [f.to_text() for f in rep.failures()]
            out.append(row)
            print(f"seed {seed}: {'OK ' if rep.success else 'FAIL'} {row['placed']}/6 placed, {row['steps']} steps, "
                  f"{row['failed_steps']} failed, {row['nudges_ok']}/{row['nudges']} nudges ok, {rep.summary()}", flush=True)
            for f in row["failures"]:
                print("     ", f)

    k = sum(r["success"] for r in out)
    lo, hi = wilson(k, len(out))
    print(f"\nfull tidy: {k}/{len(out)} = {k/len(out):.0%}  95% CI [{lo:.0%}, {hi:.0%}]   "
          f"mean objects placed {sum(r['placed'] for r in out)/len(out):.1f}/6   ({time.time()-t0:.0f} s wall)")
    used = [r for r in out if r["nudges"]]
    print(f"episodes that needed a nudge: {len(used)}, of which fully tidied: {sum(r['success'] for r in used)}; "
          f"nudges {sum(r['nudges_ok'] for r in out)}/{sum(r['nudges'] for r in out)} succeeded")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
