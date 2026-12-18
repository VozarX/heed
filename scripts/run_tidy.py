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
    ap.add_argument("--free-spot-release", action="store_true", help="release over the emptiest spot of the bin once its centre is taken (off by default)")
    ap.add_argument("--perception", action="store_true", help="1.8: no ground truth: discovery + namer find the objects, the camera judges the goal")
    ap.add_argument("--namer", choices=["oracle", "colour", "owl", "siglip"], default="oracle", help="with --perception: who names the candidates")
    ap.add_argument("--refine", choices=["none", "sam"], default="none")
    ap.add_argument("--device", default="cpu", help="with --namer owl / --refine sam: cpu, cuda or mps")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    out, t0 = [], time.time()
    with SimArm() as arm:
        world = arm.world
        if args.perception:
            from smartarm.perception import CandidateNamer, ColourBackend, GenericLocator, LabelSet, SamRefiner, tidy_goal
            from smartarm.perception.worldmodel import PerceptionState, SimOracleNamer, WorldModel
            labels = LabelSet.from_config(world.cfg)
            hf = None
            if args.namer == "owl" or args.refine == "sam":
                from smartarm.perception.openvocab import HFBackend
                hf = HFBackend(owl="google/owlv2-base-patch16-ensemble" if args.namer == "owl" else None,
                               sam="facebook/sam2.1-hiera-tiny" if args.refine == "sam" else None, device=args.device)
            refiner = SamRefiner(hf) if args.refine == "sam" else None
            if args.namer == "siglip":
                from smartarm.perception.backends import make_siglip_backend, siglip_labels
                labels = siglip_labels(world.cfg)
                sbackend = make_siglip_backend(world.cfg, labels, device=args.device)
            namer = (SimOracleNamer(world, labels) if args.namer == "oracle" else
                     CandidateNamer(labels, sbackend if args.namer == "siglip" else hf if args.namer == "owl" else ColourBackend.from_config(world.cfg, labels)))
            by_label = lambda: GenericLocator(world, namer=namer, refiner=refiner, by_label=True, use_reference=False)
            sk = ClassicalSkills(arm, plan_locate=by_label(), scanner=GenericLocator(world, refiner=refiner, use_reference=False),
                                 perception_only=True)
            model = WorldModel(world, by_label(), look=lambda: sk.recover({}))
            sk.world_model = model
            ex = Executive(sk.as_dict(), PerceptionState(model))
            if args.namer == "siglip":
                from smartarm.perception.backends import enroll, enroll_names
                def prepare(seed):
                    world.reset(seed)
                    sk.recover({})
                    return list(world.object_cfg)
                enroll(sbackend, world, prepare, GenericLocator(world, refiner=refiner, use_reference=False), enroll_names(world.cfg),
                       k=int(world.cfg["naming"]["siglip"].get("shots", 1)))
        else:
            sk = ClassicalSkills(arm)
            ex = Executive(sk.as_dict(), GroundTruthState(world))
        sk.free_spot_release = args.free_spot_release
        for seed in range(args.first_seed, args.first_seed + args.episodes):
            world.reset(seed)
            sk.recover({})
            sk._miss.clear()                                   # nothing carries over between episodes
            if args.perception:
                model.placed.clear(); model.area.clear(); model._snap = None
                targets = model.locator.locate_all()
                goal = tidy_goal(targets, set(world.containers))
                if args.namer != "oracle" or True:
                    print(f"   seen: {sorted(t.id for t in targets)}", flush=True)
            else:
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
            if args.perception:
                row["truth_success"] = bool(all(tidy.values()))
                row["agree"] = row["truth_success"] == rep.success
                row["not_tidy"] = [n for n, v in tidy.items() if not v]
                if not row["agree"]:
                    print(f"      DISAGREE: perception {rep.success}, truth not tidy: {row['not_tidy']}", flush=True)
                    _f, tb, ct = model.snapshot()
                    print("      camera: table", [(c.label, [round(v, 3) for v in c.centroid[:2]]) for c in tb],
                          "contents", {k: [(c.label, int(c.mask.sum())) for c in v] for k, v in ct.items()},
                          "placed", {k: v[0] for k, v in model.placed.items()}, "areas", {k: int(v) for k, v in model.area.items()}, "floor_px", model.floor_px, flush=True)
                    print("      truth:", {n: [round(float(v), 3) for v in p.position] for n, p in world.object_poses().items() if n in row["not_tidy"]}, flush=True)
                row["truth_reads"] = sk.truth_reads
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
    if args.perception:
        t = sum(r["truth_success"] for r in out)
        print(f"ground truth says tidy: {t}/{len(out)}; perception agrees with it on {sum(r['agree'] for r in out)}/{len(out)} episodes; "
              f"ground-truth reads by skills: {sum(r['truth_reads'] for r in out)}")
    used = [r for r in out if r["nudges"]]
    print(f"episodes that needed a nudge: {len(used)}, of which fully tidied: {sum(r['success'] for r in used)}; "
          f"nudges {sum(r['nudges_ok'] for r in out)}/{sum(r['nudges'] for r in out)} succeeded")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
