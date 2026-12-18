"""Type a sentence, watch the arm do it (simulation): planner -> goal graph -> Executive -> skills, with replanning when a step fails.

    python3 -m scripts.ask "tidy the table"
    python3 -m scripts.ask "put the banana in the bowl" --put banana=0.52,0.0       # too far for the arm: the model must replan
    python3 -m scripts.ask "stack the blocks, blue at the bottom" --objects blue_block,green_block,purple_block
    python3 -m scripts.ask "tidy the table" --perception --namer siglip             # camera only (needs the SigLIP weights)
    python3 -m scripts.ask "tidy the table" --stub tidy                             # no network: a scripted model answers

Layout seeds default to 9500+ (never used for tuning). Prints what the model said, the goal, every skill result in order, and the verdict of the
simulator (not of the robot). The whole conversation with the model is saved to results/ask_last.json.
Run it headless the same way as the task suite: xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.ask ...
"""
from __future__ import annotations

import argparse
import json

from smartarm.core import Executive, check_truth
from smartarm.llm import LLMClient, StubClient
from smartarm.llm.planner import Planner
from smartarm.llm.replanner import LLMReplanner
from smartarm.llm.scene import SceneDescription
from smartarm.tasks import TASKS


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sentence")
    ap.add_argument("--seed", type=int, default=9500)
    ap.add_argument("--objects", help="comma-separated names on the table (default: all six)")
    ap.add_argument("--put", action="append", default=[], help="NAME=x,y puts an object there after the layout (e.g. out of reach)")
    ap.add_argument("--perception", action="store_true", help="the skills and the scene description use the camera only")
    ap.add_argument("--namer", default="oracle", help="oracle (simulator names) or siglip")
    ap.add_argument("--provider")
    ap.add_argument("--stub", choices=["tidy"], help="a scripted model instead of the network")
    ap.add_argument("--replans", type=int, default=2)
    a = ap.parse_args(argv)

    from smartarm.hardware.sim_arm import SimArm
    from smartarm.skills import ClassicalSkills, GroundTruthState

    arm = SimArm()
    world = arm.world
    names = a.objects.split(",") if a.objects else None
    world.reset(a.seed, names)
    for p in a.put:
        n, xy = p.split("=")
        x, y = (float(v) for v in xy.split(","))
        world.put_object(n, x, y)
    world.step(0.5)

    if a.perception:
        from smartarm.evaluation import _camera_stack
        sk, model, ex = _camera_stack(arm, world, {"namer": a.namer})
        scene_fn = lambda: SceneDescription.from_perception(model, fixtures=())
    else:
        sk = ClassicalSkills(arm)
        ex = Executive(sk.as_dict(), GroundTruthState(world))
        scene_fn = lambda: SceneDescription.from_truth(world, names=names)
    ex.max_replans = a.replans

    if a.stub:
        tidy = {"version": 2, "goal": [{"rel": "inside", "obj": o, "to": c} for o, c in
                                       (("apple", "bowl"), ("orange", "bowl"), ("banana", "bowl"), ("blue_block", "bin"), ("green_block", "bin"), ("purple_block", "bin"))
                                       if names is None or o in names]}
        client = StubClient(json.dumps({"say": "Tidying the table.", **tidy}))
    else:
        client = LLMClient.from_config(name=a.provider)
    planner = Planner(client)
    scene = scene_fn()
    print("Scene the model sees:\n" + scene.text() + "\n")
    plan = planner.plan(a.sentence, scene)
    print(f"Model: {plan.say!r} ({plan.attempts} attempt(s), {plan.prompt_tokens + plan.completion_tokens} tokens)")
    if plan.goal is None:
        print("No goal." + (f" Problems: {plan.problems}" if plan.problems else ""))
        return 0
    print("Goal:", json.dumps(plan.goal.to_dict()))
    rp = LLMReplanner(planner, a.sentence, scene_fn)
    ex.replanner = rp
    sk.recover({})
    t0 = world.data.time
    rep = ex.run(plan.goal)
    print("\nSteps:")
    for r in rep.results:
        print("  " + r.to_text())
    for s in rp.said:
        print(f"Model (after a failure): {s!r}")
    truths = [(r.key(), bool(check_truth(r, world)[0])) for r in rep.goal.relations]
    print(f"\nRobot says: {rep.summary()}; {world.data.time - t0:.0f} s of simulated time, {rp.calls} replan call(s)")
    print("Simulator says: " + ", ".join(f"{k}={'yes' if ok else 'NO'}" for k, ok in truths))
    cost = plan.cost_usd + rp.cost_usd
    print(f"About ${cost:.4f} for this command.")
    json.dump({"sentence": a.sentence, "plan_raw": plan.raw, "goal": rep.goal.to_dict(), "said": [plan.say] + rp.said,
               "steps": [r.to_dict() for r in rep.results], "truth": dict(truths)}, open("results/ask_last.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
