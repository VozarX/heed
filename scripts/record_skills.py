"""3.2 stage 1: record one-skill episodes (one sentence per episode) for SmolVLA fine-tuning.

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python -m scripts.record_skills \
        --skill pick --episodes 30 --first-seed 2000 --containers default --out datasets/pick_pilot_a

A place episode starts with the object already held (an unrecorded set-up pick), prompt "put the <object> in the <bowl|bin>", and is saved only if the object ends inside
its container. A pick episode starts at the home pose with the gripper open, the prompt is "pick up the <object>", and it ends once the object is held
about 7 cm up (the skill's last frame). The scripted pick runs on ground-truth poses; an episode is saved only if the ground-truth check says
the object was lifted and held (a failed pick is never saved, and is not retried: the next seed starts a new episode).

UR5e (row 3.2b): add `--arm ur5e --objects mixed --prompts step`. `mixed` = the six hero objects plus the shape suite's TRAIN split (17 objects; its held-out split is
never recorded, so the suite's held-out numbers stay valid for a VLA trained on this set; purple_block is a hero object, so it IS in the demos although the suite lists it
as held: leave it out of any held-out claim). `step` = the Executive's step wording as the task string ("pick up the pencil", "put it in the bin"), one episode per skill call.
Every episode and skill segment also carries outcome, duration, step, verdict, takeover and tier fields (smartarm/recorder.py).

Seeds: train 2000-2799, validation 2800-2899 (anything else is refused: 0-499 dev/tuning, 1000+ evaluation). The target object
cycles over the six objects so every object gets about the same number of episodes; the other objects on the table are a random subset
(2-6 objects in all). One process = one --out folder (merge afterwards), resumable: rerunning skips seeds already recorded.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from smartarm.config import load_config, with_preset
from smartarm.hardware.sim_arm import SimArm
from smartarm.recorder import DemoRecorder
from smartarm.skills import ClassicalSkills

SEED_RANGE = (2000, 2899)
OBJECTS = ["apple", "orange", "banana", "blue_block", "green_block", "purple_block"]


def prompt_for(skill: str, obj: str, container: str | None = None, style: str = "sentence") -> str:
    name = obj.replace("_", " ")
    if style == "step":                                   # what the Executive says to a skill (smartarm.recorder.step_text)
        return f"pick up the {name}" if skill == "pick" else f"put it in the {container}"
    return f"pick up the {name}" if skill == "pick" else f"put the {name} in the {container}"


def scene_for(seed: int, objects: list[str]) -> tuple[str, list[str]]:
    """The target cycles over the objects; the table holds the target plus a random 1-5 others (2-6 in all). Deterministic per seed."""
    rng = np.random.default_rng(seed + 777)
    target = objects[(seed - SEED_RANGE[0]) % len(objects)]
    others = [o for o in objects if o != target]
    k = int(rng.integers(1, min(len(others), 5) + 1))
    chosen = [others[i] for i in rng.permutation(len(others))[:k]]
    return target, [target, *chosen]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", default="pick", choices=["pick", "place"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--first-seed", type=int, default=2000)
    ap.add_argument("--stride", type=int, default=1, help="use every Nth seed (parallel runs: --first-seed 2000/2001/.. --stride 4)")
    ap.add_argument("--containers", default="default", choices=["default", "wide"])
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--cameras", default="overhead,wrist")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--arm", default=None, help="arm profile, e.g. ur5e (default: the SO-101)")
    ap.add_argument("--objects", default="hero", choices=["hero", "mixed"], help="hero: the six tidy-table objects; mixed: those plus the shape suite's train split")
    ap.add_argument("--prompts", default="sentence", choices=["sentence", "step"])
    a = ap.parse_args()
    last = a.first_seed + (a.episodes - 1) * a.stride
    if a.first_seed < SEED_RANGE[0] or last > SEED_RANGE[1]:
        raise SystemExit(f"seeds {a.first_seed}..{last} are outside the demo range {SEED_RANGE[0]}..{SEED_RANGE[1]} "
                         "(train 2000-2799, validation 2800-2899; dev/tuning/evaluation seeds are never used for demos)")
    t0, kept, tried = time.time(), 0, 0
    cfg = with_preset(load_config(arm=a.arm) if a.arm else load_config(), a.containers)
    objects = OBJECTS
    if a.objects == "mixed":
        from smartarm.sim.shapes import ShapeTruth, objects_of, shape_config
        cfg = shape_config(cfg)
        objects = OBJECTS + [n for n in objects_of(cfg, split="train") if n not in OBJECTS]
    with SimArm(cfg=cfg) as arm:
        w = arm.world
        rec = DemoRecorder(a.out, arm, fps=a.fps, cameras=tuple(a.cameras.split(",")), image_scale=a.scale,
                           robot_type=f"{a.arm or 'so101'}_sim")
        done = {(e.get("seed"), e.get("containers")) for e in rec.episodes}
        sk = ClassicalSkills(arm, locate=ShapeTruth(w)) if a.objects == "mixed" else ClassicalSkills(arm)
        skills = rec.wrap_skills(sk.as_dict())
        for i in range(a.episodes):
            seed = a.first_seed + i * a.stride
            if (seed, a.containers) in done:
                continue
            target, names = scene_for(seed, objects)
            try:
                w.reset(seed, names=names)
            except RuntimeError as err:                             # the wide containers leave no room for some 6-object layouts
                print(f"seed {seed} {target:13s} {len(names)} obj: skipped ({err})", flush=True)
                continue
            sk.recover({}); sk._miss.clear()                        # home pose, gripper open: where every episode starts
            if a.skill == "pick":
                rec.start_episode(prompt_for("pick", target, style=a.prompts), seed=seed, skill="pick", target=target, objects=names, containers=a.containers)
                res = skills["pick"]({"object": target})
                ok = bool(res.succeeded) and bool((sk.last_verdict or {}).get("truth"))
            else:
                # a place episode starts where a pick ends: the object held about 7 cm up. The set-up pick is not recorded (no episode open).
                goal = w.object_cfg[target]["goal"]
                pk = sk.pick({"object": target})
                if not (pk.succeeded and (sk.last_verdict or {}).get("truth")):
                    print(f"seed {seed} {target:13s} {len(names)} obj: skipped (the set-up pick failed)", flush=True)
                    continue
                rec.start_episode(prompt_for("place", target, goal, style=a.prompts), seed=seed, skill="place", target=target, container=goal, objects=names, containers=a.containers)
                res = skills["place"]({"container": goal})
                ok = bool(res.succeeded) and bool(w.is_in_container(target, goal))
            r = rec.end_episode(ok, discard=not ok)
            tried += 1
            kept += r is not None
            print(f"seed {seed} {target:13s} {len(names)} obj: {'saved ' + str(r['length']) + ' frames' if r else 'dropped (' + str(res.failure_code.value if res.failure_code else 'not held') + ')'}", flush=True)
    meta = dict(arm=a.arm, objects=a.objects, prompts=a.prompts, skill=a.skill, tried=tried, kept=kept, seconds=round(time.time() - t0), fps=a.fps, containers=a.containers, out=a.out)
    print(f"\n{kept}/{tried} {a.skill} episodes saved to {a.out} ({meta['seconds']} s, {meta['seconds'] / max(tried, 1):.0f} s per episode)")
    Path(a.out, "meta", f"run_{a.first_seed}_{a.stride}.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
