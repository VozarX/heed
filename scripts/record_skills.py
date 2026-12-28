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
from PIL import Image

from smartarm.config import load_config, with_preset
from smartarm.hardware.sim_arm import SimArm
from smartarm.camera_crop import view
from smartarm.marking import PLACE_PROMPT, PROMPT, mark_target
from smartarm.nudge import Nudger
from smartarm.recorder import DemoRecorder
from smartarm.skills import ClassicalSkills

SEED_RANGE = (2000, 2899)
OBJECTS = ["apple", "orange", "banana", "blue_block", "green_block", "purple_block"]


def prompt_for(skill: str, obj: str, container: str | None = None, style: str = "sentence") -> str:
    name = obj.replace("_", " ")
    if style == "step":                                   # what the Executive says to a skill (smartarm.recorder.step_text)
        return f"pick up the {name}" if skill == "pick" else f"put it in the {container}"
    return f"pick up the {name}" if skill == "pick" else f"put the {name} in the {container}"


def scene_for(seed: int, objects: list[str], target: str | None = None) -> tuple[str, list[str]]:
    """The target cycles over the objects (or is `target`, for top-up recordings); the table holds the target plus a random 1-5 others (2-6 in all). Deterministic per seed."""
    rng = np.random.default_rng(seed + 777)
    target = target or objects[(seed - SEED_RANGE[0]) % len(objects)]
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
    ap.add_argument("--targets", default="", help="top-up recording: comma list of target objects (cycled) instead of the natural cycle over all objects")
    ap.add_argument("--quota", type=int, default=0, help="stop after this many SAVED episodes in this run (0 = go through all --episodes seeds)")
    ap.add_argument("--avoid", nargs="*", default=[], help="dataset folders whose (seed, containers) pairs are skipped, so that a later merge finds no duplicate seeds")
    ap.add_argument("--mark", action="store_true", help="add the tinted snapshot as a third camera: pick = the target object ('pick up the marked object'), "
                    "place = the destination container ('put it in the marked container')")
    ap.add_argument("--crop", action="store_true", help="cameras with crop/crop_size in the config (the UR5e overhead) are cropped to the work area instead of scaled")
    ap.add_argument("--start-jitter", type=float, default=0.0, help="pick only: start each episode from home + a uniform offset of up to this many rad on the "
                    "first three joints (two thirds of it on the two wrist bends), so episodes do not all start from one pose (0 = off; v3 uses 0.15)")
    ap.add_argument("--nudge", type=float, default=0.0, help="recovery demos: std in rad of random nudges on the first three joints (0 = off; 0.12 picked 11/12 and drifts over 0.05 rad a quarter of the time)")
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
        rec = DemoRecorder(a.out, arm, fps=a.fps, cameras=tuple(a.cameras.split(",")) + (("target",) if a.mark else ()), image_scale=a.scale,
                           robot_type=f"{a.arm or 'so101'}_sim", use_crop=a.crop)
        cam_cfg = w.cfg["sim"]["cameras"]["overhead"]
        done = {(e.get("seed"), e.get("containers")) for e in rec.episodes}
        for root in a.avoid:                                        # seeds already in another dataset (read only)
            f = Path(root) / "meta" / "episodes.jsonl"
            done |= {(e.get("seed"), e.get("containers")) for e in map(json.loads, f.read_text().splitlines()) if e.get("seed") is not None} if f.exists() else set()
        wanted = [t for t in a.targets.split(",") if t]
        have = sum(1 for e in rec.episodes if e.get("target") in wanted and e.get("containers") == a.containers) if wanted else 0   # so that a re-run resumes the quota
        missing = [t for t in wanted if t not in objects]
        if missing:
            raise SystemExit(f"unknown target objects {missing}; available: {objects}")
        sk = ClassicalSkills(arm, locate=ShapeTruth(w), depth_pick=False) if a.objects == "mixed" else ClassicalSkills(arm, depth_pick=False)      # demos keep the box script until we decide otherwise
        skills = rec.wrap_skills(sk.as_dict())
        for i in range(a.episodes):
            seed = a.first_seed + i * a.stride
            if (seed, a.containers) in done:
                continue
            if a.quota and have + kept >= a.quota:
                break
            target, names = scene_for(seed, objects, wanted[i % len(wanted)] if wanted else None)
            try:
                w.reset(seed, names=names)
            except RuntimeError as err:                             # the wide containers leave no room for some 6-object layouts
                print(f"seed {seed} {target:13s} {len(names)} obj: skipped ({err})", flush=True)
                continue
            arm.stop()                                              # forget the last episode's targets: the first move would swing through the table
            sk.recover({}); sk._miss.clear()                        # home pose, gripper open: where every episode starts
            start_offset = None
            if a.skill == "pick" and a.start_jitter > 0:                # a different start pose per episode, fixed by the seed; snapshot and first frame are taken there
                rng = np.random.default_rng([seed, 4711])
                start_offset = rng.uniform(-1, 1, 5) * a.start_jitter * np.array([1, 1, 1, 2 / 3, 2 / 3])
                q = np.array([*sk.home[:sk.n_ik + 1], arm.gripper_open])
                q[:5] += start_offset
                arm.move_to_joints(q)
            if a.skill == "pick":
                task = prompt_for("pick", target, style=a.prompts)
                if a.mark:                                          # one snapshot, arm at home; a slightly imperfect mask, as perception would give
                    task = PROMPT
                    snap = mark_target(w.render("overhead", False).rgb, w.render_masks("overhead")[target], seed)
                    rec.stills["target"] = view(snap, cam_cfg, a.scale, use_crop=a.crop)
                nudger = Nudger(arm, a.nudge, seed) if a.nudge > 0 else None
                floor = float(w.object_poses()[target].position[2])
                rec.start_episode(task, seed=seed, skill="pick", target=target, objects=names, containers=a.containers, nudge=a.nudge,
                                  step=prompt_for("pick", target, style="step"),
                                  start_offset=None if start_offset is None else [round(float(x), 4) for x in start_offset])
                if nudger:
                    nudger.start(floor)
                res = skills["pick"]({"object": target})
                if nudger:
                    nudger.stop()
                ok = bool(res.succeeded) and bool((sk.last_verdict or {}).get("truth"))
            else:
                # a place episode starts where a pick ends: the object held about 7 cm up. The set-up pick is not recorded (no episode open).
                goal = w.object_cfg[target]["goal"]
                pk = sk.pick({"object": target})
                if not (pk.succeeded and (sk.last_verdict or {}).get("truth")):
                    print(f"seed {seed} {target:13s} {len(names)} obj: skipped (the set-up pick failed)", flush=True)
                    continue
                task = prompt_for("place", target, goal, style=a.prompts)
                if a.mark:                                          # the destination container tinted, in a snapshot taken now (object held, arm above the table)
                    task = PLACE_PROMPT
                    snap = mark_target(w.render("overhead", False).rgb, w.render_container_masks("overhead")[goal], seed)
                    rec.stills["target"] = view(snap, cam_cfg, a.scale, use_crop=a.crop)
                rec.start_episode(task, seed=seed, skill="place", target=target, container=goal, objects=names, containers=a.containers, nudge=a.nudge,
                                  step=prompt_for("place", target, goal, style="step"))
                nudger = Nudger(arm, a.nudge, seed, require_open=False) if a.nudge > 0 else None
                if nudger:
                    nudger.start(0.0)
                res = skills["place"]({"container": goal})
                if nudger:
                    nudger.stop()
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
