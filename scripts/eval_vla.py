"""Row 3.6 (first pass): closed-loop PICK evaluation of a fine-tuned SmolVLA checkpoint in the UR5e sim.

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw PYTHONPATH=. ~/lr_venv/bin/python scripts/eval_vla.py \
        --ckpt output/smolvla_pick_v1/runs/pick_v1/ckpt_final --first-seed 200 --episodes 46 --out results/vla_pick_v1/dev

Scenes, prompts, cameras and control timing follow scripts/record_skills.py (--arm ur5e --objects mixed --prompts step): the policy sees the
overhead and wrist images and the 7 joint values at 30 Hz and writes joint targets. It predicts a 50-step chunk and runs --replan of it.
Success (ground truth): the named object is more than 3 cm above where it started, within 5 cm of the gripper tip, with the jaws stopped on
it, for 10 frames in a row. Seeds: 0-499 dev, 1000+ final numbers, 2000-2799 are the training scenes (a "seen" reference).
Rows go to <out>/episodes.jsonl (resumable), videos to <out>/videos.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from smartarm.config import load_config, with_preset
from smartarm.hardware.sim_arm import SimArm
from smartarm.camera_crop import view
from smartarm.marking import PROMPT, mark_target
from smartarm.sim.shapes import ShapeTruth, objects_of, shape_config
from smartarm.skills import ClassicalSkills
from scripts.record_skills import OBJECTS, prompt_for, scene_for

FPS, SCALE = 30, 0.5          # as in the recorder


CROP = False                  # set by --crop: the overhead camera cropped to the work area, as recorded with record_skills --crop


def image(world, camera: str) -> np.ndarray:
    return view(world.render(camera, False).rgb, world.cfg["sim"]["cameras"][camera], SCALE, use_crop=CROP)


def write_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    import av
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.height, s.width = frames[0].shape[:2]
        s.pix_fmt = "yuv420p"
        for f in frames:
            c.mux(s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
        c.mux(s.encode())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--first-seed", type=int, default=200)
    ap.add_argument("--episodes", type=int, default=46)
    ap.add_argument("--max-steps", type=int, default=450, help="15 s; the median demo is 265 frames")
    ap.add_argument("--replan", type=int, default=50, help="steps of each 50-step chunk to run before looking again")
    ap.add_argument("--containers", default="default", choices=["default", "wide"])
    ap.add_argument("--threads", type=int, default=8, help="CPU threads: using all 16 on a hybrid-core laptop is about 20x slower")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--handoff", action="store_true", help="the scripted pick approaches to --handoff-height above the object first, then the policy takes over (scripts/vla_handoff.py)")
    ap.add_argument("--handoff-height", type=float, default=0.10, help="fingertip height above the grasp point at the hand-off, m (the scripted pick's own hover is 0.07)")
    ap.add_argument("--mark", action="store_true", help="for a model trained on a marked dataset: tinted target snapshot + 'pick up the marked object'")
    ap.add_argument("--crop", action="store_true", help="for a model trained on a cropped dataset (record_skills --crop): crop the overhead camera and the snapshot the same way")
    a = ap.parse_args()
    global CROP
    CROP = a.crop

    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(a.threads)
    policy = SmolVLAPolicy.from_pretrained(a.ckpt)
    policy.config.device = dev
    policy.to(dev).eval()
    # keep the saved mix of bf16 and float32: converting with policy.float() makes the predictions about 10x worse
    pre, post = make_pre_post_processors(policy.config, a.ckpt, preprocessor_overrides={"device_processor": {"device": dev}})

    out = Path(a.out)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    log = out / "episodes.jsonl"
    done = {json.loads(line)["seed"] for line in log.read_text().splitlines()} if log.exists() else set()

    cfg = shape_config(with_preset(load_config(arm="ur5e"), a.containers))
    objects = OBJECTS + [n for n in objects_of(cfg, split="train") if n not in OBJECTS]
    with SimArm(cfg=cfg) as arm:
        w = arm.world
        sk = ClassicalSkills(arm, locate=ShapeTruth(w))          # only for the home pose
        for seed in range(a.first_seed, a.first_seed + a.episodes):
            if seed in done:
                continue
            target, names = scene_for(seed, objects)
            try:
                w.reset(seed, names=names)
            except RuntimeError as err:
                print(f"seed {seed} {target}: skipped ({err})", flush=True)
                continue
            arm.stop()
            sk.recover({})
            task = prompt_for("pick", target, style="step")
            still = None
            if a.mark:           # one snapshot before the arm moves; the exact sim mask (no jitter) stands in for perception
                task = PROMPT
                snap = mark_target(w.render("overhead", False).rgb, w.render_masks("overhead")[target])
                still = view(snap, w.cfg["sim"]["cameras"]["overhead"], SCALE, use_crop=CROP)
            if a.handoff:
                from scripts.vla_handoff import go_to_hover
                if not go_to_hover(sk, arm, target, a.handoff_height):
                    print(f"seed {seed} {target}: skipped (the scripted pick has no hover plan here)", flush=True)
                    continue
            torch.manual_seed(seed)
            start = {n: w.object_poses()[n].position.copy() for n in names}
            queue, frames, held, step, t0 = [], [], 0, 0, time.time()
            max_lift, min_dist, wrong = 0.0, 9.0, set()
            while step < a.max_steps and held < 10:
                if not queue:
                    obs = {f"observation.images.{c}": torch.from_numpy(image(w, c).copy()).permute(2, 0, 1).float() / 255 for c in ("overhead", "wrist")}
                    if still is not None:
                        obs["observation.images.target"] = torch.from_numpy(still.copy()).permute(2, 0, 1).float() / 255
                    obs["observation.state"] = torch.from_numpy(arm.get_joint_state().position.astype(np.float32))
                    obs["task"] = task
                    with torch.inference_mode():
                        chunk = post(policy.predict_action_chunk(pre(obs)))[0].float().cpu().numpy()
                    queue = list(chunk[: a.replan, : len(arm.joint_names)])
                arm.set_joint_targets(queue.pop(0))
                arm.wait(1.0 / FPS)
                step += 1
                poses, tip = w.object_poses(), arm.get_ee_pose().position
                lift = float(poses[target].position[2] - start[target][2])
                dist = float(np.linalg.norm(poses[target].position - tip))
                max_lift, min_dist = max(max_lift, lift), min(min_dist, dist)
                wrong |= {n for n in names if n != target and poses[n].position[2] - start[n][2] > 0.03}
                held = held + 1 if lift > 0.03 and dist < 0.05 and sk._jaws_stopped() else 0
                if not a.no_video and step % 3 == 0:
                    frames.append(image(w, "overhead"))
            ok = held >= 10
            row = dict(seed=seed, target=target, task=task, objects=names, success=ok, steps=step, max_lift_m=round(max_lift, 3),
                       min_tip_dist_m=round(min_dist, 3), wrong_lifted=sorted(wrong), replan=a.replan, mark=a.mark, handoff=a.handoff and a.handoff_height, ckpt=a.ckpt, seconds=round(time.time() - t0, 1))
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            if frames:
                write_video(out / "videos" / f"{seed}_{target}_{'ok' if ok else 'fail'}.mp4", frames, FPS // 3)
            print(f"seed {seed} {target:13s} {'OK  ' if ok else 'FAIL'} steps {step:3d} lift {max_lift:.3f} closest {min_dist:.3f} wrong {sorted(wrong)} {row['seconds']:.0f}s", flush=True)

    rows = [json.loads(line) for line in log.read_text().splitlines()]
    from smartarm.stats import wilson
    k, n = sum(r["success"] for r in rows), len(rows)
    lo, hi = wilson(k, n)
    print(f"\npick success {k}/{n} = {100 * k / max(n, 1):.0f}% (95% interval {lo:.0%}-{hi:.0%})")


if __name__ == "__main__":
    main()
