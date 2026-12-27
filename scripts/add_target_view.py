"""Add the tinted target snapshot to pick episodes that are already recorded, by rebuilding each scene from its seed. No re-recording.

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.add_target_view --src datasets/ur5e_pick_v1 --out datasets/ur5e_pick_v1_mark
    # then, in lr_venv:  python -m scripts.to_lerobot_v3 --src datasets/ur5e_pick_v1_mark --out datasets/ur5e_pick_v1_mark_v3

Writes a COPY of a v2.1 recorder folder with a third camera `observation.images.target` (one picture repeated) and the task string
"pick up the marked object". The source is only read. The target in each rebuilt scene is compared with the episode's first overhead frame. Some old
recordings began with an object disturbed (the arm swung from the previous episode's targets): with --parts (the per-process folders that were merged)
those targets are reproduced; an episode whose target still does not match is left out. Kept episodes are renumbered.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy import ndimage

from smartarm.config import load_config, with_preset
from smartarm.hardware.sim_arm import SimArm
from smartarm.marking import PROMPT, mark_target
from smartarm.sim.shapes import ShapeTruth, shape_config
from smartarm.skills import ClassicalSkills

KEY = "observation.images.target"
MATCH = 20.0           # mean pixel difference around the target (video compression alone gives up to about 16 on tiny objects)


def resize(img: np.ndarray, scale: float) -> np.ndarray:
    from PIL import Image
    h, w = img.shape[:2]
    return np.ascontiguousarray(np.asarray(Image.fromarray(img).resize((int(w * scale) // 2 * 2, int(h * scale) // 2 * 2))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="ur5e")
    ap.add_argument("--scale", type=float, default=0.5, help="as used when recording")
    ap.add_argument("--parts", nargs="*", default=[], help="the recorder folders --src was merged from, e.g. datasets/ur5e_pick_p?")
    ap.add_argument("--wrist", action="store_true", help="also re-render the wrist video with the camera as it is mounted now, by replaying the saved actions")
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th episode starting at k, to run in parallel (merge with scripts.merge_datasets)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N episodes (a test)")
    a = ap.parse_args()
    import imageio
    import pyarrow as pa
    import pyarrow.parquet as pq

    src, out = Path(a.src), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: remove it or pick another --out")
    info = json.loads((src / "meta" / "info.json").read_text())
    eps = [json.loads(line) for line in (src / "meta" / "episodes.jsonl").read_text().splitlines() if line.strip()]
    if a.limit:
        eps = eps[: a.limit]
    if any(e.get("skills") and e["skills"][0].get("name", "pick") != "pick" for e in eps) or any(t.startswith("put ") for e in eps for t in e["tasks"]):
        raise SystemExit("pick episodes only")

    previous = {}                  # (seed, containers) -> last arm targets of the episode recorded just before it
    for part in map(Path, a.parts):
        rows = [json.loads(line) for line in (part / "meta" / "episodes.jsonl").read_text().splitlines() if line.strip()]
        for before, after in zip(rows, rows[1:]):
            i = before["episode_index"]
            t = pq.read_table(part / f"data/chunk-{i // 1000:03d}/episode_{i:06d}.parquet")
            previous[(after["seed"], after["containers"])] = np.array(t["action"][-1].as_py(), float)

    k, of = (int(v) for v in a.shard.split("/"))
    eps = eps[k::of]

    arms: dict[str, SimArm] = {}
    worst, shape, kept, frames = 0.0, None, [], 0
    for n, e in enumerate(eps):
        preset = e["containers"]
        if preset not in arms:
            arms[preset] = SimArm(cfg=shape_config(with_preset(load_config(arm=a.arm), preset)))
        arm = arms[preset]
        w = arm.world
        idx, chunk = e["episode_index"], f"chunk-{e['episode_index'] // info['chunks_size']:03d}"
        video = f"videos/{chunk}/{{}}/episode_{idx:06d}.mp4"
        first = imageio.get_reader(str(src / video.format("observation.images.overhead")), "ffmpeg").get_data(0).astype(float)

        def rebuild(stale):
            w.reset(e["seed"], names=e["objects"])
            if stale is None:
                arm.stop()
            else:
                arm._targets = stale.copy()
            ClassicalSkills(arm, locate=ShapeTruth(w)).recover({})
            rgb, mask = w.render("overhead", False).rgb, w.render_masks("overhead")[e["target"]]
            near = ndimage.binary_dilation(resize(mask.astype(np.uint8) * 255, a.scale) > 60, iterations=2)
            diff = np.abs(resize(rgb, a.scale) - first).mean(axis=2)
            return rgb, mask, float(diff[near].mean()) if near.any() else 255.0

        rgb, mask, diff = rebuild(None)
        stale = previous.get((e["seed"], preset))
        if diff > MATCH and stale is not None:
            rgb, mask, diff = rebuild(stale)
        if diff > MATCH:
            print(f"left out: episode {idx}, seed {e['seed']}, {e['target']} (target differs by {diff:.0f})", flush=True)
            continue
        worst = max(worst, diff)
        new = len(kept)
        new_chunk = f"chunk-{new // info['chunks_size']:03d}"
        new_video = f"videos/{new_chunk}/{{}}/episode_{new:06d}.mp4"
        still = resize(mark_target(rgb, mask, e["seed"]), a.scale)
        wrist = []
        if a.wrist:          # the world is still as rebuilt: replay the actions, one 30 Hz frame each, as the recorder sampled them
            t = pq.read_table(src / f"data/{chunk}/episode_{idx:06d}.parquet")
            actions, states = (np.array(t[c].to_pylist(), float) for c in ("action", "observation.state"))
            z = w.object_poses()[e["target"]].position[2]
            off = 0.0
            for q, s in zip(actions, states):
                off = max(off, float(np.abs(arm.get_joint_state().position - s)[:-1].max()))
                wrist.append(resize(w.render("wrist", False).rgb, a.scale))
                arm.set_joint_targets(q)
                arm.wait(1.0 / info["fps"])
            pos = w.object_poses()[e["target"]].position
            lift, near = pos[2] - z, np.linalg.norm(pos - arm.get_ee_pose().position)
            if off > 0.05 or lift < 0.03 or near > 0.06:
                print(f"left out: episode {idx}, seed {e['seed']}, {e['target']} (replay: joints off by {off:.2f} rad, lift {lift:.3f} m, {near:.3f} m from the tip)", flush=True)
                continue
        shape = still.shape

        for key in [k for k in info["features"] if k.startswith("observation.images") and not (a.wrist and k.endswith(".wrist"))]:
            dst = out / new_video.format(key)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / video.format(key), dst)
        if a.wrist:
            dst = out / new_video.format("observation.images.wrist")
            dst.parent.mkdir(parents=True, exist_ok=True)
            with imageio.get_writer(dst, fps=info["fps"], codec="libx264", pixelformat="yuv420p", macro_block_size=2, ffmpeg_params=["-crf", "18"]) as wr:
                for f in wrist:
                    wr.append_data(f)
        dst = out / new_video.format(KEY)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(dst, fps=info["fps"], codec="libx264", pixelformat="yuv420p", macro_block_size=2, ffmpeg_params=["-crf", "18"]) as wr:
            for _ in range(e["length"]):
                wr.append_data(still)
        t = pq.read_table(src / f"data/{chunk}/episode_{idx:06d}.parquet")
        for col, values in (("task_index", [0] * t.num_rows), ("episode_index", [new] * t.num_rows), ("index", range(frames, frames + t.num_rows))):
            t = t.set_column(t.column_names.index(col), col, pa.array(values, pa.int64()))
        (out / "data" / new_chunk).mkdir(parents=True, exist_ok=True)
        pq.write_table(t, out / f"data/{new_chunk}/episode_{new:06d}.parquet")
        frames += t.num_rows
        kept.append(dict(e, episode_index=new, tasks=[PROMPT]))
        if n % 50 == 0:
            print(f"{n + 1}/{len(eps)}", flush=True)
    for arm in arms.values():
        arm.close()

    meta = out / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in kept))
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": PROMPT}) + "\n")
    like = info["features"]["observation.images.overhead"]
    info["features"][KEY] = dict(like, shape=list(shape))
    ncam = sum(k.startswith("observation.images") for k in info["features"])
    ntrain = sum(e.get("split") != "val" for e in kept)
    info.update(total_episodes=len(kept), total_frames=frames, total_tasks=1, total_videos=len(kept) * ncam,
                splits={"train": f"0:{ntrain}", "val": f"{ntrain}:{len(kept)}"} if ntrain < len(kept) else {"train": f"0:{len(kept)}"})
    (meta / "info.json").write_text(json.dumps(info, indent=2))
    print(f"wrote {len(kept)} of {len(eps)} episodes with {KEY} to {out}; largest target difference {worst:.1f} of 255")


if __name__ == "__main__":
    main()
