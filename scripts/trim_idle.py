"""Row 3.3: cut the pauses out of a recorded (v2.1) dataset, so that the policy does not learn to stand still.

    ~/lr_venv/bin/python scripts/trim_idle.py --src datasets/ur5e_pick_v3 --out datasets/ur5e_pick_v3_trim

A frame is "still" when the 7 joint values AND the 7 action values are within --tol of where they were when the arm last moved (compared with
that frame, not with the previous one, so a slow creeping move is not mistaken for standing still). Each pause is cut to its first --keep frames.
A closing or opening gripper is movement, so it stays. The same frames are removed from the parquet and from every video. The source is not
touched. Frame numbers, timestamps, episode lengths and the skill segments' start/end are renumbered. Then convert with to_lerobot_v3.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def keep_mask(state: np.ndarray, action: np.ndarray, tol: float = 2e-3, keep: int = 3) -> np.ndarray:
    out = np.ones(len(state), bool)
    anchor, still = 0, 0
    for i in range(1, len(state)):
        if max(np.abs(state[i] - state[anchor]).max(), np.abs(action[i] - action[anchor]).max()) < tol:
            still += 1
            out[i] = still <= keep
        else:
            anchor, still = i, 0
    return out


def trim_video(src: Path, dst: Path, mask: np.ndarray, fps: int) -> None:
    import imageio
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    reader = imageio.get_reader(str(src), "ffmpeg")
    with imageio.get_writer(str(dst), fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=2,
                            ffmpeg_params=["-crf", "18", "-threads", "1"]) as wr:      # the recorder's settings
        for frame in reader:
            if n < len(mask) and mask[n]:
                wr.append_data(frame)
            n += 1
    reader.close()
    if n != len(mask):
        raise RuntimeError(f"{src}: {n} video frames for {len(mask)} rows")


def trim_episode(job) -> tuple[int, int, list[int]]:
    src, out, info, ep, tol, keep = job
    import pyarrow as pa
    import pyarrow.parquet as pq
    chunk = ep // info["chunks_size"]
    rel = info["data_path"].format(episode_chunk=chunk, episode_index=ep)
    table = pq.read_table(src / rel)
    mask = keep_mask(np.array(table["observation.state"].to_pylist()), np.array(table["action"].to_pylist()), tol, keep)
    for key, feat in info["features"].items():
        if feat["dtype"] == "video":
            vp = info["video_path"].format(episode_chunk=chunk, video_key=key, episode_index=ep)
            trim_video(src / vp, out / vp, mask, info["fps"])
    kept = table.take(pa.array(np.flatnonzero(mask)))
    n = kept.num_rows
    for name, values in (("frame_index", np.arange(n)), ("timestamp", np.arange(n) / info["fps"])):
        i = kept.schema.get_field_index(name)
        kept = kept.set_column(i, kept.schema.field(i), pa.array(values, type=kept.schema.field(i).type))
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(kept, out / rel)
    return ep, len(mask), [int(v) for v in np.cumsum(mask)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=2e-3, help="rad")
    ap.add_argument("--keep", type=int, default=3, help="frames of each pause to keep (30 = 1 s)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists: remove it or pick another --out")
    info = json.loads((src / "meta" / "info.json").read_text())
    eps = [json.loads(line) for line in (src / "meta" / "episodes.jsonl").read_text().splitlines()]

    import pyarrow as pa
    import pyarrow.parquet as pq
    kept_upto, before = {}, 0
    jobs = [(src, out, info, e["episode_index"], a.tol, a.keep) for e in eps]
    with ProcessPoolExecutor(a.workers) as pool:
        for done, (ep, length, cum) in enumerate(pool.map(trim_episode, jobs), 1):
            kept_upto[ep], before = cum, before + length
            if done % 50 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} episodes", flush=True)

    total = 0                                   # the global frame index runs over all episodes in order
    for e in eps:
        ep = e["episode_index"]
        rel = info["data_path"].format(episode_chunk=ep // info["chunks_size"], episode_index=ep)
        table = pq.read_table(out / rel)
        i = table.schema.get_field_index("index")
        table = table.set_column(i, table.schema.field(i), pa.array(np.arange(total, total + table.num_rows), type=table.schema.field(i).type))
        pq.write_table(table, out / rel)
        cum = kept_upto[ep]
        e["length"], e["duration_s"] = table.num_rows, round(table.num_rows / info["fps"], 3)
        for s in e.get("skills", []):           # old frame number -> number of the last kept frame at or before it
            for k in ("start", "end"):
                if k in s:
                    s[k] = max(0, cum[min(s[k], len(cum) - 1)] - 1)
            if "start" in s and "end" in s:
                s["duration_s"] = round((s["end"] - s["start"] + 1) / info["fps"], 3)
        total += table.num_rows
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "meta" / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    shutil.copy(src / "meta" / "tasks.jsonl", out / "meta" / "tasks.jsonl")
    info["total_frames"] = total
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    print(f"frames {before} -> {total} ({100 * (before - total) / before:.1f}% cut), written to {out}")


if __name__ == "__main__":
    main()
