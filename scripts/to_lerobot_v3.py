"""Row 3.2: our recorder writes the LeRobot v2.1 layout; lerobot 0.4.x only reads v3.0. This makes a v3.0 copy.

    . ~/lr_venv/bin/activate
    python3 scripts/to_lerobot_v3.py --src datasets/hero_gt --out datasets/hero_gt_v3
    python3 scripts/lerobot_check.py --root datasets/hero_gt_v3 [--smolvla]

Why not call the official converter directly: it needs `meta/episodes_stats.jsonl` (per-episode min/max/mean/std/count of every feature), which the
recorder does not write. This script computes them (numbers from the parquet, images from up to 20 evenly spaced decoded video frames, scaled to 0-1,
shape (3,1,1) as lerobot expects), writes them into a COPY of the dataset, then runs lerobot's own v2.1 -> v3.0 converter on the copy (no hub, in place).
The source folder is never touched. `--stats-only` stops after writing the stats (works without lerobot, for tests).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np


def _stat(arr: np.ndarray, axes) -> dict:
    return {"min": np.min(arr, axis=axes), "max": np.max(arr, axis=axes), "mean": np.mean(arr, axis=axes), "std": np.std(arr, axis=axes)}


def _listify(d: dict, count: int) -> dict:
    out = {k: np.asarray(v, dtype=np.float64).tolist() for k, v in d.items()}
    out["count"] = [int(count)]
    return out


def video_frames(path: Path, length: int, n: int = 20) -> np.ndarray:
    """About n evenly spaced frames of a video of `length` frames, decoded one at a time (a whole episode does not fit in memory)."""
    want = set(np.linspace(0, length - 1, min(n, length)).astype(int).tolist())
    out = []
    try:
        import av
        with av.open(str(path)) as c:
            for i, f in enumerate(c.decode(video=0)):
                if i in want:
                    out.append(f.to_ndarray(format="rgb24"))
    except ImportError:
        import imageio
        for i, f in enumerate(imageio.get_reader(str(path), "ffmpeg")):
            if i in want:
                out.append(np.asarray(f))
    return np.stack(out)


def episode_stats(root: Path, info: dict, ep: int) -> dict:
    import pyarrow.parquet as pq
    chunk = ep // info["chunks_size"]
    df = pq.read_table(root / info["data_path"].format(episode_chunk=chunk, episode_index=ep)).to_pandas() if False else pq.read_table(root / info["data_path"].format(episode_chunk=chunk, episode_index=ep)).to_pydict()
    out = {}
    for key, feat in info["features"].items():
        if feat["dtype"] == "video":
            vp = root / info["video_path"].format(episode_chunk=chunk, video_key=key, episode_index=ep)
            fr = video_frames(vp, len(df["index"])).astype(np.float64) / 255.0                       # (n, h, w, 3)
            s = _stat(fr, (0, 1, 2))
            out[key] = _listify({k: np.asarray(v).reshape(3, 1, 1) for k, v in s.items()}, len(fr))
        else:
            col = np.asarray(df[key], dtype=np.float64)
            if col.ndim == 1:
                col = col[:, None]
            out[key] = _listify(_stat(col, 0), len(col))
    return out


def write_stats(root: Path) -> int:
    info = json.loads((root / "meta" / "info.json").read_text())
    n = info["total_episodes"]
    with (root / "meta" / "episodes_stats.jsonl").open("w") as f:
        for ep in range(n):
            f.write(json.dumps({"episode_index": ep, "stats": episode_stats(root, info, ep)}) + "\n")
            print(f"stats for episode {ep}/{n}", flush=True)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="datasets/hero_gt")
    ap.add_argument("--out", default="datasets/hero_gt_v3")
    ap.add_argument("--stats-only", action="store_true")
    a = ap.parse_args()
    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    if out.exists():
        sys.exit(f"{out} exists: remove it or pick another --out")
    if a.stats_only:
        shutil.copytree(src, out)
        write_stats(out)
        print("stats written (no conversion)")
        return
    # lerobot's converter looks for the dataset at <root>/<repo_id> (and goes to the hub if it is not there), so stage the copy there
    stage = out.parent / (out.name + "_stage")
    if stage.exists():
        sys.exit(f"{stage} exists: remove it first")
    staged = stage / "local" / "heed"
    shutil.copytree(src, staged)
    write_stats(staged)
    from lerobot.datasets.v30.convert_dataset_v21_to_v30 import convert_dataset
    convert_dataset(repo_id="local/heed", root=stage, push_to_hub=False, force_conversion=True)
    shutil.move(str(staged), str(out))                       # the converted dataset (the v2.1 copy is kept as local/heed_old in the stage folder)
    shutil.rmtree(stage, ignore_errors=True)
    print("converted to v3.0 in", out)
    print("next: python3 scripts/lerobot_check.py --root", out)


if __name__ == "__main__":
    main()
