"""3.2: merge several v2.1 recorder folders (one per recording process) into one, sorted by seed, with train/validation split by seed.

    python -m scripts.merge_datasets --out datasets/pick_v1 datasets/pick_p0 datasets/pick_p1 datasets/pick_p2 datasets/pick_p3
    python -m scripts.to_lerobot_v3 --src datasets/pick_v1 --out datasets/pick_v1_v3      # then the LeRobot v3.0 copy

Episodes are renumbered 0..N-1 in seed order, so train (seeds < 2800) come first and validation (2800+) last; the parquet files get the new
episode_index / global index / task_index, the videos are copied under the new names, meta/episodes.jsonl keeps every field (seed, target, objects, containers, skill segments).
Inputs are only read. Merging refuses mixed frame rates or camera sets, and duplicate seeds within the same container preset.
"""
import argparse
import json
import math
import shutil
from pathlib import Path

VAL_FROM_SEED = 2800


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(a.out)
    if (out / "meta" / "info.json").exists():
        raise SystemExit(f"{out} already holds a dataset: merge into a new folder")
    infos, eps = [], []
    for r in map(Path, a.roots):
        info = json.loads((r / "meta" / "info.json").read_text())
        infos.append(info)
        tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in (r / "meta" / "tasks.jsonl").read_text().splitlines() if l.strip()}
        for l in (r / "meta" / "episodes.jsonl").read_text().splitlines():
            if l.strip():
                e = json.loads(l)
                eps.append((r, e, tasks[0] if len(e["tasks"]) == 0 else e["tasks"][0]))
    if len({i["fps"] for i in infos}) != 1 or len({tuple(sorted(k for k in i["features"] if k.startswith("observation.images"))) for i in infos}) != 1:
        raise SystemExit("inputs differ in fps or camera set")
    seen = set()
    for r, e, _ in eps:
        key = (e.get("seed"), e.get("containers"))
        if key in seen:
            raise SystemExit(f"duplicate episode for seed/containers {key}")
        seen.add(key)
    eps.sort(key=lambda t: (t[1].get("seed", 0), t[1].get("containers", "")))
    task_ids: dict[str, int] = {}
    cams = [k for k in infos[0]["features"] if k.startswith("observation.images")]
    new_eps, total = [], 0
    for new_idx, (r, e, task) in enumerate(eps):
        task_ids.setdefault(task, len(task_ids))
        old = e["episode_index"]
        src = r / "data" / f"chunk-{old // 1000:03d}" / f"episode_{old:06d}.parquet"
        t = pq.read_table(src)
        n = t.num_rows
        cols = {name: t[name] for name in t.column_names}
        cols["episode_index"] = pa.array([new_idx] * n, pa.int64())
        cols["index"] = pa.array(range(total, total + n), pa.int64())
        cols["task_index"] = pa.array([task_ids[task]] * n, pa.int64())
        dst = out / "data" / f"chunk-{new_idx // 1000:03d}" / f"episode_{new_idx:06d}.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols), dst)
        for c in cams:
            s = r / "videos" / f"chunk-{old // 1000:03d}" / c / f"episode_{old:06d}.mp4"
            d = out / "videos" / f"chunk-{new_idx // 1000:03d}" / c / f"episode_{new_idx:06d}.mp4"
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(s, d)
        new_eps.append({**e, "episode_index": new_idx, "source": str(r.name), "split": "val" if e.get("seed", 0) >= VAL_FROM_SEED else "train"})
        total += n
    meta = out / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in new_eps))
    (meta / "tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n" for t, i in task_ids.items()))
    ntrain = sum(e["split"] == "train" for e in new_eps)
    info = dict(infos[0], total_episodes=len(new_eps), total_frames=total, total_tasks=len(task_ids), total_videos=len(new_eps) * len(cams),
                total_chunks=math.ceil(len(new_eps) / 1000), splits={"train": f"0:{ntrain}", "val": f"{ntrain}:{len(new_eps)}"})
    (meta / "info.json").write_text(json.dumps(info, indent=2))
    by = {}
    for e in new_eps:
        by[e.get("target")] = by.get(e.get("target"), 0) + 1
    print(f"merged {len(new_eps)} episodes ({ntrain} train, {len(new_eps) - ntrain} val), {total} frames -> {out}")
    print("per target:", by)
    print("per containers:", {c: sum(e.get('containers') == c for e in new_eps) for c in {e.get('containers') for e in new_eps}})


if __name__ == "__main__":
    main()
