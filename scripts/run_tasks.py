"""Row 2.2.2: run the S8 task suite (T1-T7, seeds 8000+, resumable).

    python -m scripts.run_tasks --out results/s8_gt                                    # ground truth
    python -m scripts.run_tasks --perception --namer oracle --out results/s8_cam_oracle  # camera only, simulator names
    python -m scripts.run_tasks --perception --namer siglip --device cuda --out results/s8_cam  # camera only, SigLIP names (Colab)
    python -m scripts.run_tasks --out results/s8_gt --report-only

Headless: xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python -m scripts.run_tasks ...
Camera runs and ground-truth runs need separate --out folders. T5 always names the card from the simulator in camera mode.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from smartarm.evaluation import append_row
from smartarm.tasks import ORDER, load_s8, run_task_episode, s8_markdown, summarize_s8, task_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(ORDER))
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--out", default="results/s8")
    ap.add_argument("--perception", action="store_true")
    ap.add_argument("--namer", choices=["siglip", "colour", "oracle"], default="siglip")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--budget", type=float, default=0, help="stop starting new episodes after this many seconds (0: no limit)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--redo", action="store_true", help="discard stored episodes of the chosen tasks first")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    tasks = a.tasks.split(",")
    if a.redo:
        keep = [r for r in load_s8(a.out) if r.get("task") not in tasks]
        Path(a.out).mkdir(parents=True, exist_ok=True)
        Path(a.out, "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep), encoding="utf-8")
    if not a.report_only:
        perception = {"namer": a.namer, "device": a.device} if a.perception else None
        done = {r["seed"] for r in load_s8(a.out)}
        jobs = [(t, i) for t in tasks for i in range(a.episodes) if task_seed(t, i) not in done]
        print(f"{len(jobs)} episodes to run ({len(done)} already done)", flush=True)
        t0 = time.time()
        for t, i in jobs:
            if a.budget and time.time() - t0 > a.budget:
                break
            row = run_task_episode(t, i, perception)
            append_row(a.out, row)
            ok = row["clean_no_skill"] if t in ("T6", "T7") else row["success"]
            print(f"{t} seed {row['seed']}: {'OK  ' if ok else 'FAIL'} {row['met']}/{row['relations']} relations, {row['sim_seconds']:.0f} sim s, "
                  f"codes {row['failure_codes'] or '-'}" + ("" if "agree" not in row else f", camera {'agrees' if row['agree'] else 'DISAGREES'}")
                  + (f"  ERROR {row['error']}" if "error" in row else ""), flush=True)
    summary = summarize_s8(load_s8(a.out))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    Path(a.out, "report.md").write_text(s8_markdown(summary, a.label), encoding="utf-8")
    for t, s in summary.items():
        print(f"{t}: {s['k']}/{s['n']} = {100 * s['rate']:.0f}%  95% CI [{100 * s['ci'][0]:.0f}%, {100 * s['ci'][1]:.0f}%]  ({s['metric']})")
    print(f"report: {a.out}/report.md")


if __name__ == "__main__":
    main()
