"""Phase 1.6: one command runs N seeded episodes per test split and writes success with 95% CIs.

    python -m scripts.evaluate --splits S0,S1,S2,S6 --episodes 20 --out results/phase1
    python -m scripts.evaluate --out results/phase1 --report-only

Every finished episode is appended to <out>/episodes.jsonl, so a run can be stopped and resumed (finished
episodes are skipped); --budget stops cleanly after that many seconds. --workers runs episodes in parallel
processes. Outputs: episodes.jsonl (one line per episode), summary.json, report.md.
Headless: xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python -m scripts.evaluate ...
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from smartarm.evaluation import SEED_BASE, append_row, load_rows, run_episode, write_report


def _job(job):
    return run_episode(*job)




def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="S0,S1,S2,S6")
    ap.add_argument("--episodes", type=int, default=20, help="episodes per split (seeds start at 1000/2000/3000/6000)")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--budget", type=float, default=0, help="stop starting new episodes after this many seconds (0: no limit)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--redo", action="store_true", help="discard stored episodes of the chosen splits first (after a code change)")
    ap.add_argument("--label", default="")
    ap.add_argument("--perception", action="store_true", help="1.12: camera only (discovery + namer + camera goal check); `success` is still the simulator's verdict")
    ap.add_argument("--namer", choices=["siglip", "colour", "oracle"], default="siglip", help="with --perception")
    ap.add_argument("--device", default="cpu", help="with --perception --namer siglip: cpu or cuda")
    args = ap.parse_args()

    if args.redo:
        keep = [r for r in load_rows(args.out) if r["split"] not in args.splits.split(",")]
        Path(args.out, "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep), encoding="utf-8")
    if not args.report_only:
        perception = {"namer": args.namer, "device": args.device} if args.perception else None
        done = {(r["split"], r["seed"]) for r in load_rows(args.out)}
        jobs = [(sp, SEED_BASE[sp] + i, None, perception) for i in range(args.episodes) for sp in args.splits.split(",")
                if (sp, SEED_BASE[sp] + i) not in done]
        print(f"{len(jobs)} episodes to run ({len(done)} already done)", flush=True)
        t0 = time.time()

        def out_of_time() -> bool:
            return bool(args.budget) and time.time() - t0 > args.budget

        def record(row):
            append_row(args.out, row)
            tag = "OK  " if row["success"] else "FAIL"
            print(f"{row['split']} seed {row['seed']}: {tag} {row['placed']}/6 placed, {row['sim_seconds']:.0f} sim s, "
                  f"codes {row['failure_codes'] or '-'}" + ("" if "agree" not in row else f", camera {'agrees' if row['agree'] else 'DISAGREES'}") + (f"  ERROR {row['error']}" if "error" in row else ""), flush=True)

        if args.workers > 1:
            with ProcessPoolExecutor(args.workers) as pool:
                for i in range(0, len(jobs), args.workers * 2):
                    if out_of_time():
                        break
                    for row in pool.map(_job, jobs[i : i + args.workers * 2]):
                        record(row)
        else:
            for job in jobs:
                if out_of_time():
                    break
                record(_job(job))

    summary = write_report(args.out, args.label)
    for sp, s in summary.items():
        print(f"{sp}: {s['successes']}/{s['n']} = {100 * s['rate']:.0f}%  95% CI [{100 * s['ci'][0]:.0f}%, {100 * s['ci'][1]:.0f}%]")
    print(f"report: {args.out}/report.md")


if __name__ == "__main__":
    main()
