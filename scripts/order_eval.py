"""Row 2.8: does the pick-order strategy tidy more tables than the planner's order, on the same layouts?

    python3 -m scripts.order_eval --splits S0,S1 --n 20 --seed0 200                 # tuning seeds (200-499): look, adjust
    python3 -m scripts.order_eval --splits S0,S1 --n 50 --seed0 1000 --out results/order_final   # held-out seeds: run ONCE at the end
    python3 -m scripts.order_eval --report-only --out results/order_dev

Every mode (naive, far_first, strategy) runs the SAME seeds, so the comparison is paired: for each layout we know whether the order made the
difference. Episodes are appended to <out>/<mode>/episodes.jsonl, so a run can be stopped and continued. --perception runs the camera-only stack.
Headless: xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.order_eval ...
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

from smartarm.core.ordering import MODES
from smartarm.evaluation import append_row, load_rows, run_episode
from smartarm.stats import wilson


def sign_test_p(only_a: int, only_b: int) -> float:
    """Two-sided exact binomial p-value on the layouts where exactly one of the two orders succeeded (McNemar's exact test)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def report(out: Path, splits, modes) -> str:
    rows = {m: {(r["split"], r["seed"]): r for r in load_rows(out / m)} for m in modes}
    lines = ["# Pick order: same layouts, different order", ""]
    lines += ["| Split | Order | Tidy | 95% CI | Mean sim seconds | Failed steps | Failure codes |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for sp in splits:
        keys = sorted(k for k in rows[modes[0]] if k[0] == sp and all(k in rows[m] for m in modes))
        for m in modes:
            rs = [rows[m][k] for k in keys]
            if not rs:
                continue
            k = sum(bool(r["success"]) for r in rs)
            lo, hi = wilson(k, len(rs))
            codes = Counter()
            for r in rs:
                codes.update(r.get("failure_codes") or {})
            lines.append(f"| {sp} | {m} | {k}/{len(rs)} = {100 * k / len(rs):.0f}% | {100 * lo:.0f}-{100 * hi:.0f}% | "
                         f"{sum(r['sim_seconds'] for r in rs) / len(rs):.0f} | {sum(r['failed_steps'] for r in rs)} | {dict(codes) or '-'} |")
    lines += ["", "Paired against the naive order (layouts where exactly one of the two succeeded):", "",
              "| Split | Order | Only this order tidied | Only naive tidied | Both | Neither | Exact p |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for sp in splits:
        keys = sorted(k for k in rows["naive"] if k[0] == sp and all(k in rows[m] for m in modes))
        for m in modes:
            if m == "naive" or not keys:
                continue
            a = sum(bool(rows[m][k]["success"]) and not rows["naive"][k]["success"] for k in keys)
            b = sum(bool(rows["naive"][k]["success"]) and not rows[m][k]["success"] for k in keys)
            both = sum(bool(rows[m][k]["success"]) and bool(rows["naive"][k]["success"]) for k in keys)
            lines.append(f"| {sp} | {m} | {a} | {b} | {both} | {len(keys) - a - b - both} | {sign_test_p(a, b):.2f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="S0,S1")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=200)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--out", default="results/order_dev")
    ap.add_argument("--crowd", action="store_true", help="a crowded table: the six objects spawn closer together and closer to the arm (S0 is already fairly open)")
    ap.add_argument("--perception", action="store_true")
    ap.add_argument("--namer", default="oracle")
    ap.add_argument("--budget", type=float, default=0, help="stop starting new episodes after this many seconds")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)
    out, splits = Path(a.out), a.splits.split(",")
    run_modes = a.modes.split(",")                      # one mode per process lets three processes share the work
    modes = list(dict.fromkeys(["naive"] + run_modes + [m for m in MODES if (out / m).exists()]))   # the report always compares with naive
    if not a.report_only:
        t0 = time.time()
        perception = {"namer": a.namer} if a.perception else None
        base = None
        if a.crowd:
            from smartarm.config import load_config
            base = load_config()
            base["sim"]["spawn"].update({"radius": [0.14, 0.22], "azimuth_deg": [-30, 30], "min_separation": 0.006})
        done = {m: {(r["split"], r["seed"]) for r in load_rows(out / m)} for m in run_modes}
        for i in range(a.n):                   # one layout at a time, all orders, so a stopped run is still paired
            for sp in splits:
                seed = a.seed0 + i
                for m in run_modes:
                    if (sp, seed) in done[m]:
                        continue
                    if a.budget and time.time() - t0 > a.budget:
                        print("budget used up; run again to continue")
                        i = a.n
                        break
                    row = run_episode(sp, seed, base, perception, order=m)
                    append_row(out / m, row)
                    print(f"{sp} seed {seed} {m:9s}: {'OK  ' if row['success'] else 'FAIL'} {row.get('placed', 0)}/6 placed, {row['sim_seconds']} sim s, codes {row['failure_codes'] or '-'}", flush=True)
                else:
                    continue
                break
            else:
                continue
            break
    modes = [m for m in modes if (out / m).exists()]
    text = report(out, splits, modes)
    (out).mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
