"""Row 2.10: S6 (resume from a partly tidied table) on the held-out S6 seeds, once per container setting. Do not tune on these seeds.

    python -m scripts.s6_final --containers default --out results/s6_final/default.jsonl
    python -m scripts.s6_final --containers wide    --out results/s6_final/wide.jsonl
    python -m scripts.s6_final --report results/s6_final/default.jsonl results/s6_final/wide.jsonl

Seeds 6000-6019 were already used for the Phase 1 S6 number (0/20), so they are no longer "never seen"; this is a before/after on the same layouts, not a fresh held-out test.
`wide` (and roomy) also spread the objects put into a container (free_spot_release + bowl_free_spots), as the app does with --containers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def run(args) -> int:
    from smartarm.config import load_config, with_preset
    from smartarm.evaluation import run_episode
    from smartarm.skills import ClassicalSkills

    if args.containers != "default":
        ClassicalSkills.free_spot_release = True
        ClassicalSkills.bowl_free_spots = True
    cfg = with_preset(load_config(), args.containers)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["seed"] for l in out.read_text().splitlines()} if out.exists() else set()
    for seed in range(args.seed0, args.seed0 + args.n):
        if seed in done:
            continue
        r = run_episode("S6", seed, base_cfg=cfg)
        wrong = r.get("variant", {}).get("start_wrong_container", [])
        row = {"seed": seed, "containers": args.containers, "success": r["success"], "placed": r["placed"], "placed_start": r.get("placed_start"),
               "wrong_at_start": wrong, "wrong_recovered": [n for n in wrong if n not in r.get("unmet", [])], "unmet": r.get("unmet", []),
               "failure_codes": r.get("failure_codes", {}), "nudges": r.get("nudges"), "destructive": r.get("destructive", []),
               "error": r.get("error"), "sim_seconds": r.get("sim_seconds")}
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"seed {seed}: success={row['success']} wrong {len(wrong)} recovered {len(row['wrong_recovered'])} destructive {row['destructive']} {row['failure_codes']}", flush=True)
    return 0


def report(paths) -> int:
    for p in paths:
        rows = [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
        n = len(rows)
        wrong = sum(len(r["wrong_at_start"]) for r in rows)
        rec = sum(len(r["wrong_recovered"]) for r in rows)
        ok = sum(r["success"] for r in rows)
        dest = sum(len(r["destructive"]) for r in rows)
        errs = sum(1 for r in rows if r["error"])
        print(f"{p}: containers={rows[0]['containers']}  episodes fully tidy {ok}/{n}   objects taken out of the wrong container {rec}/{wrong}   destructive moves {dest}   crashes {errs}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--containers", default="default", choices=["default", "roomy", "wide", "wide_flat", "wide_straight"])
    ap.add_argument("--seed0", type=int, default=6000)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="results/s6_final/default.jsonl")
    ap.add_argument("--report", nargs="*")
    a = ap.parse_args(argv)
    return report(a.report) if a.report is not None else run(a)


if __name__ == "__main__":
    raise SystemExit(main())
