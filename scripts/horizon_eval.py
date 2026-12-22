"""Row 4.12: π1-style evaluation. Task progress, successes per hour, horizon curve, one-component ablations, leakage audit.

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python -m scripts.horizon_eval \
        --conditions classical,no_dossier,no_retry,no_recover --per-length 6 --out results/horizon_dev --budget 150
    python -m scripts.horizon_eval --out results/horizon_dev --report-only        # writes <out>/report.md and the plot

Tasks come from `smartarm/taskgen.py` (tidy / stack / mix at every length the grammar offers). Conditions (the executive with one thing removed):
  classical     ground-truth poses, the full Executive (retries, recover, dossier)   <- the reference: its sim time is the task's duration
  camera        the overhead camera finds and names the objects (simulator names), same Executive
  no_dossier    no preconditions, no evidence
  no_retry      one attempt per relation (max_attempts=1)
  no_recover    the `recover` skill (open the gripper, go home) is removed
A VLA condition is added when the VLA exists (rows 3.5, 3.6); this script then takes `--conditions vla` from the same table.

Metrics per condition: success, task progress (share of the goal's relations true at the end, simulator verdict), successes per hour of simulated
time (all episodes' time, failed ones too), and the 50% horizon: a logistic fit of success against log task duration, where a task's duration is the
scripted expert's simulated seconds on that same task (the `classical` row). The horizon is reported as '>max' (or '<min') when the curve never
crosses 50% inside the tasks that were run, and as a number only when it does.
Seeds 20000+ (fresh: never used for tuning). One process = one --out folder, resumable.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from smartarm.stats import wilson
from smartarm.taskgen import fit_horizon, ladder, leakage, training_steps

FIRST_SEED = 20000
CONDITIONS = ("classical", "camera", "no_dossier", "no_retry", "no_recover")


def run_one(task, condition: str, arm) -> dict:
    from smartarm.core import Dossier, Executive, GoalGraph, check_truth
    from smartarm.evaluation import _camera_stack
    from smartarm.skills import ClassicalSkills, GroundTruthState

    w = arm.world
    row = dict(task=task.id, kind=task.kind, size=task.size, length=task.length, seed=task.seed, condition=condition)
    t_wall = time.time()
    try:
        w.reset(task.seed, names=list(task.names))
        goal = GoalGraph.from_dict(task.goal, set(w.object_cfg), set(w.containers), set(w.regions))
        if condition == "camera":
            sk, _model, ex = _camera_stack(arm, w, {"namer": "oracle"})
        else:
            sk = ClassicalSkills(arm)
            gt = GroundTruthState(w)
            ex = Executive(sk.as_dict(), gt, dossier=None if condition == "no_dossier" else Dossier(gt, locate=sk.locate, holding=sk.holding, reach=sk.can_reach),
                           max_attempts=1 if condition == "no_retry" else 3)
            if condition == "no_recover":
                ex.skills.pop("recover", None)
        sk.recover({})
        t0 = w.data.time
        rep = ex.run(goal)
        truths = [bool(check_truth(r, w)[0]) for r in goal.relations]
        codes = [f.failure_code.value for f in rep.failures() if f.failure_code]
        row.update(success=bool(all(truths)), relations=len(truths), progress=sum(truths) / len(truths), sim_seconds=round(w.data.time - t0, 1),
                   failed_steps=len(rep.failures()), failure_codes=dict(Counter(codes)))
    except Exception as e:                       # a crash is a failed episode, never a silent gap
        row.update(success=False, relations=len(task.goal["goal"]), progress=0.0, sim_seconds=0.0, failed_steps=0, failure_codes={"ERROR": 1},
                   error=f"{type(e).__name__}: {e}")
    row["wall_seconds"] = round(time.time() - t_wall, 1)
    return row


def load(out) -> list[dict]:
    p = Path(out) / "episodes.jsonl"
    rows = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[(r["task"], r["condition"])] = r
    return list(rows.values())


def analyse(rows: list[dict], train: set | None = None, tasks: dict | None = None) -> dict:
    """Per condition: n, success (Wilson), progress, successes/hour, horizon; plus per-length success and a leakage split."""
    ref = {r["task"]: r["sim_seconds"] for r in rows if r["condition"] == "classical" and r["sim_seconds"] > 0}
    out = {}
    for cond in sorted({r["condition"] for r in rows}):
        rs = [r for r in rows if r["condition"] == cond]
        k = sum(r["success"] for r in rs)
        hours = sum(r["sim_seconds"] for r in rs) / 3600
        used = [r for r in rs if r["task"] in ref]
        h, slope, _ = fit_horizon([ref[r["task"]] for r in used], [float(r["success"]) for r in used]) if len(used) >= 4 else (None, 0.0, 0.0)
        if h is None and used:
            succ = np.mean([r["success"] for r in used])
            h = ">max" if succ >= 0.5 else "<min"
        bylen = defaultdict(list)
        for r in rs:
            bylen[r["length"]].append(r)
        e = dict(n=len(rs), k=k, rate=k / len(rs), ci=wilson(k, len(rs)), progress=float(np.mean([r["progress"] for r in rs])),
                 successes_per_hour=(k / hours) if hours > 0 else None, sim_hours=hours, horizon_s=h,
                 by_length={L: (sum(x["success"] for x in v), len(v)) for L, v in sorted(bylen.items())},
                 failure_codes=dict(sum((Counter(r["failure_codes"]) for r in rs), Counter())), errors=sum("error" in r for r in rs))
        if train is not None and tasks:
            seen = [r for r in rs if r["task"] in tasks and leakage(tasks[r["task"]], train)["all_seen"]]
            e["leakage"] = dict(all_steps_seen=len(seen), n=len(rs), seen_success=sum(r["success"] for r in seen),
                                unseen_success=k - sum(r["success"] for r in seen))
        out[cond] = e
    return out


def markdown(res: dict, label: str = "") -> str:
    L = [f"# Horizon evaluation {label}".rstrip(), "",
         "| Condition | Tasks | Success (95% CI) | Task progress | Successes/hour | 50% horizon (task seconds) |", "| --- | --- | --- | --- | --- | --- |"]
    for c, e in res.items():
        h = e["horizon_s"]
        hs = "n/a" if h is None else (h if isinstance(h, str) else f"{h:.0f}")
        sph = "n/a" if e["successes_per_hour"] is None else f"{e['successes_per_hour']:.0f}"
        L.append(f"| {c} | {e['n']} | {e['k']}/{e['n']} = {100 * e['rate']:.0f}% ({100 * e['ci'][0]:.0f}-{100 * e['ci'][1]:.0f}%) | "
                 f"{100 * e['progress']:.0f}% | {sph} | {hs} |")
    lens = sorted({n for e in res.values() for n in e["by_length"]})
    L += ["", "Success by task length (skill calls a perfect run needs):", "", "| Condition | " + " | ".join(str(n) for n in lens) + " |", "| --- |" + " --- |" * len(lens)]
    for c, e in res.items():
        L.append(f"| {c} | " + " | ".join(f"{e['by_length'][n][0]}/{e['by_length'][n][1]}" if n in e["by_length"] else "-" for n in lens) + " |")
    L.append("")
    for c, e in res.items():
        L.append(f"- {c}: failed steps by code {e['failure_codes'] or 'none'}" + (f"; **{e['errors']} crashed**" if e["errors"] else "")
                 + (f"; leakage: {e['leakage']['all_steps_seen']}/{e['leakage']['n']} tasks have every step in the training data "
                    f"({e['leakage']['seen_success']} succeeded among them, {e['leakage']['unseen_success']} among the rest)" if "leakage" in e else ""))
    return "\n".join(L) + "\n"


def plot(rows: list[dict], path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    ref = {r["task"]: r["sim_seconds"] for r in rows if r["condition"] == "classical" and r["sim_seconds"] > 0}
    fig, ax = plt.subplots(figsize=(6, 4))
    for cond in sorted({r["condition"] for r in rows}):
        by = defaultdict(list)
        for r in rows:
            if r["condition"] == cond and r["task"] in ref:
                by[r["length"]].append((ref[r["task"]], r["progress"]))
        xs = sorted(by)
        ax.plot([np.mean([a for a, _ in by[x]]) for x in xs], [np.mean([b for _, b in by[x]]) for x in xs], marker="o", label=cond)
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_xscale("log"), ax.set_xlabel("task duration (scripted expert, simulated s)"), ax.set_ylabel("task progress"), ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="classical,no_dossier,no_retry,no_recover")
    ap.add_argument("--per-length", type=int, default=4, help="tasks per (kind, size)")
    ap.add_argument("--first-seed", type=int, default=FIRST_SEED)
    ap.add_argument("--kinds", default="tidy,stack,mix")
    ap.add_argument("--max-length", type=int, default=99)
    ap.add_argument("--crowd", action="store_true", help="SO-101 scene only: the objects spawn closer together and closer to the arm (more collisions, so retries and recovery matter)")
    ap.add_argument("--arm", default=None, help="ur5e or leave empty for the default arm profile")
    ap.add_argument("--train-dataset", default=None, help="a recorded dataset folder: the leakage audit compares task steps with its step texts")
    ap.add_argument("--out", default="results/horizon_dev")
    ap.add_argument("--budget", type=float, default=0, help="stop starting new episodes after this many seconds")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    if a.first_seed < FIRST_SEED:
        raise SystemExit(f"seeds below {FIRST_SEED} belong to dev, tuning or other evaluations")
    tasks = [t for t in ladder(a.per_length, a.first_seed, tuple(a.kinds.split(","))) if t.length <= a.max_length]
    by_id = {t.id: t for t in tasks}
    out = Path(a.out)
    if not a.report_only:
        from smartarm.config import load_config
        from smartarm.hardware.sim_arm import SimArm
        done = {(r["task"], r["condition"]) for r in load(out)}
        conds = a.conditions.split(",")
        jobs = [(t, c) for c in conds for t in tasks if (t.id, c) not in done]
        if "classical" not in conds and not any(c == "classical" for _, c in done):
            print("note: no `classical` rows yet; horizons need them (the expert's time is the task duration)")
        print(f"{len(jobs)} episodes to run ({len(done)} done)", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        cfg = load_config(arm=a.arm) if a.arm else load_config()
        if a.crowd:
            if a.arm:
                raise SystemExit("--crowd is tuned for the SO-101 scene; set the UR5e spawn numbers first")
            cfg["sim"]["spawn"].update({"radius": [0.12, 0.24], "azimuth_deg": [-38, 38], "min_separation": 0.006})
        with SimArm(cfg=cfg) as arm:
            for t, c in jobs:
                if a.budget and time.time() - t0 > a.budget:
                    break
                row = run_one(t, c, arm)
                with open(out / "episodes.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"{t.id:14s} {c:11s} {'OK  ' if row['success'] else 'FAIL'} {row['progress']:.2f} progress, {row['sim_seconds']:.0f} sim s, {row['failure_codes'] or '-'}"
                      + (f"  ERROR {row['error']}" if "error" in row else ""), flush=True)
    rows = load(out)
    if not rows:
        return
    train = training_steps(a.train_dataset) if a.train_dataset else None
    res = analyse(rows, train, by_id)
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=str))
    (out / "report.md").write_text(markdown(res, a.label))
    print(markdown(res, a.label))
    if plot(rows, out / "horizon.png"):
        print(f"plot: {out / 'horizon.png'}")


if __name__ == "__main__":
    main()
