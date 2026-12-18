"""Row 2.4 check against a real model: does it write a valid goal for the S8 sentences?

    python3 -m scripts.plan_check                      # T1-T7, 20 layouts for T1 and 5 for the others, provider from the config
    python3 -m scripts.plan_check --tasks T1 --n 20
    python3 -m scripts.plan_check --provider ollama

For every task and layout the scene is described from simulator poses (`SceneDescription.from_truth`), the model writes a goal, and the goal is
(1) validated and (2) compared with the hand-written goal of the task (same relations; the order of the objects inside `aligned` does not matter).
Nothing moves. Cost is printed in the end (about a tenth of a cent per call at DeepSeek's prices). Layout seeds are 9000+ (never used for tuning).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter

from smartarm.llm import LLMClient
from smartarm.llm.planner import Planner
from smartarm.llm.scene import SceneDescription
from smartarm.tasks import ORDER, TASKS, _arm, _layout, parse_goal

SEED0 = 9000


def canon(goal) -> frozenset:
    out = set()
    for r in goal.relations:
        out.add((r.rel, r.obj, r.to, frozenset(r.objs) if r.objs else None, r.axis, r.value))
    return frozenset(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(ORDER))
    ap.add_argument("--n", type=int, default=0, help="layouts per task (default: 20 for T1, 5 for the rest)")
    ap.add_argument("--provider")
    ap.add_argument("--out", default="results/plan_check.jsonl")
    a = ap.parse_args(argv)
    client = LLMClient.from_config(name=a.provider)
    planner = Planner(client)
    rows, tot_cost, tot_tok = [], 0.0, 0
    for tid in a.tasks.split(","):
        task = TASKS[tid]
        n = a.n or (20 if tid == "T1" else 5)
        arm = _arm(task.novel)
        for i in range(n):
            _layout(task, arm.world, SEED0 + ORDER.index(tid) * 100 + i)
            scene = SceneDescription.from_truth(arm.world, names=task.names, flat=task.flat, fixtures=("drawer",), extra=("cup",))
            t0 = time.time()
            try:
                plan = planner.plan(task.text, scene)
            except Exception as e:      # network, balance...: stop, nothing else will work either
                print(f"{tid} layout {i}: {type(e).__name__}: {e}")
                return 1
            want = canon(parse_goal(task, arm.world))
            same = plan.goal is not None and canon(plan.goal) == want
            rows.append({"task": tid, "layout": i, "valid": plan.goal is not None, "same": same, "attempts": plan.attempts, "problems": plan.problems,
                         "say": plan.say, "tokens": plan.prompt_tokens + plan.completion_tokens, "cost": plan.cost_usd, "seconds": round(time.time() - t0, 2),
                         "goal": plan.goal.to_dict() if plan.goal else None, "raw": plan.raw})
            tot_cost += plan.cost_usd
            tot_tok += rows[-1]["tokens"]
            print(f"{tid} layout {i}: {'valid' if plan.goal else 'NO GOAL'}, {'same as hand goal' if same else 'DIFFERENT'}, "
                  f"{plan.attempts} attempt(s), {rows[-1]['seconds']} s" + (f"  problems: {plan.problems}" if plan.problems else ""))
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print()
    for tid in dict.fromkeys(r["task"] for r in rows):
        rs = [r for r in rows if r["task"] == tid]
        c = Counter(r["attempts"] for r in rs)
        print(f"{tid}: valid {sum(r['valid'] for r in rs)}/{len(rs)}, same as hand goal {sum(r['same'] for r in rs)}/{len(rs)}, attempts {dict(sorted(c.items()))}")
    print(f"total {tot_tok} tokens, about ${tot_cost:.4f}; every reply is in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
