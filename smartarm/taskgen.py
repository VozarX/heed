"""Row 4.12: goal graphs generated from the relation grammar at increasing length, for the horizon evaluation.

A task is a goal plus the objects on the table. Its length is the number of skill calls a perfect run needs (pick + place = 2 per
relation); its duration is the scripted expert's time on the same layout (measured by `scripts/horizon_eval.py`, not guessed here).

Grammar (hero objects only; the shape-suite objects can be added the same way):
  tidy   `inside(o, goal container of o)` for k of the six objects                       length 2k   (k = 1..6)
  stack  `on(green, blue)`, then `on(purple, green)` with an order edge                  length 2 or 4
  mix    j fruit in the bowl + a two- or three-block stack                               length 2j + 2 or 2j + 4  (j = 1..3)

Every generator is deterministic in (kind, size, seed), uses each object at most once as the moved object, and returns a dict the
GoalGraph parser accepts. `leakage` compares a task's steps with a training set's step texts (the audit in the π1 practice list).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FRUIT = ["apple", "orange", "banana"]
BLOCKS = ["blue_block", "green_block", "purple_block"]
HERO = FRUIT + BLOCKS
GOAL_OF = {**{f: "bowl" for f in FRUIT}, **{b: "bin" for b in BLOCKS}}


@dataclass(frozen=True)
class GeneratedTask:
    kind: str
    size: int
    seed: int
    goal: dict
    names: tuple
    length: int                 # skill calls a perfect run needs

    @property
    def id(self) -> str:
        return f"{self.kind}{self.size}-{self.seed}"

    def steps(self) -> list[str]:
        """The step texts a VLA would be asked for (see smartarm.recorder.step_text): the audit compares these with its training data."""
        out = []
        for item in self.goal["goal"]:
            obj = item.get("obj") or ""
            out.append(f"pick up the {obj.replace('_', ' ')}")
            if item["rel"] == "inside":
                out.append(f"put it in the {item['to']}")
            elif item["rel"] == "on":
                out.append(f"put it on the {item['to'].replace('_', ' ')}")
        return out


def _inside(o: str) -> dict:
    return {"rel": "inside", "obj": o, "to": GOAL_OF[o]}


def _stack(m: int) -> tuple[list, list]:
    """m = 2 or 3 blocks: green on blue, then purple on green."""
    items = [{"rel": "on", "obj": "green_block", "to": "blue_block"}]
    if m == 3:
        items.append({"rel": "on", "obj": "purple_block", "to": "green_block"})
    return items, [[0, 1]] if m == 3 else []


def generate(kind: str, size: int, seed: int) -> GeneratedTask:
    rng = np.random.default_rng([seed, size, {"tidy": 1, "stack": 2, "mix": 3}[kind]])
    if kind == "tidy":
        if not 1 <= size <= 6:
            raise ValueError("tidy size is 1..6 objects")
        objs = [HERO[i] for i in rng.permutation(6)[:size]]
        goal, names, order = [_inside(o) for o in objs], objs, []
    elif kind == "stack":
        if size not in (2, 3):
            raise ValueError("stack size is 2 or 3 blocks")
        goal, order = _stack(size)
        names = BLOCKS[:size] if size == 3 else ["blue_block", "green_block"]
    elif kind == "mix":
        if not 1 <= size <= 3:
            raise ValueError("mix size is 1..3 fruit")
        fruit = [FRUIT[i] for i in rng.permutation(3)[:size]]
        m = 2 + int(rng.integers(0, 2))
        stack, order = _stack(m)
        order = [[len(fruit) + a, len(fruit) + b] for a, b in order]
        goal = [_inside(f) for f in fruit] + stack
        names = fruit + (BLOCKS[:3] if m == 3 else ["blue_block", "green_block"])
    else:
        raise ValueError(f"unknown kind {kind!r}")
    d = {"goal": goal} if not order else {"version": 2, "goal": goal, "order": order}
    if any(i["rel"] == "on" for i in goal):
        d["version"] = 2
    return GeneratedTask(kind, size, seed, d, tuple(names), 2 * len(goal))


def ladder(per_length: int, first_seed: int, kinds=("tidy", "stack", "mix")) -> list[GeneratedTask]:
    """`per_length` tasks of every (kind, size) the grammar offers, shortest first. Seeds: first_seed + 100 * combination + i."""
    out, combo = [], 0
    for k in kinds:
        for s in {"tidy": range(1, 7), "stack": (2, 3), "mix": range(1, 4)}[k]:
            out += [generate(k, s, first_seed + 100 * combo + i) for i in range(per_length)]
            combo += 1
    return sorted(out, key=lambda t: (t.length, t.id))


# ---- leakage audit ---------------------------------------------------------------------------------------------------
def training_steps(dataset_root) -> set[str]:
    """Every step text in a recorded dataset (meta/episodes.jsonl: each skill segment's `step`, else the episode's task string)."""
    path = Path(dataset_root) / "meta" / "episodes.jsonl"
    steps: set[str] = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        ep = json.loads(line)
        got = [s["step"] for s in ep.get("skills", []) if s.get("step")]
        steps.update(got or ep.get("tasks", []))
    return steps


def leakage(task: GeneratedTask, train: set[str]) -> dict:
    """Share of the task's steps that appear verbatim in the training data, and whether all of them do (a near-identical goal)."""
    steps = task.steps()
    seen = [s in train for s in steps]
    return {"steps": len(steps), "seen": int(sum(seen)), "fraction": (sum(seen) / len(steps)) if steps else 0.0, "all_seen": bool(all(seen))}


# ---- horizon fit -----------------------------------------------------------------------------------------------------
def fit_horizon(durations, outcomes, iters: int = 200):
    """Logistic fit of outcome (0..1) against log duration; returns (horizon_seconds_at_50pct or None, slope, intercept).

    None when the curve never crosses 50% inside the data range (everything above or below: report '>max' or '<min', not a number)."""
    x = np.log(np.asarray(durations, float))
    y = np.asarray(outcomes, float)
    if len(x) < 4 or np.ptp(x) < 1e-9:
        return None, 0.0, 0.0
    xs = (x - x.mean()) / x.std()
    w = np.zeros(2)
    A = np.c_[np.ones_like(xs), xs]
    for _ in range(iters):                 # ridge-regularised Newton steps: keeps the fit finite when the data separate perfectly
        p = 1 / (1 + np.exp(-A @ w))
        g = A.T @ (p - y) + 0.1 * w
        H = (A.T * (p * (1 - p))) @ A + 0.1 * np.eye(2)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    if abs(w[1]) < 1e-6:
        return None, float(w[1]), float(w[0])
    x50 = -w[0] / w[1] * x.std() + x.mean()
    if not (x.min() <= x50 <= x.max()):
        return None, float(w[1]), float(w[0])
    return float(np.exp(x50)), float(w[1]), float(w[0])
