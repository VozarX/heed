"""Row 2.2.2: the task suite T1-T7 and the evaluation split S8.

Each task is a hand-written goal (from 2.4 the LLM writes them) on a layout that suits the task. An episode runs the Executive on the goal and
the simulator judges every relation, whatever the mode: ground truth (the skills and the Executive read poses from the simulator) or
camera only (`perception={...}`: the skills see the table through the overhead camera, and the Executive's verdict is the camera's).

  T1 tidy     "Tidy the table."                                   inside x 6                       all six objects on the table
  T2 sort     "Blue block in the bowl, the other blocks in the bin."  inside x 3 (by attribute)     the three blocks on the table
  T3 stack    "Stack the blocks, blue at the bottom."             on x 2 + order                   the three blocks
  T4 line up  "Line the blocks up along the x axis."              aligned                          the three blocks (on the line's side of the table)
  T5 push     "Push the card to the right side."                  in_region (right_half)           card + two objects, novel-object scene
  T6 pour     "Pour the cup into the bowl."                       poured_into                      must fail cleanly with NO_SKILL
  T7 drawer   "Open the drawer."                                  state                            must fail cleanly with NO_SKILL

Seeds: 8000 + 10 * (task number - 1) + episode. Never tuned on.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .stats import wilson

S8_BASE = 8000
BLOCKS = ["blue_block", "green_block", "purple_block"]


@dataclass(frozen=True)
class Task:
    id: str
    text: str
    names: tuple | None       # objects on the table (None = all six)
    goal: dict                # goal graph v2 (written for the hero scene; T5 differs)
    needs: tuple              # skills the goal needs
    novel: bool = False       # run in the novel-object scene (it has the card)
    expect_no_skill: bool = False
    flat: tuple = ()          # objects pushed instead of picked


def _inside(o, c):
    return {"rel": "inside", "obj": o, "to": c}


TASKS = {t.id: t for t in (
    Task("T1", "Tidy the table.", None,
         {"goal": [_inside(n, c) for n, c in (("apple", "bowl"), ("orange", "bowl"), ("banana", "bowl"),
                                              ("blue_block", "bin"), ("green_block", "bin"), ("purple_block", "bin"))]},
         ("pick", "place")),
    Task("T2", "Blue block in the bowl, the other blocks in the bin.", tuple(BLOCKS),
         {"goal": [_inside("blue_block", "bowl"), _inside("green_block", "bin"), _inside("purple_block", "bin")]},
         ("pick", "place")),
    Task("T3", "Stack the blocks, blue at the bottom.", tuple(BLOCKS),
         {"version": 2, "goal": [{"rel": "on", "obj": "green_block", "to": "blue_block"},
                                 {"rel": "on", "obj": "purple_block", "to": "green_block"}], "order": [[0, 1]]},
         ("pick", "place_on")),
    Task("T4", "Line the blocks up along the x axis.", tuple(BLOCKS),
         {"version": 2, "goal": [{"rel": "aligned", "objs": ["blue_block", "green_block", "purple_block"], "axis": "x"}]},
         ("pick", "place_at")),
    Task("T5", "Push the card to the right side.", ("card", "apple", "blue_block"),
         {"version": 2, "goal": [{"rel": "in_region", "obj": "card", "to": "right_half"}]},
         ("push_to",), novel=True, flat=("card",)),
    Task("T6", "Pour the cup into the bowl.", None,
         {"version": 2, "goal": [{"rel": "poured_into", "obj": "cup", "to": "bowl"}]}, ("pour",), expect_no_skill=True),
    Task("T7", "Open the drawer.", None,
         {"version": 2, "goal": [{"rel": "state", "obj": "drawer", "value": "open"}]}, ("pull",), expect_no_skill=True),
)}
ORDER = list(TASKS)


def ground_truth_dossier(gt, sk):
    """Row 2.13: the dossier for a ground-truth run. HEED_DOSSIER=0 switches it off (for before/after comparisons)."""
    import os
    from .core import Dossier
    if os.environ.get("HEED_DOSSIER", "1") == "0":
        return None
    return Dossier(gt, locate=sk.locate, holding=sk.holding, reach=sk.can_reach)


def task_seed(task_id: str, i: int) -> int:
    return S8_BASE + 10 * ORDER.index(task_id) + i


def parse_goal(task: Task, world):
    """The task's goal, validated against the scene (a pretend cup and drawer exist for T6 and T7: they are what the planner would ask for)."""
    from .core import GoalGraph

    return GoalGraph.from_dict(task.goal, set(world.object_cfg) | {"cup"}, set(world.containers), set(world.regions), {"drawer"})


# ---- the arms: one hero scene and one novel scene per process ------------------------------------------------------
_ARMS: dict = {}


def _arm(novel: bool):
    from .hardware.sim_arm import SimArm
    from .sim.novel import novel_config
    from .sim.world import SimWorld

    if novel not in _ARMS:
        _ARMS[novel] = SimArm(world=SimWorld(novel_config())) if novel else SimArm()
    return _ARMS[novel]


def _layout(task: Task, world, seed: int) -> None:
    """Scatter the task's objects. T5 puts the card in the left half, inside the arm's fan, away from the containers."""
    from .sim.novel import reset_novel  # noqa: F401  (kept for T5 variants with more novel objects)

    names = list(task.names) if task.names else None
    world.reset(seed, names)
    if task.id == "T5":
        rng = np.random.default_rng([seed, 5])
        for _ in range(50):
            xy = (rng.uniform(0.20, 0.28), rng.uniform(0.02, 0.07))
            others = [p.position[:2] for n, p in world.object_poses().items() if n in task.names and n != "card"]
            if all(np.linalg.norm(np.array(xy) - o) > 0.07 for o in others):
                break
        world.put_object("card", *xy, yaw=float(rng.uniform(0, np.pi)))
        world.step(0.4)


def run_task_episode(task_id: str, i: int, perception: dict | None = None) -> dict:
    from .core import Executive, FailureCode, check_truth
    from .evaluation import _camera_stack
    from .skills import ClassicalSkills, GroundTruthState

    task, seed = TASKS[task_id], task_seed(task_id, i)
    row: dict = {"split": f"S8-{task_id}", "seed": seed, "task": task_id}
    t_wall = time.time()
    try:
        arm = _arm(task.novel)
        world = arm.world
        _layout(task, world, seed)
        goal = parse_goal(task, world)
        if perception:
            # the card is not in SigLIP's label set (naming it is 1.7.7's job) and is only 1.5 mm high (found with an empty-table photo)
            p = dict(perception, namer="oracle", use_reference=True) if task.novel else perception
            sk, _model, ex = _camera_stack(arm, world, p)
            ex.flat = frozenset(task.flat)
            row["names_from"] = p["namer"]
        else:
            sk = ClassicalSkills(arm)
            gt = GroundTruthState(world)
            ex = Executive(sk.as_dict(), gt, flat_objects=task.flat, dossier=ground_truth_dossier(gt, sk))
        sk.recover({})
        t0 = world.data.time
        rep = ex.run(goal)
        truths = [bool(check_truth(r, world)[0]) for r in goal.relations]
        codes = [f.failure_code for f in rep.failures() if f.failure_code]
        clean = bool(task.expect_no_skill and rep.failures() and all(c is FailureCode.NO_SKILL for c in codes)
                     and len(rep.results) == len(rep.failures()))
        row.update(
            success=bool(all(truths)), relations=len(truths), met=int(sum(truths)), clean_no_skill=clean,
            steps=len(rep.results), failed_steps=len(rep.failures()), replans=rep.replans,
            sim_seconds=round(world.data.time - t0, 1),
            failure_codes=dict(Counter(c.value for c in codes)), unmet=[r.key() for r in rep.unmet],
        )
        if perception:
            row.update(camera_success=bool(rep.success), agree=bool(rep.success) == bool(all(truths)), truth_reads=int(getattr(sk, "truth_reads", 0)))
    except Exception as e:  # a crash is a failed episode, never a silent gap
        row.update(success=False, relations=0, met=0, clean_no_skill=False, error=f"{type(e).__name__}: {e}", failure_codes={"ERROR": 1}, unmet=[],
                   steps=0, failed_steps=0, replans=0, sim_seconds=0.0)
    row["wall_seconds"] = round(time.time() - t_wall, 1)
    return row


# ---- reports -------------------------------------------------------------------------------------------------------
def summarize_s8(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        if r["split"].startswith("S8-"):
            by[r["task"]].append(r)
    out = {}
    for t in ORDER:
        rs = by.get(t)
        if not rs:
            continue
        task = TASKS[t]
        key = "clean_no_skill" if task.expect_no_skill else "success"
        k = sum(bool(r[key]) for r in rs)
        lo, hi = wilson(k, len(rs))
        out[t] = {"text": task.text, "metric": "failed cleanly with NO_SKILL" if task.expect_no_skill else "all relations true (simulator)",
                  "n": len(rs), "k": k, "rate": k / len(rs), "ci": [lo, hi],
                  "mean_relations_met": float(np.mean([r["met"] / max(r["relations"], 1) for r in rs])),
                  "failure_codes": dict(sum((Counter(r["failure_codes"]) for r in rs), Counter())),
                  "errors": sum("error" in r for r in rs),
                  "mean_sim_seconds": float(np.mean([r["sim_seconds"] for r in rs if r["success"]])) if any(r["success"] for r in rs) else None}
        cam = [r for r in rs if "agree" in r]
        if cam:
            out[t]["camera"] = {"agree": sum(r["agree"] for r in cam), "n": len(cam), "camera_says_done": sum(r["camera_success"] for r in cam),
                                "truth_reads": sum(r.get("truth_reads", 0) for r in cam)}
    return out


def s8_markdown(summary: dict, label: str = "") -> str:
    lines = [f"# S8 task suite {label}".rstrip(), "",
             "| Task | Instruction | Episodes | Result | 95% CI | Relations met | What counts |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for t, s in summary.items():
        lines.append(f"| {t} | {s['text']} | {s['n']} | {s['k']}/{s['n']} = {100 * s['rate']:.0f}% | {100 * s['ci'][0]:.0f}-{100 * s['ci'][1]:.0f}% | "
                     f"{100 * s['mean_relations_met']:.0f}% | {s['metric']} |")
    lines.append("")
    for t, s in summary.items():
        extra = f"; camera verdict agrees with the simulator in {s['camera']['agree']}/{s['camera']['n']}, ground-truth reads {s['camera']['truth_reads']}" if "camera" in s else ""
        err = f"; **{s['errors']} crashed**" if s["errors"] else ""
        lines.append(f"- {t}: failed steps by code {s['failure_codes'] or 'none'}{extra}{err}")
    return "\n".join(lines) + "\n"


def load_s8(out_dir) -> list[dict]:
    path = Path(out_dir) / "episodes.jsonl"
    rows: dict = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[(r["split"], r["seed"])] = r
    return list(rows.values())
