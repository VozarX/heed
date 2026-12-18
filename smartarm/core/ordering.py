"""Row 2.8: in which order the Executive works through the relations that are ready.

The goal graph says WHAT must be true; this says which ready relation to try next. `order` pairs in the goal always win (the lower block of a
stack goes down first); everything this module does only reorders relations that are ready at the same time.

  naive       the order the planner wrote them (the baseline)
  reverse     the planner's order backwards: a stand-in for a planner that happens to write the awkward order first (measures how much the order matters)
  far_first   objects far from the arm first: the table is clear around them, and they are the ones that fail when something has been bumped
  strategy    1. things that roll (tag "rolls") before everything else: a ball that is bumped by the arm goes out of reach, so put it away first
              2. then ordinary objects, far ones first
              3. last, objects tagged "hard" (long, awkward to grasp) or "fragile": their retries cannot disturb what is already done

Tags come from the planner's optional "hints" ({"orange": ["rolls"], "banana": ["hard"]}); `sim_hints` derives the same tags from the simulated
objects' shapes so the strategy can be measured without the language model in the loop.
"""
from __future__ import annotations

import numpy as np

MODES = ("naive", "reverse", "far_first", "strategy")
TAGS = ("rolls", "hard", "fragile")


def sim_hints(world) -> dict:
    """Tags from the simulator's object definitions: a ball rolls, a long thin object is hard to grasp."""
    out = {}
    for name, cfg in world.object_cfg.items():
        size = cfg["size"]
        if len(size) == 1:
            out[name] = ("rolls",)
        elif len(size) == 2:
            out[name] = ("hard",)
    return out


def tier(tags) -> int:
    tags = set(tags or ())
    if "rolls" in tags:
        return 0
    if tags & {"hard", "fragile"}:
        return 2
    return 1


def make_orderer(mode: str, positions, hints=lambda: {}, base=(0.0, 0.0)):
    """Returns `orderer(ready_relations) -> reordered list`, or None for the naive order.

    positions(): {object name: (x, y)} as the robot knows them now (simulator poses, or the camera's memory). Objects it does not know keep the
    planner's order and go after the ones it does."""
    if mode not in MODES:
        raise ValueError(f"unknown ordering {mode!r}, use one of {MODES}")
    if mode == "naive":
        return None
    if mode == "reverse":
        return lambda ready: list(reversed(ready))
    base = np.asarray(base, float)

    def orderer(ready: list) -> list:
        pos, tags = positions(), (hints() if mode == "strategy" else {})

        def key(item):
            index, r = item
            xy = pos.get(r.obj) if getattr(r, "obj", "") else None
            if xy is None:
                return (9, 0.0, index)
            dist = float(np.linalg.norm(np.asarray(xy, float) - base))
            return ((tier(tags.get(r.obj)) if mode == "strategy" else 1), -dist, index)

        return [r for _, r in sorted(enumerate(ready), key=key)]

    return orderer
