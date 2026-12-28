"""Did a step change something it was not asked to change?

The Executive's own check looks at the object it works on. This one compares the whole table before and after every skill call (Dec 28: a block on top
of a matchbox was carried into the bin with it, and the robot said "done"). It needs a state provider with `snapshot()`:
name -> (where it is, in words; its position (x, y, z) in metres).

Two sorts of change:
    serious   something is somewhere else now: in or out of a container, off the table, off its support, or lifted along. The planner is asked what to do.
    slide     something was pushed aside on the table. Written down, nothing else: the skills look at the table again before every grasp anyway.
Things that only shift inside a container (another object lands on them) are neither.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

SLIDE = 0.02      # m, a smaller move is noise
LIFT = 0.02       # m


@dataclass(frozen=True)
class Change:
    name: str
    text: str
    serious: bool
    lifted: bool = False      # it hangs in the air with the held object: going on would make it worse


def compare(before: dict, after: dict, mine=()) -> list[Change]:
    """Changes to objects other than `mine` (the ones the step was about)."""
    out = []
    for name, (was, p) in before.items():
        if name in mine or name not in after:             # not seen now: hidden or gone, a look from above cannot tell
            continue
        now, q = after[name]
        if q[2] - p[2] > LIFT and not now.startswith("in the "):
            out.append(Change(name, f"{name} was {was} and was lifted along", True, True))
        elif now != was:
            out.append(Change(name, f"{name} was {was} and is now {now}", True))
        elif now.startswith("on ") and math.dist(q[:2], p[:2]) > SLIDE:
            out.append(Change(name, f"{name} was pushed {100 * math.dist(q[:2], p[:2]):.0f} cm aside", False))
    return out
