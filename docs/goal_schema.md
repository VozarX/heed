# Goal schema (v2)

The planner outputs the **goal state** (what should be true at the end), never a list of moves. The Executive works out
the moves, so the same goal works on any layout. This file is written to be pasted into the planner prompt (row 2.4).
The relation table comes from `smartarm/core/relations.py` (`prompt_text()`); if they disagree, the code wins.

## Format

```json
{"version": 2,
 "goal": [
   {"rel": "inside",      "obj": "apple",     "to": "bowl"},
   {"rel": "on",          "obj": "red_block", "to": "blue_block"},
   {"rel": "in_region",   "obj": "card",      "to": "table_edge"},
   {"rel": "aligned",     "objs": ["a", "b", "c"], "axis": "x"},
   {"rel": "state",       "obj": "drawer",    "value": "open"},
   {"rel": "poured_into", "obj": "cup",       "to": "bowl"}
 ],
 "order": [[1, 0]]}
```

- `version` is optional. A goal without it is read as v1 (only `inside`) and stays valid as it is.
- Every item has `"rel"` plus **exactly** the keys its relation needs, nothing more.
- `order` is optional: a pair `[i, j]` means item `i` must be true before item `j` is attempted (numbers count from 0 in `goal`).
  It must not contain a cycle.
- An exact repeat of an item is ignored. An object cannot be `inside` two containers or `on` two things.
- Names must come from the scene description: objects, containers, regions, fixtures (things with an open/closed state).

## Hints (optional, row 2.8)

`"hints": {"orange": ["rolls"], "banana": ["hard"]}` are the planner's notes about objects in the goal. Tags: `rolls` (round, rolls away if
bumped), `hard` (long, thin, awkward to grasp), `fragile`. The Executive uses them only to choose the order among relations that are ready at
the same time: rolling things first, then the rest with far objects first, hard and fragile ones last (`smartarm/core/ordering.py`). `order`
pairs always win. A hint for an unknown object, or an unknown tag, is a validation problem like any other.

## Relations

| Relation | Keys | True when | Skills | Skills exist from |
| --- | --- | --- | --- | --- |
| `inside` | obj, to = container | the object is inside the container | pick, place | now |
| `on` | obj, to = object or `"table"` | the object rests on top of the other (xy overlap, gap under 1 cm), or on the table outside any container | pick, place_on | phase 2 (row 2.2.1) |
| `in_region` | obj, to = region name | the object's centre is inside the region rectangle, on the table, not in a container | pick, place_at | phase 2 (row 2.2.1) |
| `aligned` | objs (2 or more, in order), axis = `"x"` or `"y"` | the centres lie within 1 cm of one line parallel to the axis and increase along it in the listed order | pick, place_at | phase 2 (row 2.2.1) |
| `state` | obj = fixture, value = `"open"` or `"closed"` | the drawer or lid is in that state | pull, push | phase 3 (VLA) |
| `poured_into` | obj = the cup, to = container | the contents of the cup ended up in the container | pour | phase 3 (VLA) |

`stacked(a, b, c)` (a at the bottom) is not a relation of its own. Write it as
`on(b, a)` + `on(c, b)` and `"order": [[0, 1]]`, so the lower block goes down first:

```json
{"version": 2, "goal": [
  {"rel": "on", "obj": "b", "to": "a"},
  {"rel": "on", "obj": "c", "to": "b"}],
 "order": [[0, 1]]}
```

Axis convention: the frame has +x forward (away from the arm base) and +y to the arm's left. `aligned` along `"x"` means
objects in a row going away from the arm, sharing the same y.

## Regions (config `sim.regions`, rectangles x0 x1 y0 y1)

`left_half`, `right_half`, `table_edge` (the far strip), `handoff` (centre, near the arm). The prompt lists the names the
scene really has.

## When a goal cannot be done yet

The goal is still valid. The Executive checks the skills before moving anything; if one is missing it reports
`NO_SKILL` for that relation ("no skill ['pour'] yet") and carries on with the rest. `NO_SKILL` is never retried. The
planner should tell the person what it cannot do, not retry or invent another goal.

## Errors

Validation lists every problem at once (`GoalError.problems`), one line each, starting with `item N:`, so the planner can
be given all of them in a single repair message.
