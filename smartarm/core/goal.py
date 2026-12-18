"""The goal graph: what should be true at the end, never where things are.

The LLM planner (or, later, a demonstration video) produces one of these. The Executive
works out the moves, so the same goal works on any layout.

    v1  {"goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}, ...]}
    v2  {"version": 2, "goal": [{"rel": "on", "obj": "a", "to": "b"}, ...], "order": [[0, 1]]}

`order` pairs [i, j] say goal item i must be true before item j is attempted. A goal without
`version` is read as v1; v1 goals stay valid as they are. Relations live in relations.py.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .relations import REGISTRY, RELATIONS, Relation, Scene

SUPPORTED_RELATIONS = RELATIONS
_TOP_KEYS = {"version", "goal", "order", "hints"}
HINT_TAGS = ("rolls", "hard", "fragile")   # 2.8: what the planner may say about an object; the Executive orders by it (core/ordering.py)


class GoalError(ValueError):
    """The goal is malformed. `.problems` lists every issue, so an LLM can be told all of them at once."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


def _has_cycle(n: int, pairs) -> bool:
    after = {i: [] for i in range(n)}
    indeg = [0] * n
    for i, j in pairs:
        after[i].append(j)
        indeg[j] += 1
    ready = [i for i in range(n) if indeg[i] == 0]
    seen = 0
    while ready:
        i = ready.pop()
        seen += 1
        for j in after[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(j)
    return seen < n


@dataclass(frozen=True)
class GoalGraph:
    relations: tuple[Relation, ...]
    order: tuple = ()          # ((i, j), ...) indices into `relations`: i must hold before j is attempted
    hints: tuple = ()          # ((object, (tag, ...)), ...): optional notes from the planner, see HINT_TAGS

    def to_dict(self) -> dict:
        v2 = bool(self.order) or bool(self.hints) or any(r.rel != "inside" for r in self.relations)
        out: dict = {"version": 2} if v2 else {}
        out["goal"] = [r.to_item() for r in self.relations]
        if self.order:
            out["order"] = [list(p) for p in self.order]
        if self.hints:
            out["hints"] = {o: list(tags) for o, tags in self.hints}
        return out

    def prerequisites(self, relation: Relation) -> list[Relation]:
        """The relations that must hold before `relation` is attempted."""
        if relation not in self.relations:
            return []
        j = self.relations.index(relation)
        return [self.relations[i] for i, k in self.order if k == j]

    def without(self, relation: Relation) -> "GoalGraph":
        keep = [k for k, r in enumerate(self.relations) if r != relation]
        new = {old: n for n, old in enumerate(keep)}
        order = tuple((new[i], new[j]) for i, j in self.order if i in new and j in new)
        return GoalGraph(tuple(self.relations[k] for k in keep), order, self.hints)

    @classmethod
    def from_dict(cls, data: dict, objects, containers, regions=(), fixtures=()) -> "GoalGraph":
        scene = Scene(frozenset(objects), frozenset(containers), frozenset(regions), frozenset(fixtures))
        problems: list[str] = []
        items = data.get("goal") if isinstance(data, dict) else None
        if not isinstance(items, list) or not items:
            raise GoalError(['expected {"goal": [ ...at least one relation... ]}'])
        extra = sorted(set(data) - _TOP_KEYS)
        if extra:
            problems.append(f"unknown top-level keys {extra}, allowed are {sorted(_TOP_KEYS)}")
        if data.get("version", 1) not in (1, 2):
            problems.append(f"unknown version {data.get('version')!r}, use 1 or 2")
        relations: list[Relation] = []
        index_of: dict = {}        # original item index -> index in `relations` (exact repeats are merged)
        target_of: dict = {}
        for i, item in enumerate(items):
            spec = REGISTRY.get(item.get("rel")) if isinstance(item, dict) else None
            if not isinstance(item, dict) or "rel" not in item:
                problems.append(f'item {i}: needs "rel" and exactly the keys of its relation, e.g. "rel", "obj", "to"')
                continue
            if spec is None:
                problems.append(f"item {i}: unknown relation {item['rel']!r}, use one of {list(SUPPORTED_RELATIONS)}")
                continue
            if set(item) != {"rel", *spec.keys}:
                problems.append(f'item {i}: {spec.name!r} needs exactly the keys "rel", ' + ", ".join(f'"{k}"' for k in spec.keys))
                continue
            found = [f"item {i}: {p}" for p in spec.validate(item, scene)]
            problems += found
            r = spec.build(item) if not found else None
            if r is None:
                continue
            if r.rel in ("inside", "on"):    # one place per object and relation
                seen_to = target_of.setdefault(r.rel, {}).setdefault(r.obj, r.to)
                if seen_to != r.to:
                    problems.append(f"item {i}: {r.obj!r} cannot be {r.rel} both {seen_to!r} and {r.to!r}")
            if r not in relations:  # an exact repeat is harmless
                relations.append(r)
            index_of[i] = relations.index(r)
        order: list = []
        raw = data.get("order", [])
        if not isinstance(raw, list):
            problems.append('"order" must be a list of [i, j] pairs')
        else:
            for p in raw:
                ok = (isinstance(p, list) and len(p) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in p)
                      and all(0 <= x < len(items) for x in p) and p[0] != p[1])
                if not ok:
                    problems.append(f'order entry {p!r} must be [i, j] with two different item numbers between 0 and {len(items) - 1}')
                elif p[0] in index_of and p[1] in index_of:
                    pair = (index_of[p[0]], index_of[p[1]])
                    if pair[0] != pair[1] and pair not in order:
                        order.append(pair)
            if not problems and _has_cycle(len(relations), order):
                problems.append('"order" contains a cycle: nothing could go first')
        hints: list = []
        raw_h = data.get("hints", {})
        if not isinstance(raw_h, dict):
            problems.append('"hints" must be an object like {"orange": ["rolls"]}')
        else:
            for obj, tags in raw_h.items():
                if obj not in scene.objects:
                    problems.append(f"hints: unknown object {obj!r}, known objects are {sorted(scene.objects)}")
                elif not isinstance(tags, list) or not tags or any(x not in HINT_TAGS for x in tags):
                    problems.append(f"hints for {obj!r} must be a list of tags from {list(HINT_TAGS)}, got {tags!r}")
                else:
                    hints.append((obj, tuple(dict.fromkeys(tags))))
        if problems:
            raise GoalError(problems)
        return cls(tuple(relations), tuple(order), tuple(sorted(hints)))

    @classmethod
    def from_json(cls, text: str, objects, containers, regions=(), fixtures=()) -> "GoalGraph":
        """Parse LLM output: tolerates a ```json fence and chatter around the object."""
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise GoalError(["no JSON object found in the reply"])
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise GoalError([f"invalid JSON: {e}"]) from None
        return cls.from_dict(data, objects, containers, regions, fixtures)
