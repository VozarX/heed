"""The goal graph: what should be true at the end, never where things are.

The LLM planner (or, later, a demonstration video) produces one of these. The Executive
works out the moves, so the same goal works on any layout.

    {"goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}, ...]}
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

SUPPORTED_RELATIONS = ("inside",)


class GoalError(ValueError):
    """The goal is malformed. `.problems` lists every issue, so an LLM can be told all of them at once."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


@dataclass(frozen=True)
class Relation:
    rel: str
    obj: str
    to: str

    def key(self) -> str:
        return f"{self.rel}({self.obj}, {self.to})"


@dataclass(frozen=True)
class GoalGraph:
    relations: tuple[Relation, ...]

    def to_dict(self) -> dict:
        return {"goal": [{"rel": r.rel, "obj": r.obj, "to": r.to} for r in self.relations]}

    def without(self, relation: Relation) -> "GoalGraph":
        return GoalGraph(tuple(r for r in self.relations if r != relation))

    @classmethod
    def from_dict(cls, data: dict, objects: set[str], containers: set[str]) -> "GoalGraph":
        problems: list[str] = []
        items = data.get("goal") if isinstance(data, dict) else None
        if not isinstance(items, list) or not items:
            raise GoalError(['expected {"goal": [ ...at least one relation... ]}'])
        relations: list[Relation] = []
        target_of: dict[str, str] = {}
        for i, item in enumerate(items):
            if not isinstance(item, dict) or set(item) != {"rel", "obj", "to"}:
                problems.append(f'item {i}: needs exactly the keys "rel", "obj", "to"')
                continue
            rel, obj, to = item["rel"], item["obj"], item["to"]
            if rel not in SUPPORTED_RELATIONS:
                problems.append(f"item {i}: unknown relation {rel!r}, use one of {list(SUPPORTED_RELATIONS)}")
            if obj not in objects:
                problems.append(f"item {i}: unknown object {obj!r}, known objects are {sorted(objects)}")
            if to not in containers:
                problems.append(f"item {i}: unknown container {to!r}, known containers are {sorted(containers)}")
            if obj in target_of and target_of[obj] != to:
                problems.append(f"item {i}: {obj!r} cannot be inside both {target_of[obj]!r} and {to!r}")
            target_of.setdefault(obj, to)
            r = Relation(rel, obj, to)
            if r not in relations:  # an exact repeat is harmless
                relations.append(r)
        if problems:
            raise GoalError(problems)
        return cls(tuple(relations))

    @classmethod
    def from_json(cls, text: str, objects: set[str], containers: set[str]) -> "GoalGraph":
        """Parse LLM output: tolerates a ```json fence and chatter around the object."""
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise GoalError(["no JSON object found in the reply"])
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise GoalError([f"invalid JSON: {e}"]) from None
        return cls.from_dict(data, objects, containers)
