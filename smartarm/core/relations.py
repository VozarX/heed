"""The relation registry: everything the system knows about one kind of goal relation, in one place.

Each relation says which arguments it takes, how to validate them against the scene, which skills achieve it,
and how to check it is true (from the simulator now, from the camera later). The goal graph, the Executive and
the state providers all go through this table, so adding a relation means adding one entry here.

    inside(obj, to=container)      on(obj, to=object|"table")     in_region(obj, to=region)
    aligned(objs, axis)            state(obj, value)              poured_into(obj, to=container)

`stacked(a, b, c)` is not a relation of its own: it is on(a, b) + on(b, c) with an `order`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

FIXED_OBJECT_TARGET = "table"   # `on(x, "table")` means: resting on the table, not in a container or on another object


@dataclass(frozen=True)
class Relation:
    """One thing that should be true at the end. Unused fields stay empty (inside uses obj and to; aligned uses objs and axis)."""
    rel: str
    obj: str = ""
    to: str = ""
    objs: tuple = ()
    axis: str = ""
    value: str = ""

    def key(self) -> str:
        spec = REGISTRY.get(self.rel)
        return spec.key(self) if spec else f"{self.rel}({self.obj}, {self.to})"

    def to_item(self) -> dict:
        spec = REGISTRY[self.rel]
        item = {"rel": self.rel}
        for k in spec.keys:
            v = getattr(self, k)
            item[k] = list(v) if isinstance(v, tuple) else v
        return item


@dataclass(frozen=True)
class Scene:
    """What a goal may refer to. `regions` and `fixtures` (drawers, lids: things with a state) are optional."""
    objects: frozenset
    containers: frozenset
    regions: frozenset = frozenset()
    fixtures: frozenset = frozenset()


@dataclass(frozen=True)
class RelationSpec:
    name: str
    keys: tuple                      # the argument keys an item must have, besides "rel"
    skills: tuple                    # skill names the Executive needs to achieve it
    phase: int                       # the project phase in which the skills exist (1 = now)
    doc: str                         # one line for the planner prompt (docs/goal_schema.md)
    validate: Callable               # (item, scene) -> list of problem strings, without the "item i:" prefix
    decompose: Callable              # (Relation) -> [(skill, args), ...]
    truth: Callable                  # (Relation, world) -> (holds, confidence); confidence 0 = cannot tell
    camera: Callable                 # (Relation, WorldModel) -> (holds, confidence)
    key: Callable = None             # (Relation) -> readable id

    def build(self, item: dict) -> Relation:
        kw = {k: (tuple(item[k]) if k == "objs" else item[k]) for k in self.keys}
        return Relation(self.name, **kw)


# ---- checks (ground truth) -------------------------------------------------------------
def _poses(world):
    return world.object_poses()


def _half_height(world, name: str) -> float:
    o = world.object_cfg[name]
    return o["size"][2] if o["kind"] in ("box", "compound") else o["size"][0]


def _in_any_container(world, name: str) -> bool:
    return any(world.is_in_container(name, c) for c in world.containers)


def truth_inside(rel: Relation, world):
    return world.is_in_container(rel.obj, rel.to), 1.0


def truth_on(rel: Relation, world):
    poses = _poses(world)
    p = poses[rel.obj].position
    bottom = p[2] - world.object_cfg[rel.obj]["_rest_z"]          # height of the object's underside when upright
    if rel.to == FIXED_OBJECT_TARGET:
        return bool(p[2] > 0 and bottom < 0.008 and not _in_any_container(world, rel.obj)), 1.0      # below 0 it fell off the table; tipped over it is still on it
    q = poses[rel.to].position
    top = q[2] + _half_height(world, rel.to)
    near = np.hypot(*(p[:2] - q[:2])) < 0.9 * world.object_cfg[rel.to]["_extent"]
    return bool(near and abs(bottom - top) < 0.01), 1.0


def truth_in_region(rel: Relation, world):
    x0, x1, y0, y1 = world.regions[rel.to]
    p = _poses(world)[rel.obj].position
    inside = x0 <= p[0] <= x1 and y0 <= p[1] <= y1
    low = p[2] > 0 and p[2] - world.object_cfg[rel.obj]["_rest_z"] < 0.01
    return bool(inside and low and not _in_any_container(world, rel.obj)), 1.0


def aligned_ok(points: list, axis: str, tol: float = 0.01) -> bool:
    """points = xy of each object in the listed order. They lie within `tol` of one line parallel to `axis` and run in
    increasing order along it."""
    i, j = (0, 1) if axis == "x" else (1, 0)           # i = along the line, j = across it
    along = [p[i] for p in points]
    across = [p[j] for p in points]
    mean = sum(across) / len(across)
    return max(abs(a - mean) for a in across) <= tol and all(b > a for a, b in zip(along, along[1:]))


def truth_aligned(rel: Relation, world):
    poses = _poses(world)
    return aligned_ok([poses[o].position[:2] for o in rel.objs], rel.axis), 1.0


def truth_unknown(rel: Relation, world):
    """No simulator check yet (drawers and pouring arrive with the Phase 3 skills): cannot tell, never true."""
    return False, 0.0


def camera_inside(rel: Relation, model):
    return model.holds_inside(rel.obj, rel.to)


def camera_on(rel: Relation, model):
    return model.holds_on(rel.obj, rel.to)


def camera_in_region(rel: Relation, model):
    return model.holds_in_region(rel.obj, rel.to)


def camera_aligned(rel: Relation, model):
    return model.holds_aligned(rel.objs, rel.axis)


def camera_unknown(rel: Relation, model):
    """No camera check yet for this relation (they arrive with the skills that need them, rows 2.2.1 and 4.2)."""
    return False, 0.0


# ---- validation ------------------------------------------------------------------------
def _known(name, kind, allowed, i_label="") -> list:
    return [] if name in allowed else [f"unknown {kind} {name!r}, known {kind}s are {sorted(allowed)}"]


def _v_inside(item, scene):
    return _known(item["obj"], "object", scene.objects) + _known(item["to"], "container", scene.containers)


def _v_on(item, scene):
    probs = _known(item["obj"], "object", scene.objects)
    targets = set(scene.objects) | {FIXED_OBJECT_TARGET}
    if item["to"] not in targets:
        probs.append(f"'on' target {item['to']!r} is not an object or {FIXED_OBJECT_TARGET!r}, use one of {sorted(targets)}")
    elif item["to"] == item["obj"]:
        probs.append(f"{item['obj']!r} cannot be on itself")
    return probs


def _v_in_region(item, scene):
    probs = _known(item["obj"], "object", scene.objects)
    if not scene.regions:
        probs.append("this scene defines no regions")
    else:
        probs += _known(item["to"], "region", scene.regions)
    return probs


def _v_aligned(item, scene):
    objs, axis = item["objs"], item["axis"]
    probs = []
    if not isinstance(objs, list) or len(objs) < 2 or not all(isinstance(o, str) for o in objs):
        probs.append('"objs" must be a list of at least 2 object names')
    else:
        probs += [p for o in objs for p in _known(o, "object", scene.objects)]
        if len(set(objs)) != len(objs):
            probs.append('"objs" repeats an object')
    if axis not in ("x", "y"):
        probs.append(f'axis {axis!r} must be "x" or "y"')
    return probs


def _v_state(item, scene):
    probs = _known(item["obj"], "fixture", scene.fixtures) if scene.fixtures else ["this scene has nothing with an open/closed state"]
    if item["value"] not in ("open", "closed"):
        probs.append(f'value {item["value"]!r} must be "open" or "closed"')
    return probs


def _v_poured(item, scene):
    return _known(item["obj"], "object", scene.objects) + _known(item["to"], "container", scene.containers)


# ---- decomposition ---------------------------------------------------------------------
def _d_inside(r):
    return [("pick", {"object": r.obj}), ("place", {"container": r.to})]


def _d_on(r):
    return [("pick", {"object": r.obj}), ("place_on", {"target": r.to})]


def _d_in_region(r):
    return [("pick", {"object": r.obj}), ("place_at", {"region": r.to})]


def _d_aligned(r):
    steps = []
    for k, o in enumerate(r.objs):
        steps += [("pick", {"object": o}), ("place_at", {"align": {"axis": r.axis, "index": k, "objs": list(r.objs)}})]
    return steps


def _d_state(r):
    return [("pull" if r.value == "open" else "push", {"object": r.obj})]


def _d_poured(r):
    return [("pour", {"source": r.obj, "container": r.to})]


def _pair_key(r):  # inside(apple, bowl)
    return f"{r.rel}({r.obj}, {r.to})"


REGISTRY: dict = {}


def _register(spec: RelationSpec) -> None:
    REGISTRY[spec.name] = spec


_register(RelationSpec("inside", ("obj", "to"), ("pick", "place"), 1,
                       "obj ends up inside a container (to = bowl or bin)",
                       _v_inside, _d_inside, truth_inside, camera_inside, _pair_key))
_register(RelationSpec("on", ("obj", "to"), ("pick", "place_on"), 2,
                       'obj rests on top of another object, or on the "table" (to = object name or "table")',
                       _v_on, _d_on, truth_on, camera_on, _pair_key))
_register(RelationSpec("in_region", ("obj", "to"), ("pick", "place_at"), 2,
                       "obj's centre lies in a named table region (to = region name)",
                       _v_in_region, _d_in_region, truth_in_region, camera_in_region, _pair_key))
_register(RelationSpec("aligned", ("objs", "axis"), ("pick", "place_at"), 2,
                       'objs sit on one line parallel to axis ("x" or "y"), in the listed order, increasing along the axis',
                       _v_aligned, _d_aligned, truth_aligned, camera_aligned,
                       lambda r: f"aligned({', '.join(r.objs)}; {r.axis})"))
_register(RelationSpec("state", ("obj", "value"), ("pull", "push"), 3,
                       'a drawer or lid is "open" or "closed" (obj = the fixture)',
                       _v_state, _d_state, truth_unknown, camera_unknown,
                       lambda r: f"state({r.obj}, {r.value})"))
_register(RelationSpec("poured_into", ("obj", "to"), ("pour",), 3,
                       "the contents of obj (a cup) end up in a container (to = bowl or bin)",
                       _v_poured, _d_poured, truth_unknown, camera_unknown, _pair_key))

RELATIONS = tuple(REGISTRY)


def decompose(relation: Relation, flat=()) -> list:
    """Skill calls for a relation. `flat` names objects too thin to grasp (a card): they are pushed into a region instead of picked."""
    spec = REGISTRY.get(relation.rel)
    if spec is None:
        raise ValueError(f"cannot decompose {relation.key()}")
    if relation.rel == "in_region" and relation.obj in flat:
        return [("push_to", {"object": relation.obj, "region": relation.to})]
    return spec.decompose(relation)


def check_truth(relation: Relation, world) -> tuple:
    spec = REGISTRY.get(relation.rel)
    if spec is None:
        raise ValueError(f"unsupported relation {relation.rel!r}")
    return spec.truth(relation, world)


def check_camera(relation: Relation, model) -> tuple:
    spec = REGISTRY.get(relation.rel)
    if spec is None:
        raise ValueError(f"unsupported relation {relation.rel!r}")
    return spec.camera(relation, model)


def prompt_text() -> str:
    """The relation list for the planner prompt; docs/goal_schema.md is written from the same table."""
    lines = []
    for s in REGISTRY.values():
        args = ", ".join(f'"{k}"' for k in s.keys)
        lines.append(f'- "{s.name}" ({args}): {s.doc}' + ("" if s.phase <= 2 else f" [no skill for this yet: the arm cannot do it, say so; skills arrive in phase {s.phase}]"))
    return "\n".join(lines)
