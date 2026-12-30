"""Row 2.3: what the planner is told about the table.

A `SceneDescription` is the names the planner may use (objects, containers, regions, fixtures) plus coarse positions in words, written
from what the robot perceives, not from the simulator's private list: `from_perception` reads the camera's labelled candidates and
what the camera sees inside each container; `from_truth` is the same thing from simulator poses, for tests and for the ground-truth mode.
Unnamed things are counted, never invented. Positions are only words (near/middle/far, left/centre/right of the arm) because the
planner writes goals, not coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def _where(xy, steps=(0.16, 0.30)) -> str:
    """steps: where "near" and "the middle" end, in metres from the arm's base (the defaults are the SO-101's)."""
    x, y = float(xy[0]), float(xy[1])
    depth = "near the arm" if x < steps[0] else ("in the middle" if x < steps[1] else "far from the arm")
    side = "left" if y > 0.04 else ("right" if y < -0.04 else "centre")
    return f"{depth}, {side}"


@dataclass(frozen=True)
class Thing:
    name: str
    xy: tuple | None = None
    inside: str | None = None      # container it is in, if any
    flat: bool = False             # pushed, not picked (card, notepad)


@dataclass
class SceneDescription:
    things: list = field(default_factory=list)
    containers: dict = field(default_factory=dict)     # name -> (x, y)
    regions: tuple = ()
    fixtures: tuple = ()           # things with an open/closed state (drawer, lid)
    lost: tuple = ()               # known things that are in no picture and in no container
    unknown: int = 0               # objects the camera sees but cannot name
    history: tuple = ()            # the last moves, as lines (perception/memory.py)
    old_places: dict = field(default_factory=dict)     # region name -> words: where a thing stood before it was moved
    steps: tuple = (0.16, 0.30)    # see _where

    @property
    def objects(self) -> set:
        return {t.name for t in self.things}

    def text(self) -> str:
        lines = []
        loose = [t for t in self.things if t.inside is None]
        lines.append("Objects on the table: " + ("; ".join(f"{t.name} ({_where(t.xy, self.steps)})" if t.xy is not None else t.name for t in loose) if loose else "none"))
        for c in self.containers:
            inside = [t.name for t in self.things if t.inside == c]
            where = f" ({_where(self.containers[c], self.steps)})" if self.containers[c] is not None else ""
            lines.append(f"Container {c}{where}: " + (", ".join(inside) if inside else "empty"))
        if regions := [r for r in self.regions if not r.startswith("where_")]:
            lines.append("Regions: " + ", ".join(regions))
        if self.old_places:
            lines.append("Places things stood before you moved them (each is a region for in_region): " + "; ".join(f"{r} ({w})" for r, w in self.old_places.items()))
        if self.history:
            lines.append("What has been moved so far, oldest first:\n" + "\n".join(f"  {h}" for h in self.history))
        if self.fixtures:
            lines.append("Things that open and close: " + ", ".join(self.fixtures))
        if self.lost:
            lines.append("Out of sight (they were seen before; HEED cannot find them now, so leave them out of the goal and say so): " + ", ".join(self.lost))
        if self.unknown:
            lines.append(f"Unnamed objects the camera sees but cannot identify: {self.unknown} (they cannot be used in a goal)")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"things": [vars(t) for t in self.things], "containers": self.containers, "regions": list(self.regions),
                "fixtures": list(self.fixtures), "unknown": self.unknown}

    # ---- builders ----------------------------------------------------------------------------------------------
    @classmethod
    def from_perception(cls, model, flat=(), fixtures=()) -> "SceneDescription":
        """From a WorldModel: its (cached) snapshot of the table and the contents of each container."""
        _frame, cands, contents = model.snapshot()
        w = model.world
        things, unknown, put = [], 0, dict(getattr(model, "believed", None) or {})
        for c in cands:
            if c.label in put:
                continue
            if c.label and c.label != "unknown":
                things.append(Thing(c.label, tuple(float(v) for v in c.centroid[:2]), None, c.label in flat))
            else:
                unknown += 1
        for container, cs in contents.items():
            things += [Thing(o, None, container, o in flat) for o, k in put.items() if k == container]
            for c in cs:
                if c.label in put:
                    continue
                if c.label and c.label != "unknown":
                    things.append(Thing(c.label, None, container, c.label in flat))
                elif container not in put.values():       # else: most likely what was put there, seen from above
                    unknown += 1
        named = {t.name for t in things}
        lost = tuple(k for k in getattr(model.locator, "known", {}) if k not in named) if getattr(model, "believed", None) is not None else ()
        return cls(things, {k: tuple(float(v) for v in c["center"]) for k, c in w.containers.items()}, tuple(w.regions), tuple(fixtures), lost, unknown)

    @classmethod
    def from_truth(cls, world, names=None, flat=(), fixtures=(), extra=()) -> "SceneDescription":
        """From simulator poses. `names`: the objects that are on the table (the others are parked out of sight); `extra`: pretend objects (a cup)
        the planner may ask for although the scene has none."""
        things = []
        for n, p in world.object_poses().items():
            if (names is not None and n not in names) or p.position[2] < 0.0:
                continue
            inside = next((c for c in world.containers if world.is_in_container(n, c)), None)
            things.append(Thing(n, None if inside else tuple(float(v) for v in p.position[:2]), inside, n in flat))
        things += [Thing(n) for n in extra]
        return cls(things, {k: tuple(float(v) for v in c["center"]) for k, c in world.containers.items()}, tuple(world.regions), tuple(fixtures))
