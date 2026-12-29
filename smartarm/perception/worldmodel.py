"""1.8: what the robot believes about the table and the containers, from the camera only.

`WorldModel` looks at the table (discovery + namer) and into each container (the points inside its walls that stand above its floor),
and remembers what the skills placed where. `PerceptionState` is the Executive's state provider on top of it:

    inside(X, C) is true when X is not seen on the table and either a cluster inside C carries the label X, or X was placed in C and
    C holds at least 60% of the pixels that its placed objects covered on the table (objects pile up and hide each other from above).

The container geometry (centre, floor and rim height, size) is the calibration of a fixture that never moves; nothing here reads an
object's pose, size or the simulator's contact state. `SimOracleNamer` is a stand-in for the OWLv2 namer in tests and offline runs.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .discovery import TableDiscovery, world_points

_EIGHT = np.ones((3, 3), bool)


class SimOracleNamer:
    """Names candidates from the simulator's masks (the label that overlaps most): right whenever a perfect namer would be. Same call
    signature as CandidateNamer; destination and touch come from the same LabelSet."""

    def __init__(self, world, labels, camera: str = "overhead", min_overlap: float = 0.3):
        self.world, self.labels, self.camera, self.min_overlap = world, labels, camera, min_overlap

    def __call__(self, frame, cands):
        masks = self.world.render_masks(self.camera)
        for c in cands:
            best, share = None, 0.0
            for n, m in masks.items():
                v = float((c.mask & m).sum() / max(c.mask.sum(), 1))
                if v > share:
                    best, share = n, v
            label = best if best is not None and share >= self.min_overlap else "unknown"
            c.label, c.label_score = label, share
            c.destination, c.touch = self.labels.destination(label), self.labels.touch(label)
        return cands


class WorldModel:
    def __init__(self, world, locator, look=None, camera: str = "overhead", min_content_px: int = 40, mass_share: float = 0.6,
                 content_margin: float = 0.010, lean: float = 0.010):
        """locator: a GenericLocator with a namer (its `scan()` labels the table). look: moves the arm out of the camera's view
        (ClassicalSkills.look); called before every new scan. mass_share: how much of the placed objects' area must still show."""
        self.world, self.locator, self.look, self.camera = world, locator, look, camera
        self.min_content_px, self.mass_share, self.content_margin, self.lean = min_content_px, mass_share, content_margin, lean
        self.placed: dict[str, tuple[str, float]] = {}      # object id -> (container, its footprint in pixels when it was on the table)
        self.area: dict[str, float] = {}
        self._snap = None
        self._snap_time = None
        self.scans = 0
        self.floor_px: dict[str, int] = {}
        # 2.2.1: where and how tall each object was seen standing alone on the table, and what was stacked on what
        self.top: dict[str, float] = {}
        self.xy: dict[str, np.ndarray] = {}
        self.stack: dict[str, str] = {}

    # ---- looking ------------------------------------------------------------------------
    def snapshot(self):
        """(frame, table candidates, {container: [candidates inside]}), cached while nothing moves."""
        t = self.world.data.time
        if self._snap is not None and t == self._snap_time:
            return self._snap
        if self.look is not None:
            self.look()
        frame, cands = self.locator.scan()
        self.scans += 1
        for c in cands:
            if c.label and c.label != "unknown":
                self.area[c.label] = float(c.mask.sum())
                if c.label not in self.stack and c.label not in self.stack.values():   # a merged stack is not one object's height
                    self.top[c.label], self.xy[c.label] = float(c.top_z), np.asarray(c.centroid[:2], float)
        contents = {name: self._contents(frame, name) for name in self.world.containers}
        self._snap, self._snap_time = (frame, cands, contents), self.world.data.time
        return self._snap

    def _contents(self, frame, container: str):
        w = self.world
        cx, cy = w.containers[container]["center"]
        c = w.containers[container]
        pos, rot = w.camera_pose(self.camera)
        P = world_points(frame, pos, rot)
        n, d = self.locator.last_plane
        h = P @ n + d
        valid = np.isfinite(P).all(axis=-1)
        dx, dy = np.where(valid, P[..., 0] - cx, 9.0), np.where(valid, P[..., 1] - cy, 9.0)
        m = self.content_margin
        if c["shape"] == "circle":
            frac = np.clip((h - c["floor_z"]) / (c["rim_z"] - c["floor_z"]), 0.0, 1.0)
            inside = np.hypot(dx, dy) < c["floor_radius"] + (c["inner_radius"] - c["floor_radius"]) * frac - m
        else:
            inside = (np.abs(dx) < c["inner_half"][0] - m) & (np.abs(dy) < c["inner_half"][1] - m)
        self.floor_px[container] = int((inside & valid).sum())
        mask = inside & valid & (h > c["floor_z"] + 0.008) & ~w.render_arm_mask(self.camera)
        mask = ndimage.binary_opening(mask, structure=_EIGHT)
        disc = TableDiscovery.from_world(w, self.camera, use_reference=False)
        cands = disc._clusters(mask, P, frame, self.min_content_px, {"depth"})
        namer = getattr(self.locator, "namer", None)
        return namer(frame, cands) if namer is not None and cands else cands

    # ---- beliefs ------------------------------------------------------------------------
    def _over(self, c, container: str) -> bool:
        """Is this table candidate's centre inside the container's rim footprint? (a piece that leans over the wall leaves
        pixels outside the fixture volume, which discovery reports as a table object.)"""
        k = self.world.containers[container]
        d = np.asarray(c.centroid[:2]) - np.asarray(k["center"])
        if k["shape"] == "circle":
            return bool(np.hypot(*d) < k["inner_radius"] + self.lean)
        return bool(abs(d[0]) < k["inner_half"][0] + self.lean and abs(d[1]) < k["inner_half"][1] + self.lean)

    def holds_inside(self, obj: str, container: str) -> tuple[bool, float]:
        _frame, table, contents = self.snapshot()
        mine = [c for c in table if c.label == obj]
        if any(not any(self._over(c, k) for k in self.world.containers) for c in mine):
            return False, 1.0                                     # it is on the table
        if any(self._over(c, container) for c in mine):
            return True, 0.8                                      # it sits over this container, leaning on the wall
        if any(c.label == obj for c in contents[container]):
            return True, 1.0                                      # seen in the container
        mem = self.placed.get(obj)
        if mem is not None and mem[0] == container:
            need = self.mass_share * sum(a for cc, a in self.placed.values() if cc == container)
            have = float(sum(c.mask.sum() for c in contents[container]))
            return have >= need, 0.7
        return False, 1.0

    def note_area(self, obj: str, area_px: float) -> None:
        self.area[obj] = float(area_px)

    def confirm_placed(self, obj: str, container: str) -> bool:
        """After a release: remember it, look again, and say whether it is in the container."""
        self.placed[obj] = (container, self.area.get(obj, 300.0))
        self._snap = None
        ok, _ = self.holds_inside(obj, container)
        return ok          # the memory stays: a piece that rests on the rim may drop out of sight (fixture volume) and still be in it


    # ---- 2.2.1: on, in_region, aligned ------------------------------------------------------------------------------
    def _seen(self, obj: str):
        _frame, table, _contents = self.snapshot()
        return [c for c in table if c.label == obj]

    def holds_in_region(self, obj: str, region: str) -> tuple[bool, float]:
        x0, x1, y0, y1 = self.world.regions[region]
        mine = self._seen(obj)
        if not mine:
            return False, 0.5                                      # not on the table: in a container, held, or not found
        return all(x0 <= c.centroid[0] <= x1 and y0 <= c.centroid[1] <= y1 for c in mine), 0.9

    def holds_at(self, obj: str, xy, tol: float = 0.015) -> tuple[bool, float]:
        mine = self._seen(obj)
        if not mine:
            return False, 0.5
        return bool(min(np.linalg.norm(c.centroid[:2] - np.asarray(xy)) for c in mine) < tol), 0.9

    def holds_aligned(self, objs, axis: str) -> tuple[bool, float]:
        from ..core.relations import aligned_ok
        pts = []
        for o in objs:
            mine = self._seen(o)
            if not mine:
                return False, 0.5
            pts.append(mine[0].centroid[:2])
        return aligned_ok(pts, axis), 0.9

    def _chain(self, obj: str) -> list:
        chain = [obj]
        while chain[-1] in self.stack and self.stack[chain[-1]] != "table":
            chain.append(self.stack[chain[-1]])
        return chain                                               # obj, what it sits on, ... down to the base

    def holds_on(self, obj: str, below: str) -> tuple[bool, float]:
        self.snapshot()                                            # every look also records how tall each object stands alone
        if below == "table":
            return (obj not in self.stack and bool(self._seen(obj))), 0.8
        if self.stack.get(obj) != below:
            return False, 0.8                                      # nothing was ever stacked there
        chain = self._chain(obj)
        base = chain[-1]
        need = sum(self.top.get(o, 0.0) for o in chain)            # height the stack must reach
        if base not in self.xy or need <= 0:
            return False, 0.3
        _frame, table, _contents = self.snapshot()
        near = [c for c in table if np.linalg.norm(c.centroid[:2] - self.xy[base]) < 0.03]
        return any(c.top_z >= need - 0.012 for c in near), 0.8

    def confirm_on(self, obj: str, below: str) -> bool:
        """After a release onto `below`: remember the stack, look again, and say whether it stands at the right height."""
        if below == "table":
            self.stack.pop(obj, None)
        else:
            self.stack[obj] = below
        self._snap = None
        return self.holds_on(obj, below)[0]


class PerceptionState:
    """Executive state provider from the camera (see WorldModel). `inside` is checked; the other relations report (False, 0) until their camera checks exist."""

    def __init__(self, model: WorldModel):
        self.model = model

    def holds(self, relation) -> tuple[bool, float]:
        from ..core.relations import check_camera
        return check_camera(relation, self.model)

    def where(self, name: str) -> str:
        _, table, contents = self.model.snapshot()
        if any(c.label == name for c in table):
            return "on the table"
        return next((f"in the {k}" for k, cs in contents.items() if any(c.label == name for c in cs) or self.model.placed.get(name, ("",))[0] == k), "not seen")

    def snapshot(self) -> dict:
        """name -> (where, position) of what lies on the table, for the check on what a step did to the other things (core/watch.py). Only where looking
        never moves the arm (`free_look`): elsewhere a look after a pick would send it home with open fingers."""
        if not getattr(self.model, "free_look", False):
            return {}
        _, table, _ = self.model.snapshot()
        return {c.label: ("on the table", (*(float(v) for v in c.centroid[:2]), 0.0)) for c in table if c.label and c.label != "unknown"}
