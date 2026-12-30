"""1.8: what the robot believes about the table and the containers, from the camera only.

`WorldModel` looks at the table (discovery + namer) and into each container (the points inside its walls that stand above its floor),
and remembers what the skills placed where. `PerceptionState` is the Executive's state provider on top of it:

    inside(X, C) is true when X is not seen on the table and either a cluster inside C carries the label X, or X was placed in C and
    C holds at least 60% of the pixels that its placed objects covered on the table (objects pile up and hide each other from above).

The container geometry (centre, floor and rim height, size) is the calibration of a fixture that never moves; nothing here reads an
object's pose, size or the simulator's contact state. `SimOracleNamer` is a stand-in for the OWLv2 namer in tests and offline runs.
"""
from __future__ import annotations

from dataclasses import replace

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
        self.level: dict[str, np.ndarray] = {}      # container -> height above the table at every pixel inside it (nan elsewhere), in the last look
        self.at: dict[str, np.ndarray] = {}         # container -> (x, y) of every pixel, for `level`
        self.believed: dict[str, str] | None = None  # object -> the container it was put in, until the camera shows otherwise (None: go by each picture alone)
        self.new_eyes = False                       # a new command: a person may have emptied a container meanwhile
        self.spot: dict[str, np.ndarray] = {}       # object in a container -> (x, y) where it was last seen there, or let go
        self.seq: dict[str, int] = {}               # object in a container -> when it went in (what came later may lie on top)
        self.dropped: np.ndarray | None = None      # where the hand let go the last time
        self.filled: dict[str, tuple] = {}          # placed object -> (container, how full it was then)
        self.rise: dict[str, tuple] = {}            # placed object -> (container, pixels that rose when it went in, their height before)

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
        full = {k: self._volume(k) for k in self.level} if self.new_eyes and self.believed else {}
        contents = {name: self._contents(frame, name) for name in self.world.containers}
        if self.believed is not None:
            self._remember(cands, contents, full)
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
        self.at[container] = np.stack([np.where(valid, P[..., 0], 9.0), np.where(valid, P[..., 1], 9.0)], axis=-1)
        self.level[container] = np.where(inside & valid & ~w.render_arm_mask(self.camera), h, np.nan)
        mask = inside & valid & (h > c["floor_z"] + 0.008) & ~w.render_arm_mask(self.camera)
        mask = ndimage.binary_opening(mask, structure=_EIGHT)
        disc = TableDiscovery.from_world(w, self.camera, use_reference=False)
        cands = disc._clusters(mask, P, frame, self.min_content_px, {"depth"})
        namer = getattr(self.locator, "namer", None)
        return namer(frame, cands) if namer is not None and cands else cands

    # ---- beliefs ------------------------------------------------------------------------
    def _remember(self, table, contents: dict, full: dict) -> None:
        """What was put into a container stays there until there is proof of the opposite: it is seen on the table, the arm takes it out (`taken`), or, at a new
        command, the container has become much emptier (Dec 30: things at the bottom of the bin were forgotten as soon as something covered them)."""
        for c in table:
            if c.label and c.label != "unknown":
                box = self.locator.container_of(c)
                if box:
                    self.believed[c.label] = box
                else:
                    self.believed.pop(c.label, None)
        seen = {c.label for cs in contents.values() for c in cs}
        for box, was in full.items():
            if was > 0 and self._volume(box) < 0.6 * was:
                for o in [o for o, k in self.believed.items() if k == box and o not in seen and self._bare(o, box)]:
                    del self.believed[o]
        for box, cs in contents.items():
            for c in cs:
                if c.label and self.believed.get(c.label) == box:
                    self.spot[c.label] = np.asarray(c.centroid[:2], float)
        if self.new_eyes or self.scans <= 1:                     # during a command only the arm puts things into containers
            for box, cs in contents.items():
                for c in cs:
                    if c.label and c.label != "unknown":
                        self.believed.setdefault(c.label, box)
                        self.spot.setdefault(c.label, np.asarray(c.centroid[:2], float))
        self.new_eyes = False

    def _bare(self, obj: str, container: str) -> bool:
        """Is there nothing where the thing was put? (The fill of a container alone is too unsure with a real camera's noise: Dec 30, it halved with nothing taken out.)"""
        spot, at = getattr(self, "spot", {}).get(obj), getattr(self, "at", {}).get(container)
        if spot is None or at is None:
            return True
        h = self.level[container][np.hypot(at[..., 0] - spot[0], at[..., 1] - spot[1]) < 0.022]
        h = h[np.isfinite(h)]
        return len(h) < 5 or float(np.mean(h > self.world.containers[container]["floor_z"] + 0.008)) < 0.2

    def taken(self, obj: str) -> None:
        """The arm holds it: it is in no container."""
        if self.believed is not None:
            self.believed.pop(obj, None)

    # ---- finding a thing inside a container again ------------------------------------------------------------------------
    def _colour(self, frame, c, obj: str) -> float:
        k = getattr(self.locator, "known", {}).get(obj)
        return 1.0 if k is None else float(np.abs(frame.rgb[c.mask].mean(0) / 255.0 - k.colour).max())

    def find_in(self, obj: str, container: str):
        """The cluster in the container that is this object, or None (it lies under something, or nobody can make it out). By its name, else by colour, and
        the nearer to where it was put the better."""
        frame, _table, contents = self.snapshot()
        spot = self.spot.get(obj)
        far = lambda c: 0.0 if spot is None else float(np.linalg.norm(c.centroid[:2] - spot))
        named = [c for c in contents[container] if c.label == obj]
        if named:
            return min(named, key=far)
        others = {o for o, k in (self.believed or {}).items() if k == container and o != obj}
        like = [(self._colour(frame, c, obj), far(c), i, c) for i, c in enumerate(contents[container]) if c.label not in others]
        like = [v for v in like if v[0] < 0.12 or v[0] < 0.25 and v[1] < 0.035]
        return min(like, key=lambda v: v[0] + 2 * v[1])[3] if like else None

    def cover_of(self, obj: str, container: str, tried=()):
        """(cluster, name) of what lies over the place where the object was put: the highest thing there. None: nothing is there."""
        _frame, _table, contents = self.snapshot()
        spot = self.spot.get(obj, np.asarray(self.world.containers[container]["center"], float))
        reach = 0.035 + float(getattr(self.locator, "size", lambda _n: {"_extent": 0.03})(obj)["_extent"])
        over = [c for c in contents[container] if np.linalg.norm(c.points[:, :2] - spot, axis=1).min() < reach]
        over = [c for c in over if not any(np.linalg.norm(c.centroid[:2] - p) < 0.02 for p in tried)]
        if not over:
            return None
        c = max(over, key=lambda c: c.top_z)
        name = c.label if c.label and c.label != "unknown" else None
        if name is None:                                        # no name from the picture: the thing that went in there after this one
            later = [o for o, k in (self.believed or {}).items() if k == container and o != obj and self.seq.get(o, 0) >= self.seq.get(obj, 0)]
            name = min(later, key=lambda o: float(np.linalg.norm(c.centroid[:2] - self.spot.get(o, spot))), default=None)
        return c, name or "covering_thing"

    def inside_estimate(self, obj: str):
        """Where to reach for a thing that is in a container: as it is seen there, else where it was put. None: it is not in one."""
        from .locator import ObjectEstimate, estimate_from_candidate
        box = (self.believed or {}).get(obj)
        if box is None:
            return None
        c = self.find_in(obj, box)
        if c is not None:
            now, was = estimate_from_candidate(obj, c, self.locator.last_plane), getattr(self.locator, "as_seen", {}).get(obj)
            return now if was is None else replace(now, kind=was.kind, half_width=was.half_width, half_length=was.half_length, half_height=was.half_height, fill=was.fill)
        k = self.world.containers[box]
        size = self.locator.size(obj)
        xy = self.spot.get(obj, np.asarray(k["center"], float))
        return ObjectEstimate(obj, np.array([*xy, k["floor_z"] + size["_rest_z"]]), 0.0, "generic", size["_rest_z"], size["_rest_z"], 0.7 * size["_extent"], 0.7 * size["_extent"])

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
        if self.believed is not None:
            return self.believed.get(obj) == container, 0.9
        mine = [c for c in table if c.label == obj]
        if any(not any(self._over(c, k) for k in self.world.containers) for c in mine):
            return False, 1.0                                     # it is on the table
        if any(self._over(c, container) for c in mine):
            return True, 0.8                                      # it sits over this container, leaning on the wall
        if any(c.label == obj for c in contents[container]):
            return True, 1.0                                      # seen in the container
        if self._still_risen(obj, container) or self._still_filled(obj, container):
            return True, 0.8                                      # nobody can name it there (dark on dark, or half covered), but the container has filled up where it went in
        mem = self.placed.get(obj)
        if mem is not None and mem[0] == container:
            need = self.mass_share * sum(a for cc, a in self.placed.values() if cc == container)
            have = float(sum(c.mask.sum() for c in contents[container]))
            return have >= need, 0.7
        return False, 1.0

    def note_area(self, obj: str, area_px: float) -> None:
        self.area[obj] = float(area_px)

    def free_spot(self, container: str, radius: float, steps: int = 9) -> tuple[np.ndarray, float]:
        """Where in the container something of this radius would land lowest, and how far above the rim it would then stand (m; negative: below the rim).
        The centre, unless what lies there comes close to the rim. From the last look; Dec 29, 50 tables of practice objects dropped in: see docs/app_run_dec29.md."""
        c = self.world.containers[container]
        centre, h, at = np.asarray(c["center"], float), self.level.get(container), self.at.get(container)
        r = max(0.7 * radius, 0.012)

        def height(xy) -> float:
            u = h[(np.hypot(at[..., 0] - xy[0], at[..., 1] - xy[1]) < r) & np.isfinite(h)]
            return float(np.percentile(u, 90)) - c["rim_z"] if len(u) >= 5 else np.inf
        if h is None:
            return centre, -c["rim_z"]
        here = height(centre)
        if here < -0.010 or not np.isfinite(here):
            return centre, min(here, 0.0)
        lim = np.full(2, max(c["inner_radius"] - r, 0.0)) if c["shape"] == "circle" else np.maximum(np.asarray(c["inner_half"], float) - r, 0.0)
        best = (round(here / 0.005), 0.0, here, 0)
        spots = [centre]
        for dx in np.linspace(-1, 1, steps):
            for dy in np.linspace(-1, 1, steps):
                if c["shape"] == "circle" and dx * dx + dy * dy > 1.0:
                    continue
                spots.append(centre + np.array([dx, dy]) * lim)
                v = height(spots[-1])
                if np.isfinite(v):
                    best = min(best, (round(v / 0.005), float(np.hypot(dx, dy)), v, len(spots) - 1))
        return spots[best[3]], best[2]

    def _volume(self, container: str) -> float:
        h = self.level[container] - self.world.containers[container]["floor_z"] - 0.008
        return float(np.nansum(np.maximum(h, 0.0)))

    def _still_filled(self, obj: str, container: str) -> bool:
        """It was seen to go in, it is nowhere on the table, and the container holds no less than then: it lies under what came later."""
        was = self.filled.get(obj)
        return was is not None and was[0] == container and self._volume(container) >= 0.7 * was[1]

    def _still_risen(self, obj: str, container: str) -> bool:
        was = self.rise.get(obj)
        if was is None or was[0] != container:
            return False
        now = self.level[container][was[1]] - was[2]
        return bool(np.isfinite(now).sum() > 0.3 * len(now) and np.nanmean(now > 0.006) >= 0.5)

    def _note_rise(self, obj: str, container: str, before) -> None:
        """Did the container fill up when this went in? At least 0.4 of the object's own picture must be 8 mm higher than before."""
        self.rise.pop(obj, None)
        if before is None:
            return
        up = ndimage.binary_opening(np.nan_to_num(self.level[container] - before, nan=0.0) > 0.008, structure=np.ones((2, 2), bool))
        if up.sum() >= max(20, 0.4 * self.area.get(obj, 300.0)):
            self.rise[obj] = (container, up, before[up])

    def confirm_placed(self, obj: str, container: str) -> bool:
        """After a release: remember it, look again, and say whether it is in the container."""
        self.placed[obj] = (container, self.area.get(obj, 300.0))
        before = self.level.get(container)
        self._snap = None
        if self.believed is not None:                            # let go over the opening and seen nowhere else: it is inside, also when nobody can make it out there
            self.believed[obj] = container
            self.seq[obj] = 1 + max(self.seq.values(), default=0)
            if self.dropped is not None:
                self.spot[obj], self.dropped = np.asarray(self.dropped, float), None
            self.snapshot()
            return self.believed.get(obj) == container
        self.snapshot()
        self._note_rise(obj, container, before)
        self.filled.pop(obj, None)
        ok, _ = self.holds_inside(obj, container)
        if ok:
            self.filled[obj] = (container, self._volume(container))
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
        if self.model.believed and name in self.model.believed:
            return f"in the {self.model.believed[name]}"
        if any(c.label == name for c in table):
            return "on the table"
        return next((f"in the {k}" for k, cs in contents.items() if any(c.label == name for c in cs) or self.model.placed.get(name, ("",))[0] == k), "not seen")

    def snapshot(self) -> dict:
        """name -> (where, position) of what lies on the table, for the check on what a step did to the other things (core/watch.py). Only where looking
        never moves the arm (`free_look`): elsewhere a look after a pick would send it home with open fingers."""
        if not getattr(self.model, "free_look", False):
            return {}
        _, table, _ = self.model.snapshot()
        put = self.model.believed or {}
        return {c.label: ("on the table", (*(float(v) for v in c.centroid[:2]), 0.0)) for c in table if c.label and c.label != "unknown" and c.label not in put}
