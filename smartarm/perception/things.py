"""HEED's memory of the things on the table: DeepSeek names them, SAM 2 traces them, and this keeps ONE name for each thing from look to look.

The vision model may call the same apple "red apple" now and "apple" after the next look. The planner, the goal and the skills need one fixed name (`red_apple`), so
every look is compared with what was there before: by place, colour, size and words. A thing that matches nothing gets a new name; two of a kind become `pen` and `pen_2`.

    sight = Sight(world, eyes, real_depth=...)          # a GenericLocator: locate(name), scan(), _discover()
    sight.watch(arm)                                    # looks again only after the arm has been away from home
    skills = ClassicalSkills(arm, plan_locate=sight, scanner=sight, perception_only=True); skills.things = sight

Nothing in here asks the simulator what or where an object is. The skills ask `size(name)` for what used to come from the simulator's list of objects.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .locator import GenericLocator, Target, estimate_from_candidate

RESERVED = {"table", "floor", "arm", "gripper", "trash"}


def words(text: str) -> set[str]:
    one = lambda w: w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w  # noqa: E731
    return {one(w) for w in re.findall(r"[a-z]+", str(text).lower())} - {"a", "the", "of", "with", "and", "small", "large", "big", "object", "toy"}


def alike(a: str, b: str) -> float:
    """0..1: how much two names have in common."""
    x, y = words(a), words(b)
    return len(x & y) / min(len(x), len(y)) if x and y else 0.0


@dataclass
class Known:
    id: str
    said: str                    # what the vision model called it first
    xy: np.ndarray
    colour: np.ndarray           # mean, 0..1
    extent: float                # radius of its footprint (m)
    rest_z: float                # height of its middle when it lies on the table (m)
    seen: bool = True            # on the table in the last look
    also: set = field(default_factory=set)       # other names the model gave it


class Sight(GenericLocator):
    _allowed = None              # {(outline, thing): may it be that one?} during a look, by where it lies (`_allow`)
    hidden = None                # (name) -> estimate of a thing that is in a container and so not on the table, or None

    def __init__(self, world, eyes, real_depth=None, reserved=(), camera: str = "overhead", on_look=None):
        super().__init__(world, camera=camera, outliner=eyes, real_depth=real_depth, use_reference=False, by_label=True)
        self.eyes, self.reserved, self.on_look = eyes, RESERVED | set(world.containers) | set(world.regions) | set(reserved), on_look
        self.known: dict[str, Known] = {}
        self.namer = self._name_contents          # WorldModel names what it finds inside the containers with this
        self.stale, self.clear, self.looks = True, (lambda: True), 0
        self._last = None
        self.handled, self.gripping = None, (lambda: False)      # what the arm last reached for, and whether the fingers are kept apart by something now
        self.believed: dict[str, str] = {}                       # thing -> the container it was put in (shared with WorldModel)
        self.as_seen: dict = {}                                  # thing -> its shape when it last stood on the table: in a container it is measured badly

        self.closed = False                                      # True during a command: nothing new can come to the table, so what looks new is something known

    # ---- when to look -------------------------------------------------------------------------------------------------
    def watch(self, arm, home=None) -> None:
        """Look again only after something can have changed: the arm has been away from home, or the fingers have moved."""
        home = np.asarray(arm.cfg["arm"]["home"] if home is None else home, float)[:-1]
        away = lambda q: np.abs(np.asarray(q, float)[: len(home)] - home).max() > 0.05  # noqa: E731
        self.clear = lambda: not away(arm.get_joint_targets())
        move, path, grip = arm.move_to_joints, arm.follow_path, arm.set_gripper

        def move_to_joints(q, *a, **k):
            self.stale |= bool(away(q))
            return move(q, *a, **k)

        def follow_path(qs, *a, **k):
            self.stale |= any(away(q) for q in qs)
            return path(qs, *a, **k)

        def set_gripper(value, *a, **k):
            was = float(arm.get_joint_targets()[-1])
            r = grip(value, *a, **k)
            self.stale |= abs(float(arm.get_joint_targets()[-1]) - was) > 0.02
            return r
        arm.move_to_joints, arm.follow_path, arm.set_gripper = move_to_joints, follow_path, set_gripper

    def look_again(self) -> None:
        """Somebody may have changed the table (a new command): the next question is answered with a fresh look."""
        self.stale, self.closed, self.handled = True, False, None

    def forget(self) -> None:
        """A new table: no thing on it is known."""
        self.known.clear()
        self.as_seen.clear()
        self.believed.clear()
        self.stale, self._last, self.closed, self.handled = True, None, False, None

    # ---- looking ------------------------------------------------------------------------------------------------------
    def _discover(self, quick: bool = False):
        if quick:                                          # heights only, after a grasp: what is known about the things stays as it is
            kept = self.last_candidates, self.last_frame
            try:
                return super()._discover(True)
            finally:
                self.last_candidates, self.last_frame = kept
        if self._last is not None and (not self.stale or not self.clear()):      # nothing has changed, or the arm is in the picture: go by the last look
            return self._last
        frame, cands, disc = self._last = super()._discover(False)
        self.stale = False
        self.looks += 1
        self._name(frame, cands, disc)
        cands[:] = [c for c in cands if c.label != "unknown" or not (self._in_container(c.centroid) or self.container_of(c))]       # a rim, or what leans on it: WorldModel looks into the containers itself
        if self.on_look is not None:
            self.on_look(self)
        return self._last

    def _in_container(self, xy) -> bool:
        for k in self.world.containers.values():
            d = np.abs(np.asarray(xy[:2], float) - np.asarray(k["center"], float))
            if np.hypot(*d) < k["inner_radius"] + 0.03 if k["shape"] == "circle" else bool((d < np.asarray(k["inner_half"]) + 0.03).all()):
                return True
        return False

    def container_of(self, c, share: float = 0.35) -> str | None:
        """The container this outline lies in, or leans on: at least a third of it is above the opening."""
        P = np.asarray(c.points, float)[:, :2] if getattr(c, "points", None) is not None and len(c.points) else np.atleast_2d(np.asarray(c.centroid, float)[:2])
        for name, k in self.world.containers.items():
            d = np.abs(P - np.asarray(k["center"], float))
            if float((np.hypot(*d.T) < k["inner_radius"] if k["shape"] == "circle" else (d < np.asarray(k["inner_half"], float)).all(axis=1)).mean()) >= share:
                return name
        return None

    def _allow(self, found: list[tuple], where: list, known: list) -> dict:
        """Which outline may be which known thing, by where it lies: what sticks out of the bin is something that was put in the bin, not the ball that went missing
        (Dec 30), and what lies on the table is first of all something that nobody put away."""
        out = {}
        for i, ((said, xy, _colour, _extent), box) in enumerate(zip(found, where)):
            for k in known:
                mine, inside, same = k.id == self.handled, self.believed.get(k.id), max([alike(said, k.said)] + [alike(said, a) for a in k.also])
                out[i, k.id] = (inside == box or mine or inside is None and np.linalg.norm(k.xy - xy) < 0.03 or not self.closed and same > 0.5) if box else (inside is None or mine or same > 0.5)
        return out

    def scan(self):
        frame, cands, _ = self._discover()
        return frame, cands

    def locate_all(self) -> list[Target]:
        _, cands, disc = self._discover()
        self.last_targets = [Target(c.label, c.label, None, c.touch, estimate_from_candidate(c.label, c, disc.plane), c) for c in cands]
        return self.last_targets

    def __call__(self, name: str):
        _, cands, disc = self._discover()
        c = next((c for c in cands if c.label == name and name != "unknown"), None)
        if c is not None:
            return estimate_from_candidate(name, c, disc.plane)
        return None if self.hidden is None else self.hidden(name)

    # ---- what the skills ask --------------------------------------------------------------------------------------------
    def names(self) -> list[str]:
        """What lies on the table."""
        return [c.label for c in self._discover()[1] if c.label != "unknown"]

    def size(self, name: str) -> dict:
        k = self.known.get(name)
        return {"_extent": 0.05, "_rest_z": 0.02} if k is None else {"_extent": k.extent, "_rest_z": k.rest_z}

    # ---- names --------------------------------------------------------------------------------------------------------------
    def _new_id(self, said: str) -> str:
        base = "_".join(re.findall(r"[a-z0-9]+", said.lower()))[:40].strip("_") or "thing"
        if base in self.reserved or base[0].isdigit():
            base = "small_" + base
        k, name = 1, base
        while name in self.known or name in self.reserved:
            k += 1
            name = f"{base}_{k}"
        return name

    @staticmethod
    def _cost(k: Known, said: str, xy, colour, extent) -> float | None:
        """How badly this outline fits that known thing; None: it cannot be the same."""
        d, look, size = float(np.linalg.norm(k.xy - xy)), float(np.abs(k.colour - colour).max()), abs(float(np.log(max(extent, 1e-3) / max(k.extent, 1e-3))))
        same = max([alike(said, k.said)] + [alike(said, a) for a in k.also])
        if d < 0.012 and size < 0.5 or d < 0.03 and look < 0.25 and size < 0.5 or look < 0.15 and size < 0.35 and same > 0 or look < 0.06 and size < 0.2:
            return 5 * min(d, 0.3) + 2 * look + size + 0.5 * (1 - same)
        return None

    def _match(self, found: list[tuple], candidates: list[Known]) -> list[Known | None]:
        """found: (said, xy, colour, extent) of each outline -> the known thing it is, or None."""
        if not found or not candidates:
            return [None] * len(found)
        C = np.full((len(found), len(candidates)), 99.0)
        for i, f in enumerate(found):
            for j, k in enumerate(candidates):
                c = self._cost(k, *f)
                if c is not None and (self._allowed is None or self._allowed[i, k.id]):
                    C[i, j] = c
        out: list = [None] * len(found)
        for i, j in zip(*linear_sum_assignment(C)):
            if C[i, j] < 99:
                out[i] = candidates[j]
        return out

    def _who_else(self, found: list[tuple], was: list) -> list:
        """The second round, during a command: what looks new must be something known that has fallen over, rolled away or come out of a container, because nobody
        brings anything while the arm works (Dec 29: a bottle that had toppled became a new thing, and its old name counted as `in the bowl`)."""
        if not self.closed:
            return was
        left = [k for k in self.known.values() if not any(k is w for w in was)]
        open_ = [i for i, w in enumerate(was) if w is None]
        if not left or not open_:
            return was
        gripping = bool(self.gripping())
        C = np.full((len(open_), len(left)), 99.0)
        for i, o in enumerate(open_):
            said, xy, colour, extent = found[o]
            for j, k in enumerate(left):
                look, size, mine = float(np.abs(k.colour - colour).max()), abs(float(np.log(max(extent, 1e-3) / max(k.extent, 1e-3)))), k.id == self.handled
                same = max([alike(said, k.said)] + [alike(said, a) for a in k.also])
                fits = look < 0.25 and size < 0.5 if mine and gripping else mine or said != "thing" and look < (0.5 if same > 0 else 0.3)        # in the fingers: only something very like it can be it
                if self._allowed is not None and self._boxes[o] and not self._allowed[o, k.id]:
                    continue
                if fits and not (said == "thing" and self._in_container(xy)):
                    C[i, j] = look + 0.3 * size + 0.3 * (1 - same) + (1.0 if mine and gripping else 0.0 if mine else 0.3 if k.seen else 0.7)
        out = list(was)
        for i, j in zip(*linear_sum_assignment(C)):
            if C[i, j] < 99:
                out[open_[i]] = left[j]
        return out

    def _name(self, frame, cands, disc) -> None:
        from ..skills.make_room import may_move
        found, est = [], []
        for c in cands:
            iou = [((c.mask & m).sum() / max((c.mask | m).sum(), 1), n) for n, _, m in self.eyes.named]
            share, said = max(iou, default=(0.0, "thing"))
            e = estimate_from_candidate("", c, disc.plane)
            found.append((said if share > 0.3 else "thing", np.asarray(e.position[:2], float), frame.rgb[c.mask].mean(0) / 255.0, float(np.hypot(e.half_length, e.half_width)) or 0.02))
            est.append(e)
        boxes = self._boxes = [self.container_of(c) for c in cands]
        self._allowed = self._allow(found, boxes, list(self.known.values()))
        was = self._who_else(found, self._match(found, list(self.known.values())))
        began, self.closed, self._allowed = self.closed, True, None
        for k in self.known.values():
            k.seen = False
        for c, (said, xy, colour, extent), e, k, box in zip(cands, found, est, was, boxes):
            if k is None and (said == "thing" or box and began):                 # something stands there that the vision model has not named: not a thing to plan with
                c.label, c.label_score, c.destination, c.touch = "unknown", 0.0, None, False
                continue
            if k is None:
                k = Known(self._new_id(said), said, xy, colour, extent, float(e.resting_z))
                self.known[k.id] = k
            k.xy, k.colour, k.seen = xy, colour, True
            if not box:
                self.as_seen[k.id] = e
            if abs(np.log(extent / max(k.extent, 1e-3))) > 0.5:      # it lies down now, or stands up
                k.extent, k.rest_z = extent, float(e.resting_z)
            if said != "thing":
                k.also.add(said)
            c.label, c.label_score, c.destination, c.touch = k.id, 1.0, None, bool(may_move(" ".join([k.id, *k.also])))

    def _name_contents(self, frame, cands):
        """Names for the clusters inside a container: a box of the vision model that lies on the cluster, and a known thing that is not on the table."""
        real = []
        for c in cands:
            y, x = np.nonzero(c.mask)
            area = max(int(c.mask.sum()), 1)
            inside = [(n, b) for n, b in getattr(self.eyes, "all", []) if x.min() - 2 <= (b[0] + b[2]) / 2 <= x.max() + 2 and y.min() - 2 <= (b[1] + b[3]) / 2 <= y.max() + 2
                      and (b[2] - b[0]) * (b[3] - b[1]) < 4 * area + 60]
            c.label, c.label_score, c.touch = "unknown", 0.0, True
            if not inside:                                 # the walls and the floor in a noisy depth picture: nobody sees a thing there
                continue
            real.append(c)
            for said, _ in inside:
                box = self.container_of(c, 0.0)
                like = {k.id: max([alike(said, k.said)] + [alike(said, a) for a in k.also]) for k in self.known.values() if self.believed.get(k.id, box) == box}
                top = max(like.values(), default=0)
                away = [k for k in self.known.values() if not k.seen and top > 0 and like.get(k.id, 0) == top]      # "dark red ball" is not the missing gray ball while a dark red one is known
                if away:
                    colour = frame.rgb[c.mask].mean(0) / 255.0
                    c.label, c.label_score = min(away, key=lambda k: float(np.abs(k.colour - colour).max())).id, 0.8
                    break
        return real
