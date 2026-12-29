"""Making room: when every way of gripping an object is taken by its neighbours, move one of them aside first, then pick.

    make_room({"object": "matchbox"})      # called by the Executive when `pick` reports COLLISION; the language model never has to plan it

It is a skill of its own, not a hidden part of `pick`: the log shows that something else was moved, the check on the rest of the table knows it was meant, and
what must not be moved is decided in one place (`may_move`, from configs/living_things.txt and personal_items.txt).

How: grip the target in thought as if it stood alone, see whom the hand would touch, and take the good grip that needs the fewest neighbours moved. A neighbour is
picked up and set down on the nearest free spot away from the target; only what cannot be gripped is pushed, and never something tall (it tips over), personal or open.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from smartarm.core import FailureCode, SkillResult

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
OPEN_THINGS = ("mug", "cup", "glass", "bowl", "tumbler", "can", "pot", "vase", "candle")          # there may be something in it, or it burns: lift it straight, never push it


def _spaced(text) -> str:
    one = lambda w: w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") and w not in ("glasses", "sunglasses", "lens") else w  # noqa: E731
    return " " + " ".join(one(w) for w in re.findall(r"[^\W_]+", str(text).lower())) + " "


def _listed(text: str, file: str) -> bool:
    """Is one of the file's lines mentioned in `text`? Lines with ! are exceptions. (Same reading as scripts/desk_talk.py; a missing file stops the program there too.)"""
    lines = [x.strip() for x in (CONFIGS / file).read_text(encoding="utf-8").splitlines() if x.strip() and not x.lstrip().startswith("#")]
    text = _spaced(text)
    for x in lines:
        if x[0] == "!":
            text = text.replace(_spaced(x[1:]), " | ")
    return any(_spaced(x) in text for x in lines if x[0] != "!")


def may_move(name: str | None) -> str:
    """'' (never), 'lift' or 'push' (lift, or push if it cannot be gripped)."""
    text = str(name or "").replace("_", " ")
    if _listed(text, "living_things.txt"):
        return ""
    if _listed(text, "personal_items.txt") or set(_spaced(text).split()) & set(OPEN_THINGS):
        return "lift"
    return "push"


class MakeRoomMixin:
    keep_off = 0.09            # a moved neighbour is set down at least this far from the target's middle, plus its own size (m)
    good_grip = 0.6            # a grip worth making room for (depth_grasp score)

    def _name_at(self, xy, but: str) -> str | None:
        """Which known object stands at xy (nearest within 3 cm)."""
        best = (0.03, None)
        for n in self.world.object_cfg:
            if n == but:
                continue
            e = self.plan_locate(n)
            if e is not None:
                best = min(best, (float(np.linalg.norm(e.position[:2] - np.asarray(xy))), n), key=lambda v: v[0])
        return best[1]

    def room_options(self, name: str, mask, frame, disc) -> list[tuple[float, list[int]]]:
        """[(worth, [indices into disc.found that must go])], best first: good grips on the target if it stood alone, and who is in the way of each."""
        from smartarm.skills.depth_grasp import DepthGraspFinder, hand_hits
        others = [k for k, c in enumerate(disc.found) if (c.mask & mask).sum() < 0.5 * min(c.mask.sum(), mask.sum())]
        finder, best = DepthGraspFinder(None), {}
        for g in finder.grasps_on(mask, frame, disc, without=[disc.found[k].mask for k in others]):
            if g.score < self.good_grip:
                continue
            hit = tuple(k for k in others if hand_hits(g, disc.points[disc.found[k].mask], disc.height[disc.found[k].mask], finder.jaws))
            if hit:
                best[hit] = max(best.get(hit, -9.0), g.score - 0.8 * len(hit))
        return [(v, list(k)) for k, v in sorted(best.items(), key=lambda t: -t[1])]

    def make_room(self, args: dict) -> SkillResult:
        name, t0 = args["object"], self.world.data.time
        fail = lambda why, code=FailureCode.COLLISION: SkillResult.fail("make_room", args, code, visual_diff=why, duration=self.world.data.time - t0)  # noqa: E731
        self.recover({})
        seen = self._look_at(name)
        if seen is None:
            return fail(f"{name} not seen", FailureCode.NOT_DETECTED)
        mask, frame, disc = seen
        target = np.median(disc.points[mask][:, :2], axis=0)
        options = self.room_options(name, mask, frame, disc)
        if not options:
            return fail(f"no good grip on {name} even without its neighbours")
        kept, tried, moved = set(), set(), []
        for _, who in options[:4]:
            things = []
            for k in who:
                c = disc.found[k]
                n = self._name_at(np.median(c.points[:, :2], axis=0), but=name)
                things.append((n, may_move(n), c))
            if any(n is None or not how for n, how, _ in things):
                kept |= {n or "something unknown" for n, how, _ in things if not how}
                continue
            if any(n in tried for n, _, _ in things):
                continue
            for n, how, c in things:
                if n in moved:
                    continue
                if self._lift_aside(n, target) or how == "push" and self._push_aside(n, target, c):
                    moved.append(n)
                else:
                    tried.add(n)
                    break
            else:
                self.recover({})
                return SkillResult.ok("make_room", args, visual_diff=f"moved {' and '.join(moved)} aside to reach {name}", post={f"moved_aside({n})": (True, 1.0) for n in moved},
                                      duration=self.world.data.time - t0)
        self.recover({})
        r = fail(f"no room made for {name}: " + "; ".join(x for x in (f"could not move {', '.join(sorted(tried))}" if tried else "", f"must not move {', '.join(sorted(kept))}" if kept else "") if x))
        r.post = {f"moved_aside({n})": (True, 1.0) for n in moved}
        return r

    def _lift_aside(self, name: str, target: np.ndarray) -> bool:
        est = self.plan_locate(name)
        if est is None:
            return False
        r = self._pick_by_depth(name, {"object": name})
        if r is None or not r.succeeded:
            self.recover({})
            return False
        held, pre, slipped = self._held_ready({"object": name}, "make_room")
        if slipped:
            self.recover({})
            return False
        off = self.keep_off + self.world.object_cfg[name]["_extent"]
        err = self._set_down({"object": name}, held, pre, self.world.data.time, near=est.position[:2], away=(target, off))
        self.recover({})
        now = self.plan_locate(name)
        return err is None and now is not None and float(np.linalg.norm(now.position[:2] - target)) > 0.8 * off

    def _push_aside(self, name: str, target: np.ndarray, cand) -> bool:
        """Straight away from the target, if it is low enough to slide instead of tipping and there is room behind it."""
        est = self.plan_locate(name)
        if est is None or cand.top_z > 1.2 * max(cand.width, 0.01):
            return False
        p = np.asarray(est.position[:2], float)
        away = math.atan2(*(p - target)[::-1])
        others = self._others(name)
        for turn in (0.0, 0.5, -0.5, 1.0, -1.0):
            d = np.array([math.cos(away + turn), math.sin(away + turn)])
            if self._free_gap(p + 0.05 * d, self.world.object_cfg[name]["_extent"], others) < 0.005:
                continue
            if self.separate({"point": p.tolist(), "direction": d.tolist(), "half_width": min(cand.width, cand.length) / 2, "distance": 0.05}).succeeded:
                self.recover({})
                now = self.plan_locate(name)
                return now is not None and float(np.linalg.norm(now.position[:2] - target)) > float(np.linalg.norm(p - target)) + 0.02
        return False
