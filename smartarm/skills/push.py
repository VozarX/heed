"""Singulation (checklist 1.7.5): two objects that touch are one depth cluster, and the jaws cannot get between them.

`singulate()` scans, takes a candidate that discovery flagged as two touching objects (`ambiguous` with `parts`), pushes one of the two
sideways with the closed gripper, and scans again to see whether they are now two separate candidates.

The push is NOT along the line between the two centres, as first planned: touching objects leave no room for the paddle on that line.
It goes across it, tilted 20 degrees away from the neighbour, so the pushed object leaves the neighbour's face at once instead of
dragging it along by friction. The closed gripper leads with its narrow edge (about 14 mm), so only the pushed object is touched.
Which of the four choices (either object, either side) is used depends on the free space where the object would land.
"""
from __future__ import annotations

import math

import numpy as np

from smartarm.core import FailureCode, SkillResult


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


class PushMixin:
    """Mixed into ClassicalSkills: uses its arm, kinematics, scanner and label log."""

    push_distance = 0.055      # centre travel; leaves about 17 mm between two 30 mm blocks, which the open jaws can use
    push_tilt_deg = 20.0       # away from the neighbour (tried first; 12 and 30 degrees are fallbacks; 0 drags the neighbour along)
    push_tilt_fallbacks = (30.0, 12.0)
    push_paddle_half = 0.025   # half the closed gripper's 50 mm length, which leads the sweep edge-on

    def home_xy(self) -> np.ndarray:
        return np.array([0.0388, 0.0])        # the arm's shoulder (the spawn fan's origin)

    # ---- where would a pushed object end up, and is there room? -----------------------------------------------------
    def _free_gap(self, xy, r: float, others: list[tuple[np.ndarray, float]]) -> float:
        """Free space (m) around a disc of radius r at xy: to other candidates (centre, radius), container walls and the table edge."""
        best = np.inf
        for c, rr in others:
            best = min(best, float(np.linalg.norm(np.asarray(xy) - c)) - r - rr)
        for c in self.world.containers.values():
            wall = 0.004
            if c["shape"] == "circle":
                gap = float(np.linalg.norm(np.asarray(xy) - c["center"])) - c["inner_radius"] - wall - r
            else:
                dx = max(abs(xy[0] - c["center"][0]) - c["inner_half"][0] - wall, 0.0)
                dy = max(abs(xy[1] - c["center"][1]) - c["inner_half"][1] - wall, 0.0)
                gap = math.hypot(dx, dy) - r
            best = min(best, gap)
        t = self.world.cfg["sim"]["table"]
        lo = np.array(t["center"][:2]) - np.array(t["half_size"][:2])
        hi = np.array(t["center"][:2]) + np.array(t["half_size"][:2])
        best = min(best, float(np.min(np.minimum(np.asarray(xy) - lo, hi - np.asarray(xy)))) - r)
        return best

    def plan_separation(self, cand, others, half_width: float = 0.015):
        """Every way to push one of the two touching objects of `cand` that has room to land, best first: [(point, direction, gap)].
        `others` are (centre xy, radius) of every other thing on the table."""
        pa, pb = (np.asarray(p, float) for p in cand.parts)
        away_dirs = {0: _unit(pa - pb), 1: _unit(pb - pa)}
        axis = _unit(pb - pa)
        perp = np.array([-axis[1], axis[0]])
        options = []
        for i, point, sgn, tilt_deg in [(i, pt, sg, t) for t in (self.push_tilt_deg, *self.push_tilt_fallbacks)
                                        for i, pt in enumerate((pa, pb)) for sg in (1, -1)]:
            tilt = math.radians(tilt_deg)
            if True:
                d = _unit(sgn * math.cos(tilt) * perp + math.sin(tilt) * away_dirs[i])
                neighbour = [(pb if i == 0 else pa, half_width)]       # the other half of the pair stays where it is
                land = point + self.push_distance * d
                if not self.in_reach(land):
                    continue                                           # it would end up where the arm cannot pick it again
                gaps = [self._free_gap(point + f * self.push_distance * d, half_width + 0.008, others + neighbour) for f in (0.5, 1.0)]
                if min(gaps) < 0.004:
                    continue
                # where the gripper stands before the sweep (behind the object, its 50 mm length along the push, plus its body):
                # only used to rank, since `separate` finds out whether the gripper really fits there
                start = point - (half_width + self.push_paddle_half + 0.008) * d
                start_gap = self._free_gap(start, self.push_paddle_half + 0.012, others + neighbour)
                options.append((min(min(gaps), start_gap + 0.012), point, d, min(gaps)))
        options.sort(key=lambda o: -o[0])
        return [(point, d, gap) for _rank, point, d, gap in options]

    def in_reach(self, xy) -> bool:
        """Inside the fan where the pick planner can grasp from above (the spawn region of configs/default.yaml)."""
        v = np.asarray(xy, float) - self.home_xy()
        r, az = float(np.linalg.norm(v)), math.degrees(math.atan2(v[1], v[0]))
        return 0.13 <= r <= 0.255 and abs(az) <= 42.0

    # ---- the push -----------------------------------------------------------------------------------------------------
    def separate(self, args: dict) -> SkillResult:
        """Push whatever stands at `point` about `distance` metres along `direction` with the closed gripper's narrow edge.
        args: point [x, y], direction [dx, dy], optional distance, half_width. Does not judge whether it worked: a re-scan does."""
        arm, t0 = self.arm, self.world.data.time
        p, d = np.asarray(args["point"], float)[:2], _unit(args["direction"])[:2]
        push = float(args.get("distance", self.push_distance))
        hw = float(args.get("half_width", 0.015))
        a = math.atan2(d[1], d[0])
        z = self.jaw_clearance + 0.004
        back = hw + self.push_paddle_half + 0.008          # paddle centre behind the object: its leading tip stops 8 mm short of it
        start, end = p - back * d, p + push * d - (back - 0.008) * d
        roll, sol = 0.0, None
        for _ in range(2):                                  # long side of the closed gripper along the push, so the edge leads
            self.kin.roll = roll
            sol = self.kin.solve_top_down(np.array([*start, z + self.hover]))
            if sol is None:
                break
            roll, _err = self.kin.roll_for_azimuth(sol[0], [a])
        why = "no pose behind it"
        if sol is not None:
            self.kin.roll = roll
            sol = self.kin.solve_top_down(np.array([*start, z + self.hover]))
        if sol is not None and sol[1] <= self.max_tilt:
            down = self._line(sol[0], [*start, z + self.hover], [*start, z])
            sweep = None if down is None else self._line(down[-1], [*start, z], [*end, z])
            hit = "" if sweep is None else self._pads_hit(down[-1], roll, self.arm.gripper_closed, "")
            if sweep is None:
                why = "no straight sweep"
            elif hit:
                why = f"{hit} behind it"
            else:
                arm.set_gripper(0.0, 0.3)
                arm.move_to_joints(self._full(sol[0], roll, False))
                arm.follow_path([self._full(q, roll, False) for q in down], duration=1.0)
                arm.follow_path([self._full(q, roll, False) for q in sweep], duration=1.6)
                arm.wait(0.3)
                up = self._line(sweep[-1], [*end, z], [*end, z + self.hover])
                if up is not None:
                    arm.follow_path([self._full(q, roll, False) for q in up], duration=0.8)
                arm.wait(0.3)
                return SkillResult.ok("separate", args, duration=self.world.data.time - t0,
                                      visual_diff=f"pushed the object at ({p[0]*100:.0f}, {p[1]*100:.0f}) cm by {push*100:.1f} cm")
        return SkillResult.fail("separate", args, FailureCode.COLLISION, duration=self.world.data.time - t0,
                                visual_diff=f"cannot push: {why}")

    def singulate(self, args: dict | None = None) -> SkillResult:
        """Scan; if two objects touch, push one away and scan again. Succeeds when no candidate is flagged ambiguous any more."""
        args = args or {}
        t0 = self.world.data.time
        if self.scanner is None:
            return SkillResult.fail("singulate", args, FailureCode.ERROR, visual_diff="needs a scanner")
        frame, cands = self.scanner.scan()
        flagged = [c for c in cands if c.ambiguous and c.parts]
        if not flagged:
            return SkillResult.ok("singulate", args, duration=self.world.data.time - t0, visual_diff="nothing touches")
        c = min(flagged, key=lambda f: np.linalg.norm(np.mean(f.parts, axis=0) - self.home_xy()))    # the one nearest the arm: most reachable
        others = [(o.centroid[:2], max(o.length, o.width) / 2) for o in cands if o is not c]
        hw = min(c.width, c.length) / 2
        plans = self.plan_separation(c, others, half_width=hw)
        if not plans:
            return SkillResult.fail("singulate", args, FailureCode.COLLISION, duration=self.world.data.time - t0,
                                    visual_diff="no free space to push either object into")
        tried = []
        for point, d, gap in plans:                       # best landing first; the gripper may not fit behind it, so try the next
            res = self.separate({"point": point.tolist(), "direction": d.tolist(), "half_width": hw})
            if res.succeeded:
                if self.label_log is not None:
                    self.label_log.save("push", "touching_pair", frame, c, free_gap_mm=round(gap * 1000))
                break
            tried.append(res.visual_diff)
        else:
            return SkillResult.fail("singulate", args, FailureCode.COLLISION, duration=self.world.data.time - t0,
                                    visual_diff=f"none of {len(plans)} pushes is possible: " + "; ".join(sorted(set(tried))))
        self.arm.move_to_joints(self._full(self.home[:self.n_ik], self.home[self.n_ik], False))      # out of the camera's way
        self.arm.wait(0.3)
        _f, after = self.scanner.scan()
        if any(o.ambiguous and o.parts for o in after):
            return SkillResult.fail("singulate", args, FailureCode.SLIPPED, duration=self.world.data.time - t0,
                                    visual_diff="still touching after the push")
        return SkillResult.ok("singulate", args, duration=self.world.data.time - t0,
                              visual_diff=f"separated: {len(cands)} -> {len(after)} candidates")
