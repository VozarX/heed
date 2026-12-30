"""place_on, place_at and push_to: the skills behind the relations `on`, `in_region`, `aligned` (row 2.2.1).

Mixed into ClassicalSkills. They reuse its kinematics, carry path and verification, and never change `place`, so the
Phase 1 tidy results stay as they were. Everything they need to know about other objects comes from `plan_locate`
(the camera in perception mode, ground truth in the simulator otherwise).
"""
from __future__ import annotations

import math

import numpy as np

from smartarm.core import FailureCode, SkillResult, Status
from smartarm.core.relations import FIXED_OBJECT_TARGET


class PlacingMixin:
    drop_gap = 0.006          # fingertip height above the surface when the jaws open on a stack or the table (m)
    spot_margin = 0.008       # free space wanted around a spot for the open jaws, besides the object itself (m)
    finger_room = 0.03        # free space wanted around a spot on the bare table, so that the object can be picked up again (m)
    line_spacing = 0.055      # centre-to-centre spacing of an aligned row (m)
    line_origin = {"x": (0.17, 0.0), "y": (0.25, -0.12)}   # first spot of a row along x / along y (table coordinates)
    hand_offset = np.zeros(2)  # set by _held_ready
    over_all = 0.0            # how far to lift something so that it passes over everything else on the table (m); set by the depth pick, from its last picture
    grip_z = None             # height of the fingertips when they last closed on something (m)
    push_hold = 0.012         # how far past the goal edge a pushed object may stop (m)

    # ---- helpers ----------------------------------------------------------------------------------------------------
    def _others(self, name: str) -> list:
        """(centre, radius) of every other object on the table, from what the system currently sees."""
        out = []
        for other in self._names():
            if other == name:
                continue
            o, e = self._size(other), self.plan_locate(other)
            if e is not None:
                out.append((np.asarray(e.position[:2], float), float(o["_extent"])))
        return out

    def _held_ready(self, args: dict, skill: str):
        """(est, pre, None) when something is in the gripper, else (None, None, a failed SkillResult)."""
        if self.held is None:
            return None, None, SkillResult.fail(skill, args, FailureCode.ERROR, Status.ABORTED, visual_diff="nothing is in the gripper")
        name = self.held.name
        if self.perception_only:
            in_hand = bool(self._jaws_stopped())
        else:
            now = self.locate(name)
            in_hand = self._in_hand(now)
        pre = {f"in_gripper({name})": (in_hand, 1.0)}
        # where the object sits relative to the fingertips: aim the object, not the fingertips, at the target. The overhead camera
        # cannot see a held object, but the fixed pad pushes it half its width along the jaw direction (measured: 14.9 mm for a
        # 15 mm block, 21.4 mm for the apple, 24.0 mm for the orange, perpendicular offset under 0.5 mm over 60 grasps)
        if self.held_off.any() or self.held_up:                # a depth grasp: known from the picture before it, at the jaw direction _release_over turns back to
            self.hand_offset = self.held_off.copy()
        elif not self.perception_only and in_hand:
            self.hand_offset = np.asarray(now.position[:2]) - self._tip()[:2]
        elif self.last_az is not None:
            self.hand_offset = self.held.half_width * np.array([math.cos(self.last_az), math.sin(self.last_az)])
        else:
            self.hand_offset = np.zeros(2)
        if not in_hand:
            self.held = None
            return None, None, SkillResult.fail(skill, args, FailureCode.SLIPPED, pre=pre, visual_diff=f"{name} left the gripper on the way")
        return self.held, pre, None

    def _release_over(self, args: dict, skill: str, xy, z_release: float, pre: dict, t0: float):
        """Carry the held object over xy (where the OBJECT should end up), lower the fingertips to z_release, open, retreat.
        Returns a failed SkillResult or None."""
        arm = self.arm
        xy = np.asarray(xy, float)
        tip_xy = xy - self.hand_offset
        z_release += self.held_up                              # callers count from the object's middle; the fingertips may hold it higher or lower
        self.last_tilt = 0.0
        self.kin.roll = float(arm.get_joint_targets()[self.n_ik])
        for z_hover in sorted({z_release + 0.05, z_release + max(0.05, self.over_all)}, reverse=True):      # above everything that stands on the table, if the arm gets that high there
            sol = self.kin.solve_top_down(np.array([*tip_xy, z_hover]))
            if sol is not None and sol[1] <= self.max_tilt:
                break
        if self.last_az is not None and sol is not None:
            # turn the wrist so the jaws point the way they did at the grasp: the object sits against the fixed pad, so its offset
            # from the fingertips (hand_offset) only holds in that orientation
            for _ in range(2):
                self.kin.roll, _err = self.kin.roll_for_azimuth(sol[0], [self.last_az], near=self.kin.roll, signed=True)
                sol = self.kin.solve_top_down(np.array([*tip_xy, z_hover]))
                if sol is None:
                    break
        if sol is None or sol[1] > self.max_tilt:
            return SkillResult.fail(skill, args, FailureCode.IK_UNREACHABLE, pre=pre, visual_diff=f"cannot hover over ({xy[0]:.2f}, {xy[1]:.2f})")
        q_hover, roll = sol[0], self.kin.roll
        arm.move_to_joints(self._full(q_hover, roll, False))
        if not self.perception_only and self.held is not None:    # the object shifts in the jaws on the way: measure again and correct
            now = self.locate(self.held.name)
            if now is not None:
                fix = xy - (np.asarray(now.position[:2]) - self._tip()[:2]) - tip_xy
                if 0.002 < np.linalg.norm(fix) < 0.03:
                    tip_xy = tip_xy + fix
                    over = self._line(q_hover, [*self._tip()[:2] , z_hover], [*tip_xy, z_hover])
                    if over is not None:
                        arm.follow_path([self._full(q, roll, False) for q in over], duration=0.4)
                        q_hover = over[-1]
        down = self._line(q_hover, [*tip_xy, z_hover], [*tip_xy, z_release])
        if down is None:
            return SkillResult.fail(skill, args, FailureCode.IK_UNREACHABLE, pre=pre, visual_diff=f"no path down at ({xy[0]:.2f}, {xy[1]:.2f})")
        arm.follow_path([self._full(q, roll, False) for q in down], duration=0.8)
        arm.set_gripper(1.0, 0.5)
        arm.wait(0.8)
        arm.follow_path([self._full(q, roll, True) for q in [*down[::-1], q_hover]], duration=1.0)
        self.held = None
        arm.wait(0.3)
        return None

    def _finish(self, skill, args, ok: bool, post: dict, pre: dict, t0: float, good: str, bad: str, code=FailureCode.PLACED_OUTSIDE):
        common = dict(pre=pre, post=post, duration=self.world.data.time - t0)
        if ok:
            return SkillResult.ok(skill, args, visual_diff=good, **common)
        return SkillResult.fail(skill, args, code, visual_diff=bad, **common)

    # ---- place_on: release just above the top of the object below ---------------------------------------------------
    def place_on(self, args: dict) -> SkillResult:
        target = args["target"]
        t0 = self.world.data.time
        held, pre, failed = self._held_ready(args, "place_on")
        if failed:
            return failed
        name = held.name
        if target == FIXED_OBJECT_TARGET:
            return self._place_on_table(args, held, pre, t0)
        below = self.plan_locate(target)
        if below is None:
            return SkillResult.fail("place_on", args, FailureCode.NOT_DETECTED, pre={**pre, f"visible({target})": (False, 1.0)})
        top = below.position[2] + below.half_height
        z_release = top + held.half_height + self.drop_gap
        err = self._release_over(args, "place_on", below.position[:2], z_release, pre, t0)
        if err:
            return err
        rel_key = f"on({name}, {target})"
        if self.world_model is not None:
            self.recover({})
            ok = self.world_model.confirm_on(name, target)
        else:
            from smartarm.core import Relation, check_truth
            ok = check_truth(Relation("on", name, target), self.world)[0]
        return self._finish("place_on", args, ok, {rel_key: (bool(ok), 1.0)}, pre, t0,
                            f"{name} is on {target}", f"{name} did not stay on {target}")

    def _holds_something(self) -> bool:
        """The closed fingers are kept apart by something nobody meant to take (a neighbour)."""
        wants_closed = abs(self.arm.get_joint_targets()[-1] - self.arm.gripper_open) > 0.05
        return bool(self.grip_z is not None and wants_closed and self._jaws_stopped() and self._gap_mm(float(self.arm.get_joint_state().position[-1])) > 1.2 and self._tip()[2] > self.grip_z + 0.03)

    def _set_down_unknown(self, args: dict, t0: float) -> None:
        """Lower what the fingers hold to the height at which they closed on it, then let go."""
        self.held, self.held_up, self.hand_offset = None, 0.0, np.zeros(2)
        for spot in self._table_spots(None, near=self.origin)[:3]:
            if self._release_over(args, "recover", spot, self.grip_z + 0.003, {}, t0) is None:
                break

    def _table_spots(self, name: str | None, near=None, away=None) -> list:
        """Free spots on the bare table, nearest first: with room for the fingers all round where there is any, else just free."""
        own, others, here = self._size(name)["_extent"] if name else 0.05, self._others(name), self._tip()[:2] if near is None else np.asarray(near, float)[:2]
        roomy, tight = [], []
        for dx in np.arange(-0.40, 0.401, 0.02):
            for dy in np.arange(-0.40, 0.401, 0.02):
                xy = here + np.array([dx, dy])
                if away is not None and np.linalg.norm(xy - away[0]) < away[1] or not self.in_reach(xy):
                    continue
                gap = self._free_gap(xy, own, others)
                if gap >= self.spot_margin:
                    (roomy if gap >= self.finger_room else tight).append((float(np.hypot(dx, dy)), tuple(xy)))
        return [np.array(xy) for _, xy in sorted(roomy) + sorted(tight)]

    def _set_down(self, args: dict, held, pre: dict, t0: float, near=None, away=None):
        """Lower the held object onto the nearest free spot of the table and let go. None when done, else the failed result (it may still be held)."""
        spots = self._table_spots(held.name, near, away)
        err = SkillResult.fail("place_on", args, FailureCode.COLLISION, pre=pre, visual_diff=f"no free spot for {held.name} on the table")
        z = self._size(held.name)["_rest_z"] + self.drop_gap
        for spot in [*spots[:3], *spots[3::25][:5]]:           # the nearest ones, then some farther away in case those cannot be reached
            err = self._release_over(args, "place_on", spot, z, pre, t0)
            if err is None or self.held is None:
                break
        return err

    def _place_on_table(self, args: dict, held, pre: dict, t0: float) -> SkillResult:
        near = away = None
        if self.origin is not None:                           # it came out of a container: set it down beside that one, not under the hand at rest
            for k in self.world.containers.values():
                r = float(k.get("inner_radius") or np.hypot(*k["inner_half"]))
                if np.linalg.norm(self.origin - k["center"]) < r:
                    near, away = np.asarray(k["center"], float), (np.asarray(k["center"], float), r + self._size(held.name)["_extent"] + 0.02)
        err = self._set_down(args, held, pre, t0, near, away)
        if err:
            return err
        rel = f"on({held.name}, {FIXED_OBJECT_TARGET})"
        if self.world_model is not None:
            self.recover({})
            ok = self.world_model.confirm_on(held.name, FIXED_OBJECT_TARGET)
        else:
            from smartarm.core import Relation, check_truth
            ok = check_truth(Relation("on", held.name, FIXED_OBJECT_TARGET), self.world)[0]
        return self._finish("place_on", args, ok, {rel: (bool(ok), 1.0)}, pre, t0, f"{held.name} is on the table", f"{held.name} is not on the table")

    # ---- place_at: a free spot in a region, or a slot on a line -----------------------------------------------------
    def _region_spots(self, region: str, own: float, others: list) -> list:
        """Free spots inside the region, best first (most room, then nearest the middle of the arm's reach)."""
        x0, x1, y0, y1 = self.world.regions[region]
        spots = []
        for x in np.arange(x0 + own + 0.005, x1 - own, 0.02):
            for y in np.arange(y0 + own + 0.005, y1 - own, 0.02):
                if not self.in_reach(np.array([x, y])):
                    continue
                gap = self._free_gap(np.array([x, y]), own, others)
                if gap >= self.spot_margin:
                    spots.append((min(gap, 0.05), -math.hypot(x - 0.2, y), np.array([x, y])))
        spots.sort(key=lambda s: (-s[0], -s[1]))
        return [s[2] for s in spots]

    def line_spot(self, align: dict, name: str = "") -> np.ndarray:
        """Where item `index` of an aligned row goes. The line is chosen with item 0, among lines whose slots all lie in the arm's reach and
        clear of every object and container (best clearance wins, then closest to the table's middle), and kept for the rest of the row."""
        if "_lines" not in self.__dict__:
            self._lines = {}                                  # (axis, objs) -> chosen row origin
        key = (align["axis"], tuple(align.get("objs", ())))
        if align["index"] == 0 or key not in self._lines:
            self._lines[key] = self._choose_line(align["axis"], tuple(align.get("objs", ())) or (name,) * (align["index"] + 1), name)
        ox, oy = self._lines[key]
        k = align["index"] * self.line_spacing
        return np.array([ox + k, oy]) if align["axis"] == "x" else np.array([ox, oy + k])

    def _roomy_line(self, axis: str, objs: tuple) -> tuple:
        """The same for an arm whose reach is known from its own kinematics (`row_area`): the row that leaves most room and carries the things the shortest way. Sets
        the spacing by the widest thing in it, with room for the fingers between."""
        x0, x1, y0, y1 = self.row_area
        sizes = [self._size(o)["_extent"] for o in objs]
        now = [self.plan_locate(o) for o in objs]
        now = [None if e is None else np.asarray(e.position[:2], float) for e in now]
        rest = [o for o in self._others(None) if not any(p is not None and np.linalg.norm(p - o[0]) < 0.005 for p in now)]
        step = self.line_spacing = float(np.clip(2 * max(sizes) + 0.03, 0.055, 0.14))
        u = np.array([1.0, 0.0]) if axis == "x" else np.array([0.0, 1.0])
        starts = [np.array([x, y]) for x in np.arange(x0, x1, 0.02) for y in np.arange(y0, y1, 0.02)] + [p - k * step * u for k, p in enumerate(now) if p is not None]
        best, best_score = None, -np.inf
        for o in starts:
            slots = [o + k * step * u for k in range(len(objs))]
            if not all(x0 <= s[0] <= x1 and y0 <= s[1] <= y1 for s in slots):
                continue
            gap = min(self._free_gap(s, r, rest + [(p, q) for p, q in zip(now[k + 1:], sizes[k + 1:]) if p is not None]) for k, (s, r) in enumerate(zip(slots, sizes)))
            if gap < 0.006:
                continue
            way = float(np.mean([0.0 if p is None else np.linalg.norm(s - p) for s, p in zip(slots, now)]))
            score = min(gap, 0.03) - 0.1 * way
            if score > best_score:
                best, best_score = (float(o[0]), float(o[1])), score
        return best or self.line_origin[axis]

    row_area = None            # (x0, x1, y0, y1): where a row may lie; None: the SO-101's lines

    def _choose_line(self, axis: str, objs: tuple, name: str) -> tuple:
        """Best row origin: every slot in the arm's reach, then the most clearance from all objects and containers (the row's own objects
        count too: one lying in a slot blocks it until it is moved), then closest to the middle of the table."""
        if self.row_area is not None:
            return self._roomy_line(axis, objs)
        n = len(objs)
        own = self._size(name)["_extent"] if name else 0.025
        others = self._others(name)
        if axis == "x":
            origins = [(x, y) for x in (0.17, 0.19, 0.21) for y in np.linspace(-0.12, 0.12, 9)]
        else:
            origins = [(x, y) for x in (0.19, 0.22, 0.25) for y in np.linspace(-0.12, 0.0, 7)]
        best, best_score = self.line_origin[axis], -np.inf
        for ox, oy in origins:
            spots = [np.array([ox + k * self.line_spacing, oy]) if axis == "x" else np.array([ox, oy + k * self.line_spacing]) for k in range(n)]
            if not all(self.in_reach(s) for s in spots):
                continue
            gap = min(self._free_gap(s, own, others) for s in spots)
            score = min(gap, 0.04) - 0.1 * abs(oy if axis == "x" else ox - 0.22)
            if score > best_score:
                best, best_score = (float(ox), float(oy)), score
        return best

    def place_at(self, args: dict) -> SkillResult:
        t0 = self.world.data.time
        held, pre, failed = self._held_ready(args, "place_at")
        if failed:
            return failed
        name = held.name
        own = self._size(name)["_extent"]
        others = self._others(name)
        if "align" in args:
            spot = self.line_spot(args["align"], name)
            spots = [spot] if self._free_gap(spot, own, others) >= 0.004 else []
            where = f"slot {args['align']['index']} of the {args['align']['axis']} row"
        elif "region" in args:
            region = args["region"]
            if region not in self.world.regions:
                return SkillResult.fail("place_at", args, FailureCode.ERROR, Status.ABORTED, pre=pre, visual_diff=f"unknown region {region}")
            where = f"the {region}"
            if region.startswith("where_"):                   # where it was before: that very spot, or the nearest free one
                x0, x1, y0, y1 = self.world.regions[region]
                centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
                spots = self._table_spots(name, near=centre)
                where = "its old place"
            else:
                spots = self._region_spots(region, own, others)
        else:
            return SkillResult.fail("place_at", args, FailureCode.ERROR, Status.ABORTED, pre=pre, visual_diff='place_at needs "region" or "align"')
        if not spots:
            return SkillResult.fail("place_at", args, FailureCode.COLLISION, pre=pre, visual_diff=f"no free spot for {name} in {where}")
        z_release = self._size(name)["_rest_z"] + self.drop_gap
        err = None
        for spot in spots[:6]:
            err = self._release_over(args, "place_at", spot, z_release, pre, t0)
            if err is None:
                break
            if self.held is None:
                break
        if err:
            return err
        if args.get("region", "").startswith("where_"):
            x0, x1, y0, y1 = self.world.regions[args["region"]]
            far = float(np.linalg.norm(spot - [(x0 + x1) / 2, (y0 + y1) / 2]))
            if far > 0.025:                                   # something stands there now: say so, and count the spot beside it as the place
                self.notes.append(f"The old place of the {name.replace('_', ' ')} was taken, so I put it {100 * far:.0f} cm beside it.")
                self.world.regions[args["region"]] = (min(x0, spot[0] - 0.035), max(x1, spot[0] + 0.035), min(y0, spot[1] - 0.035), max(y1, spot[1] + 0.035))
        if self.world_model is not None:
            self.recover({})
        ok = self._at_spot(name, spot, args)
        return self._finish("place_at", args, ok, {f"at({name}, {where})": (bool(ok), 1.0)}, pre, t0,
                            f"{name} is in {where}", f"{name} is not in {where}")

    def _at_spot(self, name: str, spot, args: dict) -> bool:
        if self.world_model is not None:
            if "align" in args:
                return self.world_model.holds_at(name, spot, 0.015)[0]
            return self.world_model.holds_in_region(name, args["region"])[0]
        est = self.locate(name)
        if est is None:
            return False
        if "align" in args:
            return bool(np.linalg.norm(est.position[:2] - spot) < 0.015)
        x0, x1, y0, y1 = self.world.regions[args["region"]]
        p = est.position
        return bool(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and p[2] - est.resting_z < 0.01)

    # ---- push_to: slide a flat or hard-to-grasp object into a region ------------------------------------------------
    def push_to(self, args: dict) -> SkillResult:
        name, region = args["object"], args["region"]
        arm, t0 = self.arm, self.world.data.time
        if region not in self.world.regions:
            return SkillResult.fail("push_to", args, FailureCode.ERROR, Status.ABORTED, visual_diff=f"unknown region {region}")
        est = self.plan_locate(name)
        if est is None:
            return SkillResult.fail("push_to", args, FailureCode.NOT_DETECTED)
        p = est.position[:2].copy()
        x0, x1, y0, y1 = self.world.regions[region]
        inset = est.half_width + self.push_hold
        goal = np.array([np.clip(p[0], x0 + inset, x1 - inset), np.clip(p[1], y0 + inset, y1 - inset)])
        dist = float(np.linalg.norm(goal - p))
        if dist < 0.005:
            return SkillResult.ok("push_to", args, visual_diff=f"{name} is already in the {region}", pose_before=list(est.position))
        d = (goal - p) / dist
        z = self.jaw_clearance + 0.004
        back = est.half_width + 0.007 + 0.008
        a = math.atan2(d[1], d[0])
        start, end = p - back * d, goal - (back - 0.008) * d
        roll, sol = 0.0, None
        for _ in range(2):                                   # paddle face across the push direction
            self.kin.roll = roll
            sol = self.kin.solve_top_down(np.array([*start, z + self.hover]))
            if sol is None:
                break
            roll, _err = self.kin.roll_for_azimuth(sol[0], [a + math.pi / 2])
        fail = lambda why, code=FailureCode.IK_UNREACHABLE: SkillResult.fail(   # noqa: E731
            "push_to", args, code, pose_before=list(est.position), duration=self.world.data.time - t0, visual_diff=why)
        if sol is None:
            return fail(f"cannot reach behind {name}")
        self.kin.roll = roll
        sol = self.kin.solve_top_down(np.array([*start, z + self.hover]))
        if sol is None or sol[1] > self.max_tilt:
            return fail(f"cannot reach behind {name}")
        down = self._line(sol[0], [*start, z + self.hover], [*start, z])
        sweep = None if down is None else self._line(down[-1], [*start, z], [*end, z])
        if sweep is None:
            return fail(f"no straight sweep to the {region}")
        hit = self._pads_hit(down[-1], roll, self.arm.gripper_closed, name)
        if hit:
            return fail(f"{hit} is behind {name}", FailureCode.COLLISION)
        arm.set_gripper(0.0, 0.3)
        arm.move_to_joints(self._full(sol[0], roll, False))
        arm.follow_path([self._full(q, roll, False) for q in down], duration=1.0)
        arm.follow_path([self._full(q, roll, False) for q in sweep], duration=max(1.6, 8 * dist))
        arm.wait(0.3)
        up = self._line(sweep[-1], [*end, z], [*end, z + self.hover])
        if up is not None:
            arm.follow_path([self._full(q, roll, False) for q in up], duration=0.8)
        arm.wait(0.3)
        if self.world_model is not None:
            self.recover({})
            ok = self.world_model.holds_in_region(name, region)[0]
            after = None
        else:
            after = self.locate(name)
            ok = after is not None and bool(x0 <= after.position[0] <= x1 and y0 <= after.position[1] <= y1)
        common = dict(pose_before=list(est.position), pose_after=None if after is None else list(after.position),
                      post={f"in_region({name}, {region})": (bool(ok), 1.0)}, duration=self.world.data.time - t0)
        if ok:
            return SkillResult.ok("push_to", args, visual_diff=f"pushed {name} into the {region}", **common)
        if not args.get("_again"):      # a light flat object sometimes slides short of the goal: look again and sweep once more
            second = self.push_to({**args, "_again": True})
            second.attempts = 2
            return second
        return SkillResult.fail("push_to", args, FailureCode.PLACED_OUTSIDE, visual_diff=f"{name} did not reach the {region}", **common)
