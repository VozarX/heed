"""Tier-1 skills: pick and place with plain geometry and IK, no learning.

Everything the skills know about the world comes through `locate(name)` (ground truth in simulation now,
perception later) and the ArmInterface, so the same code can drive the real arm.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from smartarm.core import FailureCode, SkillResult, Status
from smartarm.skills.placing import PlacingMixin
from smartarm.skills.push import PushMixin
from smartarm.kinematics import ArmKinematics
from smartarm.skills.ground_truth import GroundTruthLocator, ObjectEstimate


class ClassicalSkills(PlacingMixin, PushMixin):
    # True: when something lies at the bin's centre, release over the emptiest spot instead. Off by default: it helped the large novel objects a
    # little (placed 22 -> 24 of 28) but broke hero-task episodes (seed 404: the third block missed the bin 3 times; the old centre drop, onto
    # the blocks already there, always worked). The bin is simply small for a mug or a can; see docs/perception_v2_plan.md.
    free_spot_release = False
    def __init__(
        self,
        arm,
        locate=None,
        plan_locate=None,            # where the target is for planning (perception); checks after the move use `locate`
        hover: float = 0.07,         # fingertip height above the grasp point before descending (m)
        max_tilt_deg: float = 40.0,  # refuse grasps that need the gripper tilted more than this
        step: float = 0.01,          # spacing of IK waypoints on straight tip paths (m)
        grasp_margin: float = 0.006, # fixed pad stands this far from the object's near side before the jaw closes (m)
        grasp_drop: float = 0.0,     # extra depth below the object's centre for the fingertip frame (m)
        perception_only: bool = False,   # 1.8: pick/place never read an object's true pose; world_model decides what ended up in a container
        world_model=None,
        scanner=None,                # 1.7.5: has scan() -> (frame, candidates); with it, a lift is verified by a re-scan, not ground truth
        label_log=None,              # 1.7.5: SelfLabelLog; every verified lift and push is saved as a mask + RGB-D crop
    ):
        self.arm = arm
        self.world = arm.world
        self.kin = ArmKinematics(arm.world.model)
        self.perception_only, self.world_model = perception_only, world_model
        self.truth_reads = 0                                  # ground-truth reads made by skills in perception_only mode (nudge only)
        base = locate or GroundTruthLocator(arm.world)
        if perception_only:
            def counted(name, _b=base):
                self.truth_reads += 1
                return _b(name)
            self.locate = counted
        else:
            self.locate = base
        # Perception (1.7) supplies the target pose for planning. Everything that checks the outcome, and the clearance
        # test against neighbours, still reads ground truth until 1.8 replaces those too (the overhead camera cannot
        # see an object that is in the gripper, so verification needs the wrist camera).
        self._plan_locate = plan_locate
        self.scanner, self.label_log = scanner, label_log
        self._miss: dict[str, tuple[int, list, np.ndarray]] = {}   # object -> (misses in a row, jaw azimuths tried, where it was)
        self.last_az: float | None = None
        self.last_verdict: dict = {}
        self.hover, self.max_tilt, self.step, self.grasp_margin = hover, max_tilt_deg, step, grasp_margin
        self.grasp_drop = grasp_drop
        self.home = np.array(arm.cfg["arm"]["home"], float)
        self.held: ObjectEstimate | None = None
        self.open_cmd = self.arm.gripper_open
        self.last_tilt = 0.0
        self.jaw_clearance = self._measure_jaw_clearance()
        self._scratch = mujoco.MjData(arm.world.model)
        self.plan_failure = ""

    def plan_locate(self, name: str):
        """Target pose for planning: perception if one was given, else the same source as `locate`."""
        return (self._plan_locate or self.locate)(name)

    # ---- geometry ---------------------------------------------------------------------
    def _measure_jaw_clearance(self) -> float:
        """How far the lowest point of the gripper hangs below the fingertip frame when pointing straight down."""
        m, d, kin = self.world.model, self.kin.data, self.kin
        sol = kin.solve_top_down(np.array([0.2, 0.0, 0.10]), prefer_upright=True)
        kin.data.qpos[kin.qadr] = sol[0]
        kin.data.qpos[kin.roll_adr] = 0.0
        # open jaws: the moving jaw is the one that can hang lowest
        kin.data.qpos[m.joint("gripper").qposadr[0]] = m.jnt_range[m.joint("gripper").id][1]
        mujoco.mj_kinematics(m, d)
        lowest = np.inf
        for g in range(m.ngeom):
            body = m.body(m.geom_bodyid[g]).name
            if body not in ("gripper", "moving_jaw_so101_v1") or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            world_v = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            lowest = min(lowest, world_v[:, 2].min())
        return max(float(d.site_xpos[kin.site][2] - lowest), 0.009)  # 9 mm: the pads reach 8 mm past the fingertip frame

    def _max_gap_mm(self) -> float:
        """Widest pad gap the gripper can open to, from the same linear model as `_opening_for`."""
        return 38.0 + 70.0 * (self.arm.gripper_open - 0.3)

    def _opening_for(self, est: ObjectEstimate) -> float:
        """Gripper opening (0..1) that clears the object by a few mm on both sides, no wider.

        A wide-open moving jaw swings down toward the table, so open only as far as needed. The pad gap
        grows about 70 mm per radian of gripper angle from 38 mm at 0.3 rad (measured in the scene)."""
        gap_mm = 2000 * est.half_width + 2 * self.grasp_margin * 1000 + 6
        q = 0.3 + (gap_mm - 38.0) / 70.0
        lo, hi = self.arm.gripper_closed, self.arm.gripper_open
        return float(np.clip((q - lo) / (hi - lo), 0.0, 1.0))

    def _pads_hit(self, q4, roll, grip_q: float, exclude: str) -> str:
        """What the gripper pads would touch at this arm pose (scene as it is now), ignoring the object
        `exclude`, the table and the floor; '' if nothing. Runs on a scratch copy of the simulation state."""
        m, d = self.world.model, self._scratch
        d.qpos[:] = self.world.data.qpos
        d.qvel[:] = 0
        d.qpos[self.world.arm_qpos] = [*q4, roll, grip_q]
        mujoco.mj_forward(m, d)
        skip = m.body(f"obj_{exclude}").id if exclude else -1
        for i in range(d.ncon):
            c = d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if (m.geom(a).name.endswith("_pad") and m.geom_bodyid[b] != skip and c.dist < 0.001
                        and m.geom(b).name not in ("table", "floor")):   # descent height keeps the pads off the table
                    return m.body(m.geom_bodyid[b]).name if m.geom_bodyid[b] else (m.geom(b).name or "table")
        return ""

    def _target_body(self, est: ObjectEstimate) -> str:
        """The object the pads are allowed to touch. A perception label that is not an object name (a category such as 'paper_1', or 'unknown_2') has no body, so use the
        object lying closest to the estimate in the plane (sim collision check only; it never decides what is picked)."""
        m = self.world.model
        if est.name and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obj_{est.name}") >= 0:
            return est.name
        poses = self.world.object_poses()
        near = min(poses, key=lambda n: float(np.linalg.norm(poses[n].position[:2] - est.position[:2])))
        return near if np.linalg.norm(poses[near].position[:2] - est.position[:2]) < 0.04 else ""

    def _pad_collision(self, q4, roll, est: ObjectEstimate) -> str:
        """Would the open jaws, or the jaws closing onto the object, hit anything else at this grasp pose?"""
        q_open = self.arm.gripper_closed + self._opening_for(est) * (self.arm.gripper_open - self.arm.gripper_closed)
        q_obj = 0.3 + (2000 * est.half_width - 38.0) / 70.0
        target = self._target_body(est)
        for g in np.linspace(q_open, max(q_obj, self.arm.gripper_closed), 6):
            hit = self._pads_hit(q4, roll, g, target)
            if hit:
                return hit
        return ""

    def _candidate_directions(self, est: ObjectEstimate, variant: int = 0) -> list[float]:
        """Signed horizontal directions the jaws may close along (the fixed pad stands on the side we come from)."""
        if est.kind == "sphere":
            # a ball can be pinched from any side: try every 45 degrees, tangent to the arm's reach first
            t = math.atan2(est.position[1], est.position[0]) + math.pi / 2
            return [t + k * math.pi / 4 for k in (0, 1, -1, 2, -2, 3, -3, 4)]
        elif est.kind == "generic":
            # no kind known: close across the minor axis. A footprint that is nearly round can be pinched from any side.
            if est.half_length < 1.3 * est.half_width and est.fill > 0.9:
                base = [est.yaw, est.yaw + math.pi / 2]                           # square-ish with flat sides: either pair of faces
                if variant:                                                       # after a miss: the diagonals too
                    base += [est.yaw + math.pi / 4, est.yaw + 3 * math.pi / 4]
                return [b + k * math.pi for b in base for k in (0, 1)]
            if est.half_length < 1.3 * est.half_width:
                t = math.atan2(est.position[1], est.position[0]) + math.pi / 2
                return [t + k * math.pi / 4 for k in (0, 1, -1, 2, -2, 3, -3, 4)]
            base = [est.yaw + math.pi / 2]      # never the long axis: the planner takes the least wrist roll, not the best grip
        elif est.kind == "capsule":
            base = [est.yaw + math.pi / 2]                                         # across the long axis
        else:
            base = [est.yaw, est.yaw + math.pi / 2]                                # either pair of faces
        return [b + k * math.pi for b in base for k in (0, 1)]

    def _plan_grasp(self, est: ObjectEstimate, z: float, check_collisions: bool = True, avoid_az=(), variant: int = 0):
        """Hover pose over the object with the jaws aligned for a pinch.

        The fixed pad has to stand half the object's width plus a margin away from its centre along the jaw
        axis, so the tip position follows from the chosen jaw direction; the wrist roll that produces that
        direction depends (slightly) on the arm pose, so roll and IK are iterated. Candidate directions are
        tried and the one with the smallest wrist roll and tilt wins.
        A direction only counts if the straight descent to grasp height (z - hover) is reachable too.
        Returns (q4_hover, roll, direction_error_deg, tip_xy, tilt_deg, descent_waypoints) or None."""
        obj_xy = np.asarray(est.position[:2], float)
        d = est.half_width + self.grasp_margin
        best, blocked, warm = None, [], None
        self.plan_failure = ""
        for az in self._candidate_directions(est, variant):
            if any(abs((az - a + math.pi) % (2 * math.pi) - math.pi) < math.radians(12) for a in avoid_az):
                continue                                                          # that jaw direction already missed
            tip_xy = obj_xy - d * np.array([math.cos(az), math.sin(az)])
            target = np.array([*tip_xy, z])
            roll, sol = 0.0, None
            for _ in range(3):
                self.kin.roll = roll
                # warm start from the last solution (roll and tip move only a little); cold solve if that fails
                sol = (self.kin.track(target, sol[0] if sol is not None else (warm if warm is not None else None))
                       if (sol is not None or warm is not None) else None) or self.kin.solve_top_down(target)
                if sol is None:
                    break
                roll, err = self.kin.roll_for_azimuth(sol[0], [az], signed=True)
            if sol is None:
                continue
            self.kin.roll = roll
            sol = self.kin.track(target, sol[0]) or self.kin.solve_top_down(target)
            if sol is not None:
                warm = sol[0]
            if sol is None or sol[1] > self.max_tilt:
                continue
            ax = self.kin.jaw_axis(sol[0], roll)
            err = abs((math.atan2(ax[1], ax[0]) - az + math.pi) % (2 * math.pi) - math.pi)
            cost = abs(roll) + 0.05 * sol[1] + 5 * err
            if err >= math.radians(8):
                continue
            if best is not None and cost >= best[0]:
                continue
            down = self._line(sol[0], [*tip_xy, z], [*tip_xy, z - self.hover])
            if down is None:
                continue
            if check_collisions:
                hit = self._pad_collision(down[-1], roll, est)
                if hit:
                    blocked.append(hit)
                    continue
            best = (cost, sol[0], roll, math.degrees(err), tip_xy, sol[1], down, az)
        if best is None:
            self.plan_failure = "blocked by " + ", ".join(sorted(set(blocked))) if blocked else "unreachable"
            return None
        self.kin.roll = best[2]   # every later IK call must use the roll we chose
        self.last_az = best[7]
        return best[1], best[2], best[3], best[4], best[5], best[6]

    def _line(self, q_start, p_from, p_to):
        """IK waypoints along a straight tip path; None if any waypoint is unreachable or too tilted."""
        n = max(2, math.ceil(np.linalg.norm(np.asarray(p_to) - np.asarray(p_from)) / self.step))
        q, out, worst = np.asarray(q_start, float), [], 0.0
        for t in np.linspace(0, 1, n + 1)[1:]:
            sol = self.kin.track(np.asarray(p_from) + t * (np.asarray(p_to) - np.asarray(p_from)), q)
            if sol is None or sol[1] > self.max_tilt:
                return None
            q = sol[0]
            worst = max(worst, sol[1])
            out.append(q)
        self.last_tilt = max(self.last_tilt, worst)
        return np.array(out)

    def _full(self, q4, roll, grip_open: bool, open_value: float | None = None):
        g = (open_value if open_value is not None else self.arm.gripper_open) if grip_open else self.arm.gripper_closed
        return np.array([*q4, roll, g])

    def _tip(self) -> np.ndarray:
        return self.arm.get_ee_pose().position.copy()

    # ---- skills -----------------------------------------------------------------------
    def pick(self, args: dict) -> SkillResult:
        name = args["object"]
        arm, t0 = self.arm, self.world.data.time
        est = self.plan_locate(name)
        if est is None:
            return SkillResult.fail("pick", args, FailureCode.NOT_DETECTED, pre={f"visible({name})": (False, 1.0)})
        pre = {f"visible({name})": (True, 1.0)}
        if 2000 * est.half_width + 2 * self.grasp_margin * 1000 + 6 > self._max_gap_mm():
            return SkillResult.fail("pick", args, FailureCode.TOO_WIDE, pre=pre, pose_before=list(est.position),
                                    visual_diff=f"{name}: {2000 * est.half_width:.0f} mm across is wider than the jaws open")
        self.last_tilt = 0.0
        z_grasp = max(est.position[2] - self.grasp_drop, self.jaw_clearance + 0.004)
        z_hover = z_grasp + self.hover

        miss = self._miss.get(name)
        if miss is not None and np.linalg.norm(miss[2] - est.position[:2]) > 0.03:
            self._miss.pop(name)                             # it is somewhere else now: a new situation, not a retry
            miss = None
        variant, avoid = (miss[0], miss[1]) if miss else (0, [])
        plan = self._plan_grasp(est, z_hover, avoid_az=avoid, variant=variant)
        if plan is None and avoid:
            plan = self._plan_grasp(est, z_hover, variant=variant)       # every direction has failed once: try them again
        if plan is None or plan[4] > self.max_tilt:
            blocked = self.plan_failure.startswith("blocked")
            return SkillResult.fail("pick", args, FailureCode.COLLISION if blocked else FailureCode.IK_UNREACHABLE, pre=pre,
                                    pose_before=list(est.position),
                                    visual_diff=f"{name}: {self.plan_failure or 'cannot be reached from above'}")
        q_hover, roll, roll_err, xy, _, down = plan
        az_used = self.last_az
        pre_frame, pre_cands = getattr(self._plan_locate, "last_frame", None), getattr(self._plan_locate, "last_candidates", None)

        opening = self._opening_for(est)
        self.open_cmd = self.arm.gripper_closed + opening * (self.arm.gripper_open - self.arm.gripper_closed)
        arm.set_gripper(opening, 0.3)
        arm.move_to_joints(self._full(q_hover, roll, True, self.open_cmd))
        arm.follow_path([self._full(q, roll, True, self.open_cmd) for q in down], duration=1.2)
        arm.wait(0.2)
        arm.set_gripper(0.0, 0.7)
        arm.wait(0.6)
        up = down[::-1]
        arm.follow_path([self._full(q, roll, False) for q in [*up, q_hover]], duration=1.5)
        arm.wait(0.5)

        after = None if self.perception_only else self.locate(name)
        lifted = after is not None and after.position[2] > est.resting_z + 0.03
        near = after is not None and np.linalg.norm(after.position - self._tip()) < 0.05
        # jaws stopped by the object (a fully closed gripper means we're only pinching air or an edge)
        jaws_on_object = self.arm.get_joint_state().position[5] > self.arm.gripper_closed + 0.05
        held_truth = None if self.perception_only else bool(lifted and near and jaws_on_object)     # ground truth: sim-only, reported and compared with the scan
        scan_note = ""
        if self.scanner is not None:
            held, gone = self._verify_lift(est, jaws_on_object)
            scan_note = ", re-scan: " + ("not scanned" if gone is None else "blob gone" if gone else "still on the table")
        else:
            held = held_truth
        self.last_verdict = {"held": held, "truth": held_truth}
        post = {f"in_gripper({name})": (held, 1.0)}
        common = dict(pre=pre, post=post, pose_before=list(est.position),
                      pose_after=None if after is None else list(after.position),
                      duration=self.world.data.time - t0)
        if held:
            self._miss.pop(name, None)
            self.held = est if (self.scanner is not None or self.perception_only) else after
            self._log_label("lift", name, est, pre_frame, pre_cands)
            return SkillResult.ok("pick", args, visual_diff=f"{name} is in the gripper (tilt {self.last_tilt:.0f} deg{scan_note})", **common)
        n, tried, _ = self._miss.get(name, (0, [], None))
        self._miss[name] = (n + 1, [*tried, az_used], est.position[:2].copy())   # the next pick of it uses another jaw direction
        return SkillResult.fail("pick", args, FailureCode.GRASP_MISSED,
                                visual_diff=f"{name} was not lifted (roll error {roll_err:.0f} deg{scan_note})", **common)

    def _verify_lift(self, est: ObjectEstimate, jaws_on_object: bool):
        """(held, gone): carry the object to the home pose, which keeps the table in view, and scan again. It was lifted if the jaws are
        stopped by something and no blob is left where it stood. gone is None when the jaws closed on nothing (no scan needed)."""
        if not jaws_on_object:
            return False, None
        self.arm.move_to_joints(self._full(self.home[:4], self.home[4], False))
        self.arm.wait(0.3)
        _frame, cands = self.scanner.scan()
        top = est.position[2] + est.half_height
        # a blob at the old spot only counts if it still stands at the old height: the lifted object may hang right above it
        gone = not any(np.linalg.norm(c.centroid[:2] - est.position[:2]) < 0.025 and c.top_z < top + 0.015 for c in cands)
        return bool(gone), bool(gone)

    def _log_label(self, kind: str, name: str, est: ObjectEstimate, frame, cands, **meta) -> None:
        """Save the candidate's mask and RGB-D crop as a self-labelled example (no-op without a label log or a frame)."""
        if self.label_log is None or frame is None or not cands:
            return
        c = min(cands, key=lambda c: np.linalg.norm(c.centroid[:2] - est.position[:2]))
        if np.linalg.norm(c.centroid[:2] - est.position[:2]) < 0.03:
            self.label_log.save(kind, name, frame, c, **meta)

    def place(self, args: dict) -> SkillResult:
        container = args["container"]
        arm, t0 = self.arm, self.world.data.time
        if container not in self.world.containers:
            return SkillResult.fail("place", args, FailureCode.ERROR, Status.ABORTED, visual_diff=f"unknown container {container}")
        if self.held is None:
            return SkillResult.fail("place", args, FailureCode.ERROR, Status.ABORTED, visual_diff="nothing is in the gripper")
        name = self.held.name
        if self.perception_only:                              # the jaws are stopped by something: it is still in the gripper
            in_hand = bool(self.arm.get_joint_state().position[5] > self.arm.gripper_closed + 0.05)
        else:
            now = self.locate(name)
            in_hand = bool(now is not None and np.linalg.norm(now.position - self._tip()) < 0.05)
        pre = {f"in_gripper({name})": (in_hand, 1.0)}
        if not pre[f"in_gripper({name})"][0]:
            self.held = None
            return SkillResult.fail("place", args, FailureCode.SLIPPED, pre=pre, visual_diff=f"{name} left the gripper on the way")

        c = self.world.containers[container]
        z_release = c["rim_z"] + self.held.half_height + 0.025
        z_hover = z_release + 0.04
        self.last_tilt = 0.0
        self.kin.roll = float(arm.get_joint_targets()[4])
        # release over the centre while it is free (round fruit rolled over the rim more often when aimed elsewhere: 72/80 vs 75/80
        # full tidies, Dec 16); once something lies there, over the emptiest spot that fits, tried in order of room
        sol = down = spot = None
        for spot in self._release_spots(container, name):
            sol = self.kin.solve_top_down(np.array([*spot, z_hover]))
            if sol is None or sol[1] > self.max_tilt:
                continue
            q_hover = sol[0]
            roll = self.kin.roll
            down = self._line(q_hover, [*spot, z_hover], [*spot, z_release])
            if down is not None:
                break
        if sol is None or sol[1] > self.max_tilt:
            return SkillResult.fail("place", args, FailureCode.IK_UNREACHABLE, pre=pre, visual_diff=f"cannot hover over the {container}")
        if down is None:
            return SkillResult.fail("place", args, FailureCode.IK_UNREACHABLE, pre=pre, visual_diff=f"no path down into the {container}")

        # carry in joint space between two upright poses: a straight tip line would tilt the gripper
        # (up to max_tilt) and a ball held between flat pads rolls out of the grip when tilted
        arm.move_to_joints(self._full(q_hover, roll, False))
        arm.follow_path([self._full(q, roll, False) for q in down], duration=0.8)
        arm.set_gripper(1.0, 0.5)
        arm.wait(0.8)
        arm.follow_path([self._full(q, roll, True) for q in [*down[::-1], q_hover]], duration=1.0)
        self.held = None
        arm.wait(0.3)
        if self.world_model is not None:                      # camera only: fold the arm out of the view, look into the container
            self.recover({})
            inside = self.world_model.confirm_placed(name, container)
        else:
            inside = self.world.is_in_container(name, container)
        post = {f"inside({name}, {container})": (bool(inside), 1.0)}
        if inside:
            return SkillResult.ok("place", args, pre=pre, post=post, duration=self.world.data.time - t0,
                                  visual_diff=f"{name} is in the {container}")
        return SkillResult.fail("place", args, FailureCode.PLACED_OUTSIDE, pre=pre, post=post,
                                duration=self.world.data.time - t0, visual_diff=f"{name} landed outside the {container}")

    def _release_spots(self, container: str, name: str, need_gap: float = 0.0) -> list[np.ndarray]:
        """Where to let go over `container`, best first: the centre if the objects already inside leave `need_gap` around it, else
        a grid of spots ranked by the gap to the nearest object inside (ground-truth poses now; 1.8 replaces them by what was placed)."""
        c = self.world.containers[container]
        centre = np.asarray(c["center"], float)
        own = self.world.object_cfg[name]["_extent"]
        inside = [(p.position[:2], self.world.object_cfg[o]["_extent"]) for o, p in self.world.object_poses().items()
                  if o != name and self.world.is_in_container(o, container)]

        def gap(xy):
            return min([float(np.linalg.norm(xy - q)) - e - own for q, e in inside], default=np.inf)

        if not self.free_spot_release or c["shape"] != "box" or gap(centre) >= need_gap:
            return [centre]        # the bowl keeps the centre: its sloped wall rolls fruit out when released off-centre
        reach = (c["inner_radius"] * 0.8 if c["shape"] == "circle" else None)
        half = None if reach else np.asarray(c["inner_half"], float)
        spots = []
        for dx in np.linspace(-1, 1, 9):
            for dy in np.linspace(-1, 1, 9):
                if reach is not None:
                    if dx * dx + dy * dy > 1.0:
                        continue
                    off = np.array([dx, dy]) * max(reach - own * 0.5, 0.0)
                else:
                    off = np.array([dx, dy]) * np.maximum(half - 0.006 - 0.5 * own, 0.0)
                spots.append(centre + off)
        spots.sort(key=lambda xy: (-min(gap(xy), 0.03), float(np.linalg.norm(xy - centre))))
        return spots[:12] + [centre]

    # ---- nudge: push a blocked object into open space ------------------------------------
    def _clearance(self, xy, name: str) -> tuple[float, str]:
        """Free space (m) around an object of `name` placed at xy: the smallest gap to another object's
        footprint or to a container wall, and what that nearest thing is. Uses the other objects' current
        positions (ground truth now, perception later)."""
        own = self.world.object_cfg[name]["_extent"]
        best = (np.inf, "")
        for other, o in self.world.object_cfg.items():
            if other == name:
                continue
            e = self.locate(other)
            if e is None or any(self.world.is_in_container(other, c) for c in self.world.containers):
                continue   # objects already in a container count as part of that container
            gap = float(np.linalg.norm(np.asarray(xy) - e.position[:2])) - own - o["_extent"]
            best = min(best, (gap, other))
        for cname, c in self.world.containers.items():
            wall = 0.004
            if c["shape"] == "circle":
                gap = float(np.linalg.norm(np.asarray(xy) - c["center"])) - c["inner_radius"] - wall - own
            else:
                dx = max(abs(xy[0] - c["center"][0]) - c["inner_half"][0] - wall, 0.0)
                dy = max(abs(xy[1] - c["center"][1]) - c["inner_half"][1] - wall, 0.0)
                gap = math.hypot(dx, dy) - own
            best = min(best, (gap, cname))
        return best

    def nudge(self, args: dict) -> SkillResult:
        """Push `object` about `push` metres into the most open direction with the closed gripper, so a
        pick that was blocked by a neighbour or a container wall can be tried again.

        The closed jaws make a paddle about 50 mm wide and 14 mm thick; it goes down on the crowded side of the
        object (only 14 mm of room needed there) and sweeps toward open space at fingertip height. Directions
        are kept only if the pick planner could grasp the object where it would land (other objects where they
        are now); among those, the shortest push wins, then the most free space around the landing spot.
        """
        name = args["object"]
        arm, t0 = self.arm, self.world.data.time
        est = self.plan_locate(name)
        if est is None:
            return SkillResult.fail("nudge", args, FailureCode.NOT_DETECTED)
        p = est.position[:2].copy()
        gap0, near0 = self._clearance(p, name)
        z = self.jaw_clearance + 0.004
        back = est.half_width + 0.007 + 0.008     # paddle half-thickness + air gap behind the object
        candidates = []
        for push in (0.035, 0.05):
            for k in range(16):
                a = 2 * math.pi * k / 16
                d = np.array([math.cos(a), math.sin(a)])
                gap = self._clearance(p + push * d, name)[0]
                if gap < 0.004:
                    continue                       # would shove it into something
                moved = ObjectEstimate(name, np.array([*(p + push * d), est.position[2]]), est.yaw, est.kind,
                                       est.half_height, est.resting_z, est.half_width, est.half_length, est.fill)
                if self._plan_grasp(moved, max(est.position[2], z) + self.hover) is None:
                    continue                       # still blocked (or out of reach) over there
                candidates.append((push, -gap, a, d))
        candidates.sort(key=lambda c: (c[0], c[1]))
        tried = []
        for push, _neg_gap, a, d in candidates:
            start, end = p - back * d, p + push * d - (back - 0.008) * d
            roll, sol = 0.0, None
            for _ in range(2):                    # paddle face across the push direction
                self.kin.roll = roll
                sol = self.kin.solve_top_down(np.array([*start, z + self.hover]))
                if sol is None:
                    break
                roll, _err = self.kin.roll_for_azimuth(sol[0], [a + math.pi / 2])
            if sol is None:
                tried.append("no pose behind it")
                continue
            self.kin.roll = roll
            sol = self.kin.solve_top_down(np.array([*start, z + self.hover]))
            if sol is None or sol[1] > self.max_tilt:
                continue
            down = self._line(sol[0], [*start, z + self.hover], [*start, z])
            sweep = None if down is None else self._line(down[-1], [*start, z], [*end, z])
            if sweep is None:
                tried.append("no straight sweep")
                continue
            hit = self._pads_hit(down[-1], roll, self.arm.gripper_closed, name)
            if hit:
                tried.append(f"{hit} behind it")
                continue
            break
        else:
            why = "; ".join(sorted(set(tried))) or "no push of 3.5-5 cm would make it graspable"
            return SkillResult.fail("nudge", args, FailureCode.COLLISION, pose_before=list(est.position),
                                    visual_diff=f"cannot nudge {name}: {why}", duration=self.world.data.time - t0)

        arm.set_gripper(0.0, 0.3)
        arm.move_to_joints(self._full(sol[0], roll, False))
        arm.follow_path([self._full(q, roll, False) for q in down], duration=1.0)
        arm.follow_path([self._full(q, roll, False) for q in sweep], duration=1.6)
        arm.wait(0.3)
        up = self._line(sweep[-1], [*end, z], [*end, z + self.hover])
        if up is not None:
            arm.follow_path([self._full(q, roll, False) for q in up], duration=0.8)
        arm.wait(0.3)

        after = self.locate(name)
        moved_by = 0.0 if after is None else float(np.linalg.norm(after.position[:2] - p))
        gap1, near1 = self._clearance(after.position[:2], name) if after is not None else (gap0, near0)
        upright = after is not None and abs(after.position[2] - est.resting_z) < 0.006
        common = dict(pose_before=list(est.position), pose_after=None if after is None else list(after.position),
                      duration=self.world.data.time - t0)
        if after is not None and moved_by > 0.012 and upright:
            return SkillResult.ok("nudge", args, visual_diff=(
                f"pushed {name} {moved_by*100:.1f} cm; room {gap0*1000:.0f} -> {gap1*1000:.0f} mm "
                f"(nearest: {near1})"), **common)
        return SkillResult.fail("nudge", args, FailureCode.SLIPPED, visual_diff=(
            f"{name} moved {moved_by*100:.1f} cm, room {gap0*1000:.0f} -> {gap1*1000:.0f} mm"
            + ("" if upright else ", knocked over")), **common)

    def recover(self, args: dict) -> SkillResult:
        """Open the gripper and fold back to the home pose so nothing blocks the camera."""
        t0 = self.world.data.time
        self.arm.set_gripper(1.0, 0.3)
        self.arm.move_to_joints(np.array([*self.home[:5], self.arm.gripper_open]))
        self.held = None
        return SkillResult.ok("recover", args, duration=self.world.data.time - t0)

    def as_dict(self) -> dict:
        d = {"pick": self.pick, "place": self.place, "recover": self.recover, "nudge": self.nudge,
             "place_on": self.place_on, "place_at": self.place_at, "push_to": self.push_to}
        if hasattr(self, "separate"):
            d["separate"] = self.separate
        return d
