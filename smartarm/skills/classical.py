"""Tier-1 skills: pick and place with plain geometry and IK, no learning.

Everything the skills know about the world comes through `locate(name)` (ground truth in simulation now,
perception later) and the ArmInterface, so the same code can drive the real arm.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from smartarm.core import FailureCode, SkillResult, Status
from smartarm.skills.make_room import MakeRoomMixin, may_move
from smartarm.skills.placing import PlacingMixin
from smartarm.skills.push import PushMixin
from smartarm.kinematics import ArmKinematics
from smartarm.skills.ground_truth import GroundTruthLocator, ObjectEstimate


class ClassicalSkills(PlacingMixin, PushMixin, MakeRoomMixin):
    # True: when something lies at the bin's centre, release over the emptiest spot instead. Off by default: it helped the large novel objects a
    # little (placed 22 -> 24 of 28) but broke hero-task episodes (seed 404: the third block missed the bin 3 times; the old centre drop, onto
    # the blocks already there, always worked). The bin is simply small for a mug or a can; see docs/perception_v2_plan.md.
    free_spot_release = False
    bowl_spot_reach = 0.75       # release spots lie within this share of the bowl floor radius (further out, objects end up against the wall)
    bowl_free_spots = False      # 2.10: with free_spot_release, also spread objects over the flat floor of a (wide) bowl, so the next pick has room around each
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
        depth_pick=None,             # True: look for a place to grasp in the depth picture, check the grip and try another place if it failed (depth_grasp.py); None: as the arm profile says
    ):
        self.arm = arm
        self.world = arm.world
        self.dug: list = []                                   # (thing, container): lifted out to reach something below it
        self.notes: list = []                                 # sentences for the person, said with the reply
        self.kin = ArmKinematics.from_cfg(arm.world.model, arm.cfg)
        gc = arm.cfg["arm"].get("grasp") or {}
        self.grasp_cfg = gc
        self.n_ik = len(self.kin.qadr)                        # joints before the wrist roll in a full joint vector
        self.fixed_pad = bool(gc.get("fixed_pad", True))      # False: symmetric jaws, the fingertip frame stands on the object
        self.pad_suffixes = tuple(gc.get("pad_suffixes") or ("_pad",))
        self._scratch = mujoco.MjData(arm.world.model)
        self._grip_table = None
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
        self.grasp_drop = grasp_drop or float(arm.cfg["arm"].get("grasp", {}).get("grasp_drop", 0.0))
        self.home = np.array(arm.cfg["arm"]["home"], float)
        self.held: ObjectEstimate | None = None
        self.open_cmd = self.arm.gripper_open
        self.last_tilt = 0.0
        if gc.get("linked_gripper"):
            self._grip_table = self._build_grip_table()
        self.jaw_clearance = self._measure_jaw_clearance()
        wl = self.grasp_cfg.get("wrist_look") or {}
        self.wrist_look = None
        if wl.get("enabled"):
            from smartarm.perception.wrist_look import WristLook
            self.wrist_look = WristLook(self, **{k: v for k, v in wl.items() if k != "enabled"})
        tp = {"max_height": 0.015, "margin": 0.011, "close_s": 0.7, "carry_speed": 0.33, "carry_speed_flat": 0.15, "flat_height": 0.006, "carry_speed_small": 0.5, "small_height": 0.025, "release_lower": 0.02, **(self.grasp_cfg.get("table_pinch") or {})}
        self.table_pinch = tp if self.grasp_cfg.get("table_pinch", True) is not False else None
        self.plan_failure = ""
        self.depth_pick = bool(gc.get("depth_pick", False)) if depth_pick is None else bool(depth_pick)
        self._looker = next((x for x in (scanner, plan_locate) if hasattr(x, "_discover")), None)     # who takes the depth picture
        self.outliner = self.real_depth = None                # what draws the outlines (perception/eyes.py; None: the quick stand-in) and a real camera's errors, for the depth pick
        self._script_next: set[str] = set()                   # objects the depth pick has just failed on: the next pick of them goes the old way
        self.held_off, self.held_up = np.zeros(2), 0.0        # where the object's middle lies from the fingertips (plane, at jaw direction last_az), and how far the fingertips are above it
        self.last_depth: dict = {}

    def holding(self) -> str | None:
        """Name of the object the gripper holds, or None (the dossier's gripper precondition)."""
        return self.held.name if self.held is not None else None

    def can_reach(self, est) -> bool:
        """Is the object out of the arm's reach altogether? Plans the way `pick` does (same hover height) without moving. A plan that fails because
        a neighbour is in the way counts as reachable: that is `pick`'s COLLISION case, which has its own recovery (nudge)."""
        roll, fail, az = self.kin.roll, self.plan_failure, self.last_az
        try:
            thin = self.table_pinch and 2 * est.half_height <= self.table_pinch["max_height"]
            floor = self._floor_under(est.position[:2])
            z_grasp = (self.jaw_clearance + self.table_pinch["margin"] + floor) if thin else max(est.position[2] - self.grasp_drop, self.jaw_clearance + 0.004 + floor)
            plan = self._plan_grasp(est, z_grasp + self.hover)
            if plan is not None and plan[4] <= self.max_tilt:
                return True
            return bool(self.plan_failure.startswith("blocked"))
        finally:
            self.kin.roll, self.plan_failure, self.last_az = roll, fail, az

    # ---- what is known about the objects: from the simulator's list, or (things set) only from what the camera has seen ----
    things = None                # perception/things.py Sight
    trust_fingers = False      # carry on straight to the target when the fingers clearly hold something of the right width; the look after the release checks both steps
    unsure = False             # the last pick lost the object from sight: open the hand only over the place it came from
    origin = None              # where the thing in the hand was picked up (table coordinates)
    full_above = 0.010         # what would stand this far above the rim (m) falls out: then the container is full
    on_step = None               # on_step(box, **facts): where the pick is now ("fingers", "gone"), for a display
    on_grasp = None              # on_grasp(name, grasp, try number): called when the depth pick has chosen a grip, for a display

    def _names(self):
        return list(self.world.object_cfg) if self.things is None else self.things.names()

    def _size(self, name: str) -> dict:
        """{"_extent": radius of its footprint, "_rest_z": height of its middle when it lies on the table} (m)."""
        return self.world.object_cfg[name] if self.things is None else self.things.size(name)

    def plan_locate(self, name: str):
        """Target pose for planning: perception if one was given, else the same source as `locate`."""
        return (self._plan_locate or self.locate)(name)

    # ---- geometry ---------------------------------------------------------------------
    def _gap_mm(self, q: float) -> float:
        """Pad-to-pad gap (mm) at gripper joint value q, from the arm profile's `gap_mm` line or `gap_curve` table."""
        gc = self.grasp_cfg
        if gc.get("gap_curve"):
            qs, mm = np.array(gc["gap_curve"], float).T
            return float(np.interp(q, qs, mm))
        g = gc["gap_mm"]
        return float(g["mm0"] + g["mm_per_rad"] * (q - g["q0"]))

    def _q_for_gap(self, gap_mm: float) -> float:
        gc = self.grasp_cfg
        if gc.get("gap_curve"):
            qs, mm = np.array(gc["gap_curve"], float).T
            o = np.argsort(mm)
            return float(np.interp(gap_mm, mm[o], qs[o]))
        g = gc["gap_mm"]
        return float(g["q0"] + (gap_mm - g["mm0"]) / g["mm_per_rad"])

    def _build_grip_table(self):
        """A gripper with coupled joints (the 2F-85's four-bar fingers) only follows its driver joint through the simulator's constraints, so
        writing the driver alone into a scratch state leaves the fingers where they were. Close it step by step on a scratch copy and keep
        the finger joint values against the command."""
        w, m = self.world, self.world.model
        prefix = self.grasp_cfg.get("gripper_body_prefix") or "gripper"
        adr = [int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.body(m.jnt_bodyid[j]).name.startswith(prefix)]
        d = mujoco.MjData(m)
        d.qpos[:] = w.data.qpos
        d.ctrl[:] = w.data.ctrl
        mujoco.mj_forward(m, d)
        qs = np.linspace(self.arm.gripper_open, self.arm.gripper_closed, 9)
        rows = []
        for q in qs:
            d.ctrl[w.arm_act[-1]] = q * np.atleast_1d(w.ctrl_scale)[-1]
            for _ in range(int(0.8 / m.opt.timestep)):
                mujoco.mj_step(m, d)
            rows.append(d.qpos[adr].copy())
        return qs, np.array(rows), adr

    def _set_gripper(self, d, g: float) -> None:
        """Write gripper command g (as a joint value) into scratch data d, including the coupled finger joints."""
        d.qpos[self.world.arm_qpos[-1]] = g
        if self._grip_table is not None:
            qs, rows, adr = self._grip_table
            o = np.argsort(qs)
            for k, a in enumerate(adr):
                d.qpos[a] = np.interp(g, qs[o], rows[o, k])

    def _measure_jaw_clearance(self) -> float:
        """How far the lowest point of the gripper hangs below the fingertip frame when pointing straight down."""
        m, d, kin = self.world.model, self.kin.data, self.kin
        gc = self.grasp_cfg
        sol = kin.solve_top_down(np.array(gc.get("probe", [0.2, 0.0, 0.10]), float), prefer_upright=True)
        kin.data.qpos[kin.qadr] = sol[0]
        kin.data.qpos[kin.roll_adr] = 0.0
        self._set_gripper(kin.data, self.arm.gripper_open)    # open jaws: the moving jaw is the one that can hang lowest
        mujoco.mj_kinematics(m, d)
        bodies, prefix = gc.get("clearance_bodies"), gc.get("gripper_body_prefix")
        lowest = np.inf
        for g in range(m.ngeom):
            body = m.body(m.geom_bodyid[g]).name
            if bodies is not None:
                if body not in bodies or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
            elif not body.startswith(prefix or "gripper") or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                lowest = min(lowest, float((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min()))
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                corners = np.array([[sx * m.geom_size[g][0], sy * m.geom_size[g][1], sz * m.geom_size[g][2]]
                                    for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
                lowest = min(lowest, float((corners @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min()))
            else:
                lowest = min(lowest, float(d.geom_xpos[g][2] - m.geom_rbound[g]))      # bounding sphere: conservative for capsules and spheres
        return max(float(d.site_xpos[kin.site][2] - lowest), float(gc.get("min_clearance", 0.009)))  # SO-101: the pads reach 8 mm past the fingertip frame

    def _jaws_stopped(self) -> bool:
        """Something stops the closing jaws: the gripper is not fully closed (closed may be the lower or the higher joint value)."""
        return bool(abs(self.arm.get_joint_state().position[-1] - self.arm.gripper_closed) > 0.05)

    def _max_gap_mm(self) -> float:
        """Widest pad gap the gripper can open to (see `_gap_mm`)."""
        return self._gap_mm(self.arm.gripper_open)

    def _floor_under(self, xy) -> float:
        """Height of a container floor under this point (0 on the table): something lying in the bowl or the bin is grasped higher, or the pads would
        dig into the floor. Container geometry is static scene knowledge, not an object's ground-truth pose."""
        for c in self.world.containers.values():
            d = np.asarray(xy, float) - c["center"]
            inside = (float(np.linalg.norm(d)) < c["inner_radius"]) if c["shape"] == "circle" else bool(np.all(np.abs(d) < c["inner_half"]))
            if inside:
                return float(c["floor_z"])
        return 0.0

    def _opening_for(self, est: ObjectEstimate) -> float:
        """Gripper opening (0..1) that clears the object by a few mm on both sides, no wider.

        A wide-open moving jaw swings down toward the table, so open only as far as needed. The pad gap
        grows about 70 mm per radian of gripper angle from 38 mm at 0.3 rad (measured in the scene)."""
        gap_mm = 2000 * est.half_width + (2 * self.grasp_margin * 1000 + 6 if getattr(est, "open_extra", None) is None else 1000 * est.open_extra)
        q = self._q_for_gap(gap_mm)
        lo, hi = self.arm.gripper_closed, self.arm.gripper_open
        return float(np.clip((q - lo) / (hi - lo), 0.0, 1.0))

    def _pads_hit(self, q4, roll, grip_q: float, exclude: str) -> str:
        """What the gripper pads would touch at this arm pose (scene as it is now), ignoring the object
        `exclude`, the table and the floor; '' if nothing. Runs on a scratch copy of the simulation state."""
        if self.things is not None:                          # no simulator to ask: the depth grasp finder has checked the neighbours in the picture
            return ""
        m, d = self.world.model, self._scratch
        d.qpos[:] = self.world.data.qpos
        d.qvel[:] = 0
        d.qpos[self.world.arm_qpos] = [*q4, roll, grip_q]
        self._set_gripper(d, grip_q)
        mujoco.mj_forward(m, d)
        skip = m.body(f"obj_{exclude}").id if exclude else -1
        for i in range(d.ncon):
            c = d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if (m.geom(a).name.endswith(self.pad_suffixes) and m.geom_bodyid[b] != skip and c.dist < 0.001
                        and m.geom(b).name not in ("table", "floor", "bowl_floor", "bin_floor")):   # descent height keeps the pads off the table (and off a container floor)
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
        q_obj = self._q_for_gap(2000 * est.half_width)
        q_obj = float(np.clip(q_obj, min(self.arm.gripper_open, self.arm.gripper_closed), max(self.arm.gripper_open, self.arm.gripper_closed)))
        target = self._target_body(est)
        for g in np.linspace(q_open, q_obj, 6):
            hit = self._pads_hit(q4, roll, g, target)
            if hit:
                return hit
        return ""

    wall_aware = True            # 2.10: inside a container, also try jaw directions every `wall_step_deg` degrees (the pad check keeps only those that clear the walls)
    wall_step_deg = 15.0

    def _candidate_directions(self, est: ObjectEstimate, variant: int = 0) -> list[float]:
        """Signed horizontal directions the jaws may close along (the fixed pad stands on the side we come from). Inside a container the usual ones come first,
        then (wall_aware) every wall_step_deg degrees: the usual 2-4 directions are the ones that are tidy for the object, the others are the ones that fit in the container."""
        base = self._candidate_directions_table(est, variant)
        if self.wall_aware and self._floor_under(est.position[:2]) > 0:
            k = int(round(360.0 / self.wall_step_deg))
            extra = [math.radians(self.wall_step_deg * i) - math.pi for i in range(k)]
            base = base + [a for a in extra if all(abs((a - b + math.pi) % (2 * math.pi) - math.pi) > math.radians(self.wall_step_deg / 2) for b in base)]
        return base

    def _candidate_directions_table(self, est: ObjectEstimate, variant: int = 0) -> list[float]:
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
        d = est.half_width + self.grasp_margin if self.fixed_pad else 0.0     # symmetric jaws: no side offset
        period = 2 * math.pi if self.fixed_pad else math.pi
        best, blocked, warm, tried_az = None, [], None, []
        self.plan_failure = ""
        for az in self._candidate_directions(est, variant):
            if any(abs((az - a + period / 2) % period - period / 2) < math.radians(12) for a in avoid_az):
                continue                                                          # that jaw direction already missed
            if not self.fixed_pad:
                if any(abs((az - a + period / 2) % period - period / 2) < math.radians(1) for a in tried_az):
                    continue                                                      # the same pair of faces from the other side
                tried_az.append(az)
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
                roll, err = self.kin.roll_for_azimuth(sol[0], [az], signed=self.fixed_pad)
            if sol is None:
                continue
            self.kin.roll = roll
            sol = self.kin.track(target, sol[0]) or self.kin.solve_top_down(target)
            if sol is not None:
                warm = sol[0]
            if sol is None or sol[1] > self.max_tilt:
                continue
            ax = self.kin.jaw_axis(sol[0], roll)
            err = abs((math.atan2(ax[1], ax[0]) - az + period / 2) % period - period / 2)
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
        self.held_off, self.held_up, self.origin = np.zeros(2), 0.0, None
        model = self.world_model
        box = (getattr(model, "believed", None) or {}).get(args["object"])
        r = self._pick_from(args, box) if box is not None and args["object"] not in self._names() else self._pick(args)
        if r.succeeded and self.world_model is not None:
            self.world_model.taken(args["object"])
        return r

    # ---- out of a container ------------------------------------------------------------------------------------------
    def _pick_contained(self, name: str, find) -> SkillResult:
        """The depth grasp finder on what the camera sees in the container; the thing taken as one box only where that finds no grip."""
        if self.depth_pick:
            r = self._pick_by_depth(name, {"object": name}, find=find)
            if r is not None and r.succeeded:
                return r
            self.recover({})
        got = find()
        if got is None:
            return SkillResult.fail("pick", {"object": name}, FailureCode.GRASP_MISSED, visual_diff=f"{name} was not lifted")
        kept = self._plan_locate
        self._plan_locate = lambda _n: got[1]
        try:
            return self._pick_as_box({"object": name})
        finally:
            self._plan_locate = kept

    def _pick_from(self, args: dict, box: str, covers: int = 3) -> SkillResult:
        """Take something out of a container. What lies on it is lifted out to the table first (noted in `dug`, to go back afterwards)."""
        from smartarm.perception.locator import estimate_from_candidate
        name, model, t0 = args["object"], self.world_model, self.world.data.time
        tried: list = []
        fail = lambda why, code=FailureCode.NOT_DETECTED: SkillResult.fail("pick", args, code, visual_diff=why, duration=self.world.data.time - t0)  # noqa: E731
        for _ in range(covers + 1):
            self.recover({})
            if name in self._names():                          # it has come out (with what was lifted off it, or it was that)
                return self._pick(args)
            _, table, _ = model.snapshot()
            self.over_all = max((float(c.top_z) for c in table), default=0.0) + 0.025      # come out above everything that stands on the table
            if model.find_in(name, box) is not None:
                def find(name=name):
                    c = model.find_in(name, box)
                    return None if c is None else (c, model.inside_estimate(name))
                r = self._pick_contained(name, find)
                r.args = args
                if r.succeeded:
                    r.visual_diff = f"{name} is out of the {box}"
                return r
            cover = model.cover_of(name, box, tried)
            if cover is None:
                return fail(f"I put {name} into the {box} but cannot find it there")
            if len(tried) >= covers:
                break
            c, other = cover
            tried.append(np.asarray(c.centroid[:2], float))
            if not may_move(other):
                return fail(f"{name} lies under {other}, which I do not move", FailureCode.COLLISION)
            if not self._lift_out(other, c, box, target=name):
                return fail(f"{name} lies under {other}, which I could not lift out of the {box}", FailureCode.COLLISION)
        return fail(f"{name} is still under other things in the {box}", FailureCode.COLLISION)

    def _lift_out(self, name: str, cover, box: str, target: str) -> bool:
        """Lift a covering thing out of the container and set it down on the table beside it."""
        from smartarm.perception.locator import estimate_from_candidate
        model, where = self.world_model, np.asarray(cover.centroid[:2], float)

        def find():
            _f, _t, contents = model.snapshot()
            c = min(contents[box], key=lambda c: np.linalg.norm(c.centroid[:2] - where), default=None)
            if c is None or np.linalg.norm(c.centroid[:2] - where) > 0.025:
                return None
            return c, estimate_from_candidate(name, c, model.locator.last_plane)
        was = dict(model.believed)
        self.recover({})
        before = set(self._names())
        if not self._pick_contained(name, find).succeeded:
            return False
        k = self.world.containers[box]
        centre = np.asarray(k["center"], float)
        off = float(k.get("inner_radius") or np.hypot(*k["inner_half"])) + self._size(name)["_extent"] + 0.02
        held, pre, slipped = self._held_ready({"object": name}, "make_room")
        if slipped or self._set_down({"object": name}, held, pre, self.world.data.time, near=centre, away=(centre, off)) is not None:
            return False
        self.recover({})
        out = set(self._names()) - before                     # what really came out, whatever it was called in there
        for n in out:
            model.taken(n)
            if n != target:
                self.dug.append((n, box))
        if name not in out and name != target and name in was:        # something else came up under that name: what it was called is still where it was
            model.believed[name] = was[name]
        if not out:
            self.notes.append(f"I lifted something out of the {box} and set it down beside it.")
        return True

    def _pick(self, args: dict) -> SkillResult:
        name = args["object"]
        if self.depth_pick:
            if name in self._script_next:
                self._script_next.discard(name)
            else:
                r = self._pick_by_depth(name, args)
                if r is not None:
                    return r
        return self._pick_as_box(args)

    def _eyes(self):
        """What takes the depth picture and finds the outlines in it."""
        from smartarm.perception import GenericLocator
        from smartarm.perception.outlines import TableColour
        return self._looker or GenericLocator(self.world, use_reference=False, outliner=self.outliner or TableColour(), real_depth=self.real_depth)

    def _look_at(self, name: str):
        """(outline, frame, disc) of an object now, arm at home; None when it is not seen on the table."""
        est = self.plan_locate(name)
        if est is None or self._floor_under(est.position[:2]) > 0:
            return None
        frame, cands, disc = self._eyes()._discover()
        near = [(float(np.linalg.norm(c.points[:, :2] - est.position[:2], axis=1).min()), i) for i, c in enumerate(cands)]
        d, i = min(near, default=(1.0, 0))
        return None if d > 0.02 else (cands[i].mask, frame, disc)

    def _pick_by_depth(self, name: str, args: dict, tries: int = 3, find=None) -> SkillResult | None:
        """Pick with the depth grasp finder and the grip check. None: it has nothing to offer here (the object lies in a container, or the depth picture shows
        nothing to grasp), so the old way is tried. find() -> (cluster, estimate) or None: for a thing inside a container."""
        from smartarm.skills.depth_grasp import CheckedPick
        arm, t0 = self.arm, self.world.data.time
        looker = self._eyes()
        if np.abs(arm.get_joint_targets()[:self.n_ik + 1] - self.home[:self.n_ik + 1]).max() > 0.05:
            self.recover({})                                   # the arm must not hide the table
        first: dict = {}
        if self.things is not None:
            self.things.handled = name

        def look(quick=False):
            frame, cands, disc = looker._discover(quick) if quick else looker._discover()
            return frame, disc, cands

        def locate(_name):
            if find is not None:
                _frame, disc, _cands = look()
                got = find()
                if got is None:
                    return None
                c, est = got
                first.setdefault("est", est)
                self.origin = np.asarray(est.position[:2], float)
                first.update(now=est, frame=_frame, cands=[c])
                return c.mask, _frame, disc
            est = self.plan_locate(name)
            if est is None or self._floor_under(est.position[:2]) > 0:
                return None
            frame, disc, cands = look()
            near = [(float(np.linalg.norm(c.points[:, :2] - est.position[:2], axis=1).min()), c) for c in cands]
            d, c = min(near, key=lambda v: v[0], default=(1.0, None))
            if d > 0.02:
                return None
            first.setdefault("est", est)
            self.origin = np.asarray(est.position[:2], float)
            first.update(now=est, frame=frame, cands=cands)
            return c.mask, frame, disc

        kept = self._plan_locate, self.scanner

        def on_table(_name):
            est = self.plan_locate(name)
            return est is not None and est.position[2] < est.resting_z + 0.03

        cp = CheckedPick(self, locate, tries=tries, on_table=on_table)
        self.scanner = None                                    # CheckedPick looks for itself
        try:
            r = cp.pick(name, lambda: look(quick=hasattr(looker, "outliner"))[:2])
        finally:
            self._plan_locate, self.scanner = kept
        self.last_depth = dict(r, log=cp.log)
        if not cp.log and r["why"] == "BLOCKED":              # nothing has been touched yet: the caller can make room first
            return SkillResult.fail("pick", args, FailureCode.COLLISION, visual_diff=f"its neighbours leave no room for the fingers around {name}", pre={f"visible({name})": (True, 1.0)},
                                    duration=self.world.data.time - t0)
        if not cp.log:
            return None
        est, common = first["est"], dict(pre={f"visible({name})": (True, 1.0)}, pose_before=list(first["est"].position), duration=self.world.data.time - t0)
        after = None if self.perception_only else self.locate(name)
        truth = None if after is None else bool(after.position[2] > est.resting_z + 0.03 and np.linalg.norm(after.position - self._tip()) < 0.15)
        self.last_verdict = {"held": r["said"], "truth": truth}
        post = {f"in_gripper({name})": (bool(r["said"]), 1.0)}
        if r["said"]:
            g, obj = cp.finder.chosen, first["now"]
            self.held_off = np.asarray(obj.position[:2], float) - np.array([g.x, g.y])
            self.held_up = float(g.low + cp.finder.jaws.hang(g.width) - obj.position[2])
            self.held = after if after is not None and self.scanner is None else obj
            self._log_label("lift", name, obj, first["frame"], first["cands"])
            return SkillResult.ok("pick", args, visual_diff=f"{name} is in the gripper (depth grasp, try {r['tries']})", post=post, **common)
        self._script_next.add(name)
        return SkillResult.fail("pick", args, FailureCode.GRASP_MISSED, visual_diff=f"{name} was not lifted ({len(cp.log)} depth grasps tried)", post=post, **common)

    def _in_hand(self, now) -> bool:
        """Is the object (its true or seen pose `now`) at the fingertips, given where it was grasped?"""
        return bool(now is not None and np.linalg.norm(now.position - self._tip()) < 0.05 + math.hypot(*self.held_off, self.held_up))

    def _pick_as_box(self, args: dict) -> SkillResult:
        """The scripted pick: the object is taken for one box (or one grasp of the depth finder, `est.grasp_z`), held across its middle."""
        name = args["object"]
        arm, t0 = self.arm, self.world.data.time
        est = self.plan_locate(name)
        if est is None:
            return SkillResult.fail("pick", args, FailureCode.NOT_DETECTED, pre={f"visible({name})": (False, 1.0)})
        pre = {f"visible({name})": (True, 1.0)}
        if est.grasp_z is None and 2000 * est.half_width + 2 * self.grasp_margin * 1000 + 6 > self._max_gap_mm():      # a grasp finder has checked the width where the jaws close
            return SkillResult.fail("pick", args, FailureCode.TOO_WIDE, pre=pre, pose_before=list(est.position),
                                    visual_diff=f"{name}: {2000 * est.half_width:.0f} mm across is wider than the jaws open")
        self.last_tilt = 0.0
        thin = self.table_pinch and 2 * est.half_height <= self.table_pinch["max_height"]
        if est.grasp_z is not None:
            z_grasp = est.grasp_z
        elif thin:      # table pinch: pad edges 1 mm above the table, below the object's equator, so the closing pads lift it instead of pushing it down
            z_grasp = self.jaw_clearance + self.table_pinch["margin"] + self._floor_under(est.position[:2])
        else:
            z_grasp = max(est.position[2] - self.grasp_drop, self.jaw_clearance + 0.004 + self._floor_under(est.position[:2]))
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
        if est.grasp_z is not None:                            # the direction the jaws really point in, not the same line the other way round: placing turns the wrist back to it
            ax = self.kin.jaw_axis(down[-1], roll)
            self.last_az = math.atan2(ax[1], ax[0])
        az_used = self.last_az
        pre_frame, pre_cands = getattr(self._plan_locate, "last_frame", None), getattr(self._plan_locate, "last_candidates", None)

        opening = self._opening_for(est)
        self.open_cmd = self.arm.gripper_closed + opening * (self.arm.gripper_open - self.arm.gripper_closed)
        arm.set_gripper(opening, 0.3)
        self.last_look = ""
        if self.wrist_look is not None and not self.perception_only and est.grasp_z is None:       # A3: look from above and re-fit x, y and heading before the descent
            new, self.last_look = self.wrist_look(est, roll, self.open_cmd)
            if new is not None:
                plan2 = self._plan_grasp(new, z_hover, avoid_az=avoid, variant=variant)
                if plan2 is not None and plan2[4] <= self.max_tilt:
                    est, (q_hover, roll, roll_err, xy, _, down), az_used = new, plan2, self.last_az
                else:
                    self.last_look += " (re-plan failed: kept the first plan)"
        arm.move_to_joints(self._full(q_hover, roll, True, self.open_cmd))
        arm.follow_path([self._full(q, roll, True, self.open_cmd) for q in down], duration=1.2)
        arm.wait(0.2)
        self.grip_z = float(self._tip()[2])                      # to put down again what the fingers close on, whatever it is
        arm.set_gripper(0.0, self.table_pinch["close_s"] if thin else 0.7)
        arm.wait(0.6)
        up = down[::-1]
        self._held_thin = bool(thin)
        self._held_scale = self._carry_scale(est)
        with self._carry_speed(self._held_scale):
            arm.follow_path([self._full(q, roll, False) for q in [*up, q_hover]], duration=1.5)
        arm.wait(0.5)

        after = None if self.perception_only else self.locate(name)
        lifted = after is not None and after.position[2] > est.resting_z + 0.03
        near = after is not None and np.linalg.norm(after.position - self._tip()) < 0.05
        # jaws stopped by the object (a fully closed gripper means we're only pinching air or an edge)
        jaws_on_object = self._jaws_stopped()
        held_truth = None if self.perception_only else bool(lifted and near and jaws_on_object)     # ground truth: sim-only, reported and compared with the scan
        scan_note = ""
        if self.scanner is not None:
            with self._carry_speed(self._held_scale):          # the carry to the home pose throws a thinly pinched object out just as the carry to the container does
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
        self.arm.move_to_joints(self._full(self.home[:self.n_ik], self.home[self.n_ik], False))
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

    def _carry_scale(self, est) -> float:
        tp = self.table_pinch
        if not tp:
            return 1.0
        h = 2 * est.half_height
        if h <= tp["flat_height"]:
            return float(tp["carry_speed_flat"])
        if h <= tp["max_height"]:
            return float(tp["carry_speed"])
        ball = est.kind == "sphere" or (est.half_length > 0 and est.half_length < 1.3 * est.half_width and est.half_height > 0.7 * est.half_width)
        return float(tp["carry_speed_small"]) if (ball and h <= tp["small_height"]) else 1.0     # a small ball sits loosely between the pads and is thrown out by a fast carry

    def _carry_speed(self, scale: float):
        """Slow joint speed while a thinly pinched object (pencil, card, coin) is in the jaws: a fast carry throws it out of the grip; discs under 6 mm need it slower still."""
        import contextlib
        arm, slow = self.arm, scale < 1.0

        @contextlib.contextmanager
        def cm():
            old = arm.max_joint_speed
            if slow:
                arm.max_joint_speed = old * scale
            try:
                yield
            finally:
                arm.max_joint_speed = old
        return cm()

    def place(self, args: dict) -> SkillResult:
        with self._carry_speed(getattr(self, "_held_scale", 1.0)):
            return self._place(args)

    def _place(self, args: dict) -> SkillResult:
        container = args["container"]
        arm, t0 = self.arm, self.world.data.time
        if container not in self.world.containers:
            return SkillResult.fail("place", args, FailureCode.ERROR, Status.ABORTED, visual_diff=f"unknown container {container}")
        if self.held is None:
            return SkillResult.fail("place", args, FailureCode.ERROR, Status.ABORTED, visual_diff="nothing is in the gripper")
        name = self.held.name
        if self.perception_only:                              # the jaws are stopped by something: it is still in the gripper
            in_hand = bool(self._jaws_stopped())
        else:
            now = self.locate(name)
            in_hand = self._in_hand(now)
        pre = {f"in_gripper({name})": (in_hand, 1.0)}
        if not pre[f"in_gripper({name})"][0]:
            self.held = None
            return SkillResult.fail("place", args, FailureCode.SLIPPED, pre=pre, visual_diff=f"{name} left the gripper on the way")

        c = self.world.containers[container]
        z_release = c["rim_z"] + self.held.half_height + self.held_up + 0.025
        if getattr(self, "_held_thin", False):
            z_release -= float(self.table_pinch["release_lower"])     # a thin object falls the shortest way: it hangs 1.5 cm below the pads and a fast landing goes through the thin floor
        z_hover = z_release + 0.04
        if self.trust_fingers:                                # straight from where it was picked up: above everything that stands on the way
            high = max(z_hover, self.over_all + self.held.half_height + self.held_up)
            s = self.kin.solve_top_down(np.array([*c["center"], high]))
            z_hover = high if s is not None and s[1] <= self.max_tilt else z_hover
        self.last_tilt = 0.0
        self.kin.roll = float(arm.get_joint_targets()[self.n_ik])
        # release over the centre while it is free (round fruit rolled over the rim more often when aimed elsewhere: 72/80 vs 75/80
        # full tidies, Dec 16); once something lies there, over the emptiest spot that fits, tried in order of room
        sol = down = spot = None
        spots = self._release_spots(container, name)
        if not spots:                                         # nothing is let go: `recover` puts it back on the table
            return SkillResult.fail("place", args, FailureCode.CONTAINER_FULL, pre=pre, visual_diff=f"the {container} is full: {name} would lie above its rim and fall out",
                                    retry_suggestion=f"another container for {name}, or take something out of the {container} first")
        for spot in spots:
            sol = self.kin.solve_top_down(np.array([*spot, z_hover]))
            if sol is None or sol[1] > self.max_tilt:
                continue
            q_hover = sol[0]
            roll = self.kin.roll
            if np.linalg.norm(self.held_off) > 0.015:          # held by one end: bring the object's middle over the spot, not the fingertips
                for _ in range(2):
                    self.kin.roll, _err = self.kin.roll_for_azimuth(sol[0], [self.last_az], near=self.kin.roll, signed=True)
                    s2 = self.kin.solve_top_down(np.array([*(spot - self.held_off), z_hover]))
                    if s2 is None or s2[1] > self.max_tilt:
                        break
                    sol = s2
                else:
                    q_hover, roll, spot = sol[0], self.kin.roll, spot - self.held_off
                self.kin.roll = roll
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
        thin = getattr(self, "_held_thin", False)
        arm.set_gripper(1.0, 2.0 if thin else 0.5)               # a thin object is let go slowly: pads that spring open squirt it into the floor
        arm.wait(2.3 if thin else 0.8)
        arm.follow_path([self._full(q, roll, True) for q in [*down[::-1], q_hover]], duration=1.0)
        self.held = None
        arm.wait(0.3)
        if self.world_model is not None:                      # camera only: fold the arm out of the view, look into the container
            self.world_model.dropped = np.asarray(spot, float)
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
        own = self._size(name)["_extent"]
        if self.things is not None and self.world_model is not None:      # camera only: by how high the contents stand in the last look
            spot, above = self.world_model.free_spot(container, own)
            return [] if above > self.full_above else [spot] if np.allclose(spot, centre) else [spot, centre]
        inside = [] if self.things is not None else [(p.position[:2], self.world.object_cfg[o]["_extent"]) for o, p in self.world.object_poses().items()
                  if o != name and self.world.is_in_container(o, container)]

        def gap(xy):
            return min([float(np.linalg.norm(xy - q)) - e - own for q, e in inside], default=np.inf)

        if not self.free_spot_release or (c["shape"] != "box" and not self.bowl_free_spots) or gap(centre) >= need_gap:
            return [centre]        # the bowl keeps the centre: its sloped wall rolls fruit out when released off-centre
        reach = (c["floor_radius"] * self.bowl_spot_reach if c["shape"] == "circle" else None)      # on the flat floor only: the slope would roll it out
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
        """Open the gripper and fold back to the home pose so nothing blocks the camera. What the gripper still holds is put down on the table first:
        opening it up here would drop it from the carrying height (Dec 28: a block fell 19 cm)."""
        t0 = self.world.data.time
        held, pre, slipped = self._held_ready(args, "recover") if self.held is not None else (None, {}, None)
        if held is not None and not slipped:
            self._set_down(args, held, pre, t0, near=self.origin)          # back where it came from, not under the hand in its rest position, where the camera cannot see it
        elif self._holds_something() or self.unsure:
            self._set_down_unknown(args, t0)
        self.unsure = False
        self.arm.set_gripper(1.0, 0.3)
        self.arm.move_to_joints(np.array([*self.home[:self.n_ik + 1], self.arm.gripper_open]))
        self.held = None
        return SkillResult.ok("recover", args, duration=self.world.data.time - t0)

    def as_dict(self) -> dict:
        d = {"pick": self.pick, "place": self.place, "recover": self.recover, "nudge": self.nudge,
             "place_on": self.place_on, "place_at": self.place_at, "push_to": self.push_to, "make_room": self.make_room}
        if hasattr(self, "separate"):
            d["separate"] = self.separate
        return d
