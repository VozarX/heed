"""Tier-1 skills: pick and place with plain geometry and IK, no learning.

Everything the skills know about the world comes through `locate(name)` (ground truth in simulation now,
perception later) and the ArmInterface, so the same code can drive the real arm.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from smartarm.core import FailureCode, SkillResult, Status
from smartarm.kinematics import ArmKinematics
from smartarm.skills.ground_truth import GroundTruthLocator, ObjectEstimate


class ClassicalSkills:
    def __init__(
        self,
        arm,
        locate=None,
        hover: float = 0.07,         # fingertip height above the grasp point before descending (m)
        max_tilt_deg: float = 40.0,  # refuse grasps that need the gripper tilted more than this
        step: float = 0.01,          # spacing of IK waypoints on straight tip paths (m)
        grasp_margin: float = 0.006, # fixed pad stands this far from the object's near side before the jaw closes (m)
        grasp_drop: float = 0.0,     # extra depth below the object's centre for the fingertip frame (m)
    ):
        self.arm = arm
        self.world = arm.world
        self.kin = ArmKinematics(arm.world.model)
        self.locate = locate or GroundTruthLocator(arm.world)
        self.hover, self.max_tilt, self.step, self.grasp_margin = hover, max_tilt_deg, step, grasp_margin
        self.grasp_drop = grasp_drop
        self.home = np.array(arm.cfg["arm"]["home"], float)
        self.held: ObjectEstimate | None = None
        self.open_cmd = self.arm.gripper_open
        self.last_tilt = 0.0
        self.jaw_clearance = self._measure_jaw_clearance()
        self._scratch = mujoco.MjData(arm.world.model)
        self.plan_failure = ""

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

    def _opening_for(self, est: ObjectEstimate) -> float:
        """Gripper opening (0..1) that clears the object by a few mm on both sides, no wider.

        A wide-open moving jaw swings down toward the table, so open only as far as needed. The pad gap
        grows about 70 mm per radian of gripper angle from 38 mm at 0.3 rad (measured in the scene)."""
        gap_mm = 2000 * est.half_width + 2 * self.grasp_margin * 1000 + 6
        q = 0.3 + (gap_mm - 38.0) / 70.0
        lo, hi = self.arm.gripper_closed, self.arm.gripper_open
        return float(np.clip((q - lo) / (hi - lo), 0.0, 1.0))

    def _pad_collision(self, q4, roll, est: ObjectEstimate, z_grasp_pose: bool = True) -> str:
        """Name of whatever the gripper pads would hit at the grasp pose while the jaws close, or ''.

        Checks the pose with the gripper at its opening and at a few angles on the way to the object's width,
        against everything except the object being picked (neighbouring objects, bowl, bin, table)."""
        m, d = self.world.model, self._scratch
        d.qpos[:] = self.world.data.qpos
        d.qvel[:] = 0
        q_open = self.arm.gripper_closed + self._opening_for(est) * (self.arm.gripper_open - self.arm.gripper_closed)
        q_obj = 0.3 + (2000 * est.half_width - 38.0) / 70.0
        target_body = m.body(f"obj_{est.name}").id
        for g in np.linspace(q_open, max(q_obj, self.arm.gripper_closed), 6):
            d.qpos[self.world.arm_qpos] = [*q4, roll, g]
            mujoco.mj_forward(m, d)
            for i in range(d.ncon):
                c = d.contact[i]
                for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                    if (m.geom(a).name.endswith("_pad") and m.geom_bodyid[b] != target_body and c.dist < 0.001
                            and m.geom(b).name not in ("table", "floor")):   # descent height already keeps the pads off the table
                        return m.body(m.geom_bodyid[b]).name if m.geom_bodyid[b] else m.geom(b).name or "table"
        return ""

    def _candidate_directions(self, est: ObjectEstimate) -> list[float]:
        """Signed horizontal directions the jaws may close along (the fixed pad stands on the side we come from)."""
        if est.kind == "sphere":
            # a ball can be pinched from any side: try every 45 degrees, tangent to the arm's reach first
            t = math.atan2(est.position[1], est.position[0]) + math.pi / 2
            return [t + k * math.pi / 4 for k in (0, 1, -1, 2, -2, 3, -3, 4)]
        elif est.kind == "capsule":
            base = [est.yaw + math.pi / 2]                                         # across the long axis
        else:
            base = [est.yaw, est.yaw + math.pi / 2]                                # either pair of faces
        return [b + k * math.pi for b in base for k in (0, 1)]

    def _plan_grasp(self, est: ObjectEstimate, z: float):
        """Hover pose over the object with the jaws aligned for a pinch.

        The fixed pad has to stand half the object's width plus a margin away from its centre along the jaw
        axis, so the tip position follows from the chosen jaw direction; the wrist roll that produces that
        direction depends (slightly) on the arm pose, so roll and IK are iterated. Candidate directions are
        tried and the one with the smallest wrist roll and tilt wins.
        Returns (q4, roll, direction_error_deg, tip_xy, tilt_deg) or None if no direction is reachable."""
        obj_xy = np.asarray(est.position[:2], float)
        d = est.half_width + self.grasp_margin
        best, blocked = None, []
        self.plan_failure = ""
        for az in self._candidate_directions(est):
            tip_xy = obj_xy - d * np.array([math.cos(az), math.sin(az)])
            roll, sol = 0.0, None
            for _ in range(3):
                self.kin.roll = roll
                sol = self.kin.solve_top_down(np.array([*tip_xy, z]))
                if sol is None:
                    break
                roll, err = self.kin.roll_for_azimuth(sol[0], [az], signed=True)
            if sol is None:
                continue
            self.kin.roll = roll
            sol = self.kin.solve_top_down(np.array([*tip_xy, z]))
            if sol is None or sol[1] > self.max_tilt:
                continue
            ax = self.kin.jaw_axis(sol[0], roll)
            err = abs((math.atan2(ax[1], ax[0]) - az + math.pi) % (2 * math.pi) - math.pi)
            cost = abs(roll) + 0.05 * sol[1] + 5 * err
            if err >= math.radians(8):
                continue
            low = self.kin.solve_top_down(np.array([*tip_xy, z - self.hover]))   # same pose at grasp height
            if low is not None:
                hit = self._pad_collision(low[0], roll, est)
                if hit:
                    blocked.append(hit)
                    continue
            if best is None or cost < best[0]:
                best = (cost, sol[0], roll, math.degrees(err), tip_xy, sol[1])
        if best is None:
            self.plan_failure = "blocked by " + ", ".join(sorted(set(blocked))) if blocked else "unreachable"
            return None
        self.kin.roll = best[2]   # every later IK call (the descent path) must use the roll we chose
        return best[1], best[2], best[3], best[4], best[5]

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
        est = self.locate(name)
        if est is None:
            return SkillResult.fail("pick", args, FailureCode.NOT_DETECTED, pre={f"visible({name})": (False, 1.0)})
        pre = {f"visible({name})": (True, 1.0)}
        self.last_tilt = 0.0
        z_grasp = max(est.position[2] - self.grasp_drop, self.jaw_clearance + 0.004)
        z_hover = z_grasp + self.hover

        plan = self._plan_grasp(est, z_hover)
        if plan is None or plan[4] > self.max_tilt:
            blocked = self.plan_failure.startswith("blocked")
            return SkillResult.fail("pick", args, FailureCode.COLLISION if blocked else FailureCode.IK_UNREACHABLE, pre=pre,
                                    pose_before=list(est.position),
                                    visual_diff=f"{name}: {self.plan_failure or 'cannot be reached from above'}")
        q_hover, roll, roll_err, xy, _ = plan
        down = self._line(q_hover, [*xy, z_hover], [*xy, z_grasp])
        if down is None:
            return SkillResult.fail("pick", args, FailureCode.IK_UNREACHABLE, pre=pre,
                                    pose_before=list(est.position), visual_diff=f"no upright-enough path down to {name}")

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

        after = self.locate(name)
        lifted = after is not None and after.position[2] > est.resting_z + 0.03
        near = after is not None and np.linalg.norm(after.position - self._tip()) < 0.05
        # jaws stopped by the object (a fully closed gripper means we're only pinching air or an edge)
        jaws_on_object = self.arm.get_joint_state().position[5] > self.arm.gripper_closed + 0.05
        held = bool(lifted and near and jaws_on_object)
        post = {f"in_gripper({name})": (held, 1.0)}
        common = dict(pre=pre, post=post, pose_before=list(est.position),
                      pose_after=None if after is None else list(after.position),
                      duration=self.world.data.time - t0)
        if held:
            self.held = after
            return SkillResult.ok("pick", args, visual_diff=f"{name} is in the gripper (tilt {self.last_tilt:.0f} deg)", **common)
        return SkillResult.fail("pick", args, FailureCode.GRASP_MISSED,
                                visual_diff=f"{name} was not lifted (roll error {roll_err:.0f} deg)", **common)

    def place(self, args: dict) -> SkillResult:
        container = args["container"]
        arm, t0 = self.arm, self.world.data.time
        if container not in self.world.containers:
            return SkillResult.fail("place", args, FailureCode.ERROR, Status.ABORTED, visual_diff=f"unknown container {container}")
        if self.held is None:
            return SkillResult.fail("place", args, FailureCode.ERROR, Status.ABORTED, visual_diff="nothing is in the gripper")
        name = self.held.name
        now = self.locate(name)
        pre = {f"in_gripper({name})": (bool(now is not None and np.linalg.norm(now.position - self._tip()) < 0.05), 1.0)}
        if not pre[f"in_gripper({name})"][0]:
            self.held = None
            return SkillResult.fail("place", args, FailureCode.SLIPPED, pre=pre, visual_diff=f"{name} left the gripper on the way")

        c = self.world.containers[container]
        z_release = c["rim_z"] + self.held.half_height + 0.025
        z_hover = z_release + 0.04
        self.last_tilt = 0.0
        self.kin.roll = float(arm.get_joint_targets()[4])
        sol = self.kin.solve_top_down(np.array([*c["center"], z_hover]))
        if sol is None or sol[1] > self.max_tilt:
            return SkillResult.fail("place", args, FailureCode.IK_UNREACHABLE, pre=pre, visual_diff=f"cannot hover over the {container}")
        q_hover = sol[0]
        roll = self.kin.roll
        down = self._line(q_hover, [*c["center"], z_hover], [*c["center"], z_release])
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
        inside = self.world.is_in_container(name, container)
        post = {f"inside({name}, {container})": (bool(inside), 1.0)}
        if inside:
            return SkillResult.ok("place", args, pre=pre, post=post, duration=self.world.data.time - t0,
                                  visual_diff=f"{name} is in the {container}")
        return SkillResult.fail("place", args, FailureCode.PLACED_OUTSIDE, pre=pre, post=post,
                                duration=self.world.data.time - t0, visual_diff=f"{name} landed outside the {container}")

    def recover(self, args: dict) -> SkillResult:
        """Open the gripper and fold back to the home pose so nothing blocks the camera."""
        t0 = self.world.data.time
        self.arm.set_gripper(1.0, 0.3)
        self.arm.move_to_joints(np.array([*self.home[:5], self.arm.gripper_open]))
        self.held = None
        return SkillResult.ok("recover", args, duration=self.world.data.time - t0)

    def as_dict(self) -> dict:
        return {"pick": self.pick, "place": self.place, "recover": self.recover}
