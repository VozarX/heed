"""Wrist-camera look at the last centimetres of a pick (row 2.12, A3).

The overhead camera puts an object within a centimetre or two of where it is; a pinch of a 9 mm pencil needs about 3 mm. Before the descent the arm moves so that the
wrist camera is straight above the expected position (the camera sits 10 cm beside the gripper axis, so the gripper is out of the way), the depth image is turned into
world points, the object is found as the blob above the table nearest to the expected position, and its centre and (for long things) its heading replace the estimate.
The correction is capped (2 cm by default); no blob, or too far away, means "keep the original estimate" with a typed note; the pick never fails because of the look.

The geometry is plain depth: nothing is learned. The camera pose comes from the arm's joint angles (on the real arm: forward kinematics plus the hand-eye calibration,
and the arm mask from rendering the arm model), exactly the inputs the sim uses. Depth noise is added so that the numbers do not rely on perfect depth.
"""
from __future__ import annotations

import dataclasses
import math

import mujoco
import numpy as np
from scipy import ndimage

from smartarm.perception.geometry import min_area_rect


class WristLook:
    def __init__(self, skills, camera: str = "wrist", height: float = 0.13, search_radius: float = 0.065, cap: float = 0.02,
                 min_height: float = 0.003, depth_noise: float = 0.0015, min_pixels: int = 12, chroma_distance: float = 0.04, seed: int = 0):
        self.sk, self.camera = skills, camera
        self.height, self.search_radius, self.cap = height, search_radius, cap
        self.min_height, self.depth_noise, self.min_pixels = min_height, depth_noise, min_pixels
        self.rng = np.random.default_rng(seed)
        self.chroma_distance = chroma_distance
        self.last_note = ""

    # -- where to put the arm so that the camera is above the object ---------------------------------------------------------
    def _camera_xy_offset(self, q5, roll: float, grip_q: float, plane_z: float) -> np.ndarray:
        """Where the camera's view line meets the height `plane_z`, relative to the tool tip (the camera may be tilted)."""
        sk, w = self.sk, self.sk.world
        m, d = w.model, sk._scratch
        d.qpos[:] = w.data.qpos
        d.qvel[:] = 0
        d.qpos[w.arm_qpos] = [*q5, roll, grip_q]
        sk._set_gripper(d, grip_q)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        cam = m.camera(self.camera).id
        pos, view = d.cam_xpos[cam], -d.cam_xmat[cam].reshape(3, 3)[:, 2]          # a MuJoCo camera looks along its -z
        along = (pos[2] - plane_z) / -view[2] if view[2] < -0.1 else 0.0
        return pos[:2] + along * view[:2] - d.site_xpos[sk.kin.site][:2]

    def _look_pose(self, est, roll: float, grip_q: float):
        sk = self.sk
        z = est.position[2] + self.height
        target = est.position[:2].copy()
        sol = None
        for _ in range(3):
            sk.kin.roll = roll
            sol = sk.kin.solve_top_down(np.array([*target, z]))
            if sol is None or sol[1] > sk.max_tilt:
                return None
            off = self._camera_xy_offset(sol[0], roll, grip_q, est.position[2])
            target = est.position[:2] - off
        sk.kin.roll = roll
        sol = sk.kin.solve_top_down(np.array([*target, z]))
        return None if sol is None or sol[1] > sk.max_tilt else sol[0]

    def _nearest_blob(self, ok, pw, est):
        lab, n = ndimage.label(ok)
        best, best_d = None, 1e9
        for i in range(1, n + 1):
            sel = lab == i
            if sel.sum() < self.min_pixels:
                continue
            c = pw[sel][:, :2].mean(axis=0)
            dist = float(np.linalg.norm(c - est.position[:2]))
            if dist < best_d:
                best, best_d = sel, dist
        return best

    # -- the look ---------------------------------------------------------------------------------------------------------------
    def __call__(self, est, roll: float, open_cmd: float):
        """(refined estimate or None, note). Moves the arm to the look pose; the caller plans the next move from wherever it is."""
        sk, w, arm = self.sk, self.sk.world, self.sk.arm
        grip_q = open_cmd
        q = self._look_pose(est, roll, grip_q)
        if q is None:
            return None, "look: pose unreachable"
        arm.move_to_joints(sk._full(q, roll, True, open_cmd))
        arm.wait(0.15)
        f = w.render(self.camera, depth=True)
        depth = f.depth.astype(float)
        depth = depth + self.rng.normal(0.0, self.depth_noise, depth.shape) * (depth / 0.25)
        K = f.intrinsics
        h, wd = depth.shape
        v, u = np.mgrid[0:h, 0:wd]
        pc = np.stack([(u - K[0, 2]) / K[0, 0] * depth, -(v - K[1, 2]) / K[1, 1] * depth, -depth], axis=-1)
        pos, R = w.camera_pose(self.camera)
        pw = pos + pc @ R.T
        arm_mask = w.render_arm_mask(self.camera)
        near = np.hypot(pw[..., 0] - est.position[0], pw[..., 1] - est.position[1]) < self.search_radius
        floor = np.array([sk._floor_under(est.position[:2])])[0]
        ok = np.isfinite(depth) & (depth > 0.03) & ~arm_mask & near & (pw[..., 2] > floor + self.min_height) & (pw[..., 2] < est.position[2] + est.half_height + 0.06)
        flat = 2 * est.half_height <= 2 * self.min_height + 1e-6          # thinner than the depth noise: depth would only see speckle
        best = None if flat else self._nearest_blob(ok, pw, est)
        how = "depth"
        if best is None:     # flatter than the depth noise (card, coin, sticky note): the colour against the table
            rgb = f.rgb.astype(float)
            ring = np.isfinite(depth) & ~arm_mask & (np.hypot(pw[..., 0] - est.position[0], pw[..., 1] - est.position[1]) < 2 * self.search_radius) & (pw[..., 2] < floor + 0.01)
            if ring.sum() > 200:
                # chromaticity, not brightness: the arm throws a shadow over the table and over the object
                table = np.median(rgb[ring], axis=0)
                chroma = rgb / (rgb.sum(axis=-1, keepdims=True) + 1e-6)
                differs = (np.linalg.norm(chroma - table / table.sum(), axis=-1) > self.chroma_distance) | (rgb.sum(axis=-1) > 1.1 * np.percentile(rgb[ring].sum(axis=-1), 75))   # lit table: the median can be in shadow
                best = self._nearest_blob(differs & near & np.isfinite(depth) & ~arm_mask & (pw[..., 2] < floor + 0.01), pw, est)
                how = "colour"
        if best is None:
            return None, "look: nothing above the table near the expected position"
        xy = pw[best][:, :2]
        if est.kind == "sphere":
            z = pw[best][:, 2]                       # a tilted camera sees more of the near side; the cap around the top is symmetric
            cap = z > np.percentile(z, 98) - 0.3 * est.half_height
            centre, yaw = (xy[cap] if how == "depth" and cap.sum() >= self.min_pixels else xy).mean(axis=0), est.yaw
        else:
            centre, t, half = min_area_rect(xy)
            yaw = est.yaw
            if est.half_length > 0 and max(half) > 1.3 * min(half):
                yaw = t if half[0] >= half[1] else t + math.pi / 2
                yaw = est.yaw + ((yaw - est.yaw + math.pi / 2) % math.pi - math.pi / 2)     # same line, the nearest of the two directions
        shift = float(np.linalg.norm(centre - est.position[:2]))
        if shift > self.cap:
            return None, f"look: blob {shift * 100:.1f} cm from the expected position (cap {self.cap * 100:.0f} cm)"
        new = dataclasses.replace(est, position=np.array([centre[0], centre[1], est.position[2]]), yaw=float(yaw))
        return new, f"look: moved {shift * 1000:.0f} mm ({how})"
