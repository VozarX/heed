"""End-to-end check of Phase 0: build the world, drive the arm through ArmInterface, look through both cameras.

Headless Linux:  xvfb-run -a env MUJOCO_GL=glfw python scripts/smoke_test.py
Windows / macOS: python scripts/smoke_test.py
Saves images to output/ and exits non-zero if a check fails.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from smartarm.config import REPO_ROOT
from smartarm.hardware.sim_arm import SimArm
from smartarm.kinematics import ArmKinematics

OUT = REPO_ROOT / "output"
failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        failures.append(what)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    with SimArm() as arm:
        world = arm.world
        home = np.array(world.cfg["arm"]["home"])

        print("scene")
        poses = world.object_poses()
        check(len(poses) == 6, "six objects in the scene")
        check(all(p.position[2] < 0.05 for p in poses.values()), "all objects rest on the table")
        check(not any(world.tidy_state().values()), "nothing is tidied yet at the start")

        print("arm at rest")
        t0 = world.data.time
        arm.wait(3.0)
        drift = np.abs(arm.get_joint_state().position - home).max()
        check(drift < 0.05, f"holds the home pose for 3 s (max drift {drift:.3f} rad)")
        check(world.data.time - t0 > 2.9, "simulated time advances")

        print("cameras")
        frames = arm.get_frames(depth=True)
        check(set(frames) == {"overhead", "wrist"}, "overhead and wrist cameras present")
        f = frames["overhead"]
        check(f.rgb.shape == (480, 640, 3) and f.rgb.dtype == np.uint8, "overhead rgb is 480x640x3 uint8")
        table_depth = float(np.median(f.depth))  # the table fills most of the image, 0.50 m below the camera
        check(f.depth is not None and 0.47 < table_depth < 0.52, f"overhead depth is metric (table at {table_depth:.3f} m)")
        check(abs(f.intrinsics[0, 0] - f.intrinsics[1, 1]) < 1e-6, "intrinsics are a square-pixel pinhole")

        print("motion through ArmInterface")
        kin = ArmKinematics(world.model)
        orange = world.object_poses()["orange"].position
        target = np.array([orange[0], orange[1], 0.08])  # fingertips 8 cm above the table
        sol = kin.solve_top_down(target)
        check(sol is not None, "IK finds a pose above the orange")
        if sol is None:
            return 1
        q = np.concatenate([sol[0], [0.0, arm.gripper_open]])
        t0 = time.time()
        sim_t0 = world.data.time
        arm.move_to_joints(q)
        arm.wait(0.5)
        tip = arm.get_ee_pose().position
        err = np.linalg.norm(tip - target)
        check(err < 0.01, f"tip reaches the hover point within 1 cm (error {err * 1000:.1f} mm, tilt {sol[1]:.1f} deg)")
        biggest = np.abs(q - home).max()
        check(world.data.time - sim_t0 >= 1.875 * biggest / arm.max_joint_speed - 0.01, "move respects the joint speed limit")

        before = arm.get_joint_targets()
        arm.set_joint_targets(np.full(6, 10.0))
        check(np.all(arm.get_joint_targets() <= arm.upper_limits + 1e-9), "targets beyond the joint limits are clipped")
        arm.set_joint_targets(before)

        arm.set_gripper(0.0)
        arm.wait(0.3)
        closed = arm.get_joint_state().position[-1]
        arm.set_gripper(1.0)
        arm.wait(0.3)
        opened = arm.get_joint_state().position[-1]
        check(opened - closed > 1.0, f"gripper opens and closes ({closed:.2f} -> {opened:.2f} rad)")

        arm.stop()
        arm.wait(0.5)
        v = np.abs(arm.get_joint_state().velocity).max()
        check(v < 0.05, f"stop() holds still (max joint speed {v:.3f} rad/s)")

        for name, fr in arm.get_frames().items():
            Image.fromarray(fr.rgb).save(OUT / f"smoke_{name}_hover.png")
        print(f"\nsaved hover-pose images to {OUT}")
        print(f"real time for the whole run: {time.time() - t0:.1f} s")

    print("\nPASS" if not failures else f"\nFAILED: {len(failures)} check(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
