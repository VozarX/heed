# Phase 0 notes

## What exists
- MuJoCo tidy-table world around the official SO-101 model: table, bowl, bin, three fruits, three
  blocks, an overhead RGB-D camera and a wrist RGB-D camera. Seeded random layouts.
- `ArmInterface` plus `SimArm`: joint targets (clipped, speed-limited), smooth moves, gripper,
  end-effector pose, camera frames with depth and intrinsics, `stop()`.
- `ArmKinematics`: position IK with a preference for pointing the gripper down, on a private copy of
  the model so it never disturbs the simulation.
- Ground truth for scoring (`object_poses`, `tidy_state`), kept apart from what the arm may use.

## Findings that shape Phase 1
Full map: `reach_map.txt` (`#` = gripper within 10 deg of vertical, `+` 30 deg, `.` 60 deg, `-` beyond).

- **Picking from above works across the whole spawn fan.** For 180 sampled object positions the
  fingertips reach pick height (2 cm) with the gripper vertical every time.
- **The arm stretches at least 43 cm** from its pan axis, but only with the gripper nearly horizontal.
  Held straight down it reaches about 30 cm straight ahead and less to the sides. Right at the base
  (x < 8 cm, |y| < 4 cm) the gripper can't be held upright, though the spot is still reachable.
- **Hovering 6-8 cm above objects at the edge of the fan can't always be done upright** (tilt up to
  about 50 deg for the worst 5 percent). Plan the descent as a Cartesian path with IK at each step,
  or approach slightly tilted. Don't assume "hover then straight down".
- **Containers sit where hovering upright is possible** (bowl and bin at about x = 16 cm, y = +-14.5 cm).
  Releasing doesn't need an upright gripper anyway.
- **The fan is as large as it can be.** Six objects plus both containers don't fit in a smaller
  one; with fewer objects it could shrink.
- **Home pose** is folded over the base so the overhead camera sees the whole table at the start of a task.

## Not validated yet (don't trust results until these are checked)
1. **Grasp physics.** Jaw contacts use convex hulls of the meshes and the servo gains come from a
   third-party estimate (see the note in the upstream model README). Phase 1 must show that picks
   hold, and tune friction and gains if they don't.
2. **Wrist camera pose** is a placeholder (the object appears near the fingertips, which is
   plausible). Replace it with the real mount once the arm is built.
3. **Sim vs real calibration.** The sim uses the "new calibration" (joint zero at mid-range, as in
   LeRobot). Verify joint zeros, signs and the gripper scale when the real arm is connected.
4. **Real cameras** will differ from the sim ones in noise, depth holes and latency; the sim
   cameras are clean on purpose for now.

## Questions for the supervisor (lab arm)
- Which arm exactly, and is a URDF/MJCF model available? Without one we have to build it.
- Is there a Python or ROS 2 driver, and a safe speed/torque limit for working near people?
- Can the lab provide an RGB-D camera, and is a GPU for training available?

## Phase 1 starts with
Pick-and-place from ground truth first (verify the grasp physics), then replace ground truth with
the camera pipeline and measure how much success drops. The scripted runs also produce the demos
for fine-tuning the VLA.
