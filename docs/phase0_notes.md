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

## Questions for the supervisor (one meeting, with the research topic)
Must ask:
1. Is the project OK as my own work or part of my Master's research? Does it need his approval?
2. Lab arm: which models and how many joints? Can I borrow one, for how long, shared or not? Driver, URDF/MJCF,
   ROS 2 or Python SDK, payload, gripper, e-stop, safe for unattended runs?
3. Compute: GPU cluster or lab GPUs for training? Access and quotas? A lab desktop for real-time tests?
4. Cameras: any RGB-D cameras (RealSense, Orbbec, Kinect) to borrow, ideally a wrist-mountable one?
Should ask:
5. IP and publishing: who owns code and results; can I open-source and publish; does sponsor money need university sign-off?
6. Funding: department or university student funds, competitions, lab budget; can the lab buy and lend items?
7. Contacts: other labs (vision, manipulation, HRI) he can introduce me to.
8. Space: a bench where a real arm and cameras can stay set up, with power and a cabinet.
Can wait:
9. Related work at BIT (VLAs, manipulation) so I don't duplicate it.
10. Would he advise or co-author if the Phase 4 perception-loop results are publishable?
11. Meeting rhythm and the progress updates he expects.

## Phase 1 starts with
Pick-and-place from ground truth first (verify the grasp physics), then replace ground truth with
the camera pipeline and measure how much success drops. The scripted runs also produce the demos
for fine-tuning the VLA.
