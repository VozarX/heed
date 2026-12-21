# Moving HEED to the UR5e (Phase 5 target), plan of Dec 20, 2026

Decision (Dec 20): Phase 5 runs on the lab's **UR5e** (6 axes), not on an SO-101. The supervisor also lent an **Intel RealSense D435i**.
This plan lists what carries over, what changes, and the order of work. Nothing here is built yet.

## Status

- **Dec 20, U1 + U2 done (row 5.1).** Arm profiles: `configs/default.yaml` holds the SO-101 (joint and actuator names, gripper mapping, tip site);
  `configs/arms/ur5e.yaml` is merged over it with `load_config(arm="ur5e")` or `HEED_ARM=ur5e`. Models in `assets/ur5e` and `assets/robotiq_2f85`
  (MuJoCo Menagerie, BSD licences kept). The 2F-85 is attached to the flange in code; the base is turned so pan 0 faces the table.
  7 values per state/action (6 joints + gripper driver joint, 0 = open, 0.8 = closed, control 0-255). Table 1.1 x 1.4 m, spawn radius 0.30-0.62 m,
  bowl and bin at x 0.45, y -/+0.40, overhead camera at 1.2 m (fovy 50), wrist camera 10 cm off the gripper axis. Home pose folds the arm to its left,
  off the table. Tests: `tests/test_arm_profiles.py` (8); the whole suite passes (344).
- **Dec 20, U3 done in the simulator (row 5.2).** Pick and place run on the UR5e + 2F-85 through the same `ClassicalSkills`; everything
  arm-specific is in the arm profile's `grasp:` section (`configs/default.yaml` has the SO-101's values, `configs/arms/ur5e.yaml` the UR5e's):
  five IK joints (pan, lift, elbow, wrist 1, wrist 2) keep the gripper pointing down, wrist 3 is the roll; the jaws are symmetric (`fixed_pad: false`),
  so the fingertip frame stands on the object; pad gap from a measured curve (0-81 mm); the 2F-85's four-bar fingers are tabulated against the
  command for the pad-collision check; the tip goes 6 mm above the object's centre (`grasp_drop`), so the pads' lower edge pushes a thin round
  object (banana) down instead of squeezing it out; the arm servos are 10x stiffer (`sim.arm_gain_scale`) so the tip does not sag 5-10 mm.
  Results: `docs/ur5e_s0_results.md` (S0, clean seeds 1020-1039: ground truth 20/20; camera positions with oracle names 15/20 against 18/20 for the SO-101). Tests:
  `tests/test_ur5e_skills.py` (6).
- **Not yet on the UR5e:** `push`/singulate (still uses the SO-101's 50 mm paddle and shoulder position), picking out of containers, the app
  defaults (it still starts with the SO-101; use `HEED_ARM=ur5e`), camera-only runs with the SigLIP namer (needs the laptop).

## What carries over unchanged

Everything above `ArmInterface` was written not to know which arm it drives:
- language planner, goal graph, relations, Executive, replanning, ordering, the HEED app, speech;
- perception from the overhead camera (table plane, discovery, SAM2 masks, SigLIP namer, personal-item safety): it works in the camera frame and needs only a calibrated camera pose;
- evaluation harness, seed discipline, the demo recorder and the LeRobot tooling (`record_skills`, `merge_datasets`, `to_lerobot_v3`, `replay_check`).

## What is SO-101 specific today

| Part | Where | What changes for the UR5e |
|---|---|---|
| Joint names and count (5 arm joints + gripper = 6 values) | `smartarm/hardware/base.py` `JOINT_NAMES` | 6 arm joints + gripper = 7 values. Make the joint list part of an arm profile in the config, not a constant |
| Arm model and scene | `smartarm/sim/world.py`, `configs/default.yaml` (`arm_model`), jaw pad geometry hard-coded for `moving_jaw_so101_v1` | Load a UR5e model plus the lab's gripper (MuJoCo Menagerie has UR5e and Robotiq models: check licences and fit); pads from the gripper profile |
| Kinematics | `smartarm/kinematics.py` (MuJoCo IK, top-down preference) | Mostly generic; the UR5e has a full 3-axis wrist, so top-down grasps work across the whole table and the tilt workarounds become unneeded |
| Grasp and place tuning | `smartarm/skills/classical.py`, `placing.py`: grasp drop, jaw clearance, hover height, max tilt, pad width, wrist roll | Move every number into the gripper profile; re-tune once in sim |
| Workspace and table layout | config: table, spawn fan (x 0.12-0.27 m), regions, containers | The UR5e reaches about 0.85 m, so table, regions and containers are re-laid out for a bigger, safer workspace |
| Containers | `config.py` presets | The container problem mostly disappears if the gripper is slimmer than the SO-101's 48 mm pad (to check once the gripper is known) |
| VLA demos | `datasets/pick_v1`, `place_v1` (SO-101 sim) | Do not transfer to another arm. Re-record with the UR5e scene: the pipeline is reused, about 6 h on the laptop |

## Real-robot side (new)

- **Driver:** `ur_rtde` (Python, Windows and Linux, RTDE up to 500 Hz over wired Ethernet). A new `URArm(ArmInterface)` maps `set_joint_targets` to servo commands; the robot needs Remote Control mode and the External Control setup in PolyScope.
- **Test without the arm first:** Universal Robots' URSim (the official controller simulator, runs in Docker) accepts the same RTDE connection, so `URArm` can be tested at a desk.
- **Safety:** reduced speed and a safety plane above the table set in PolyScope (owned by the lab, not by our code); `stop()` maps to a protective stop; first real moves with a hand on the e-stop and no objects.
- **Camera:** D435i fixed overhead, colour + depth aligned (640x480 at 30 fps). Needs one calibration: camera pose in the robot base frame (ArUco or checkerboard held by the gripper at several poses). Our sim already uses an overhead RGB-D camera, so perception code needs only the real intrinsics and that pose.
- **Compute:** the lab desktop from the computing-requirements doc; the laptop can drive the arm for slow scripted tests, not the VLA.

## Order of work

1. **U0, now:** D435i check (`scripts/realsense_check.py`): frames, depth quality on the lab table, intrinsics.
2. **U1:** arm profile in the config (joint list, home pose, gripper limits, pad geometry); SO-101 keeps working through the same profile, all tests pass.
3. **U2:** UR5e + gripper MuJoCo scene, table laid out for its reach; render both cameras.
4. **U3:** port pick/place; re-run Phase 1 S0 (20 held-out seeds, ground truth and camera only) on the UR5e scene and compare with the SO-101 numbers.
5. **U4:** `URArm` over `ur_rtde`, tested against URSim.
6. **U5:** camera calibration on the real setup; perception on real D435i frames of the real table (discovery recall, naming).
7. **U6:** first real picks at reduced speed, then the hero task.
8. **U7:** re-record VLA demos in the UR5e scene; Phase 3 training on those.

## Phase 3 in the meantime

Finish 3.3 on the SO-101 data as a pipeline check (one rented-GPU run, about 25 CNY): it proves training, checkpoints and the sim evaluation work end to end. The VLA that is compared with the classical skills on the real arm is trained on UR5e demos (U7).

## Questions for the lab

1. Which gripper is on the UR5e (Robotiq 2F-85, 2F-140, OnRobot, other)? Jaw width and finger shape decide the container question.
2. PolyScope version (e-Series 5.x or PolyScope X), and is the External Control URCap installed?
3. Controller IP and network: can a desktop connect by its own Ethernet cable?
4. Who may run it, when, and under which safety rules (speed limits, safety planes, supervision)?
5. Is there a wrist camera mount, or only the overhead D435i?
