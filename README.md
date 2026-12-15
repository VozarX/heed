# SmartArm

Language-controlled SO-101 robot arm. A spoken or typed instruction such as *"tidy the table: fruit in
the bowl, blocks in the bin"* is broken into steps by an LLM, carried out by classical and VLA
skills, and checked step by step by a perception loop (fast detector + depth, later touch sensing).
Simulation first, then the real arm.

**Status: Phase 0 done** (simulated arm, scene, hardware interface). Next: Phase 1, a classical
pick-and-place baseline. The roadmap and SWOT live on the project whiteboard.

## Quick start

Python 3.10+. MuJoCo runs natively on Windows, macOS and Linux (no WSL needed for this phase).

```powershell
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

python scripts/smoke_test.py       # end-to-end check, saves images to output/
pytest                              # unit tests
python scripts/view_scene.py       # interactive viewer (needs a display)
python scripts/render_preview.py   # overhead, wrist and third-person PNGs
python scripts/check_reach.py      # where can the arm grasp from straight above?
```

Headless Linux (no display): `xvfb-run -a env MUJOCO_GL=glfw python scripts/smoke_test.py`,
or `MUJOCO_GL=egl` if EGL is installed.

## Layout

```
smartarm/
  hardware/base.py       ArmInterface: the only thing the rest of the system may call
  hardware/sim_arm.py    ArmInterface on top of MuJoCo
  sim/world.py           tidy-table scene, object layout, ground truth, cameras
  kinematics.py          IK on the arm model (also usable for the real arm)
  geometry.py            pixel + depth <-> world point
  config.py
configs/default.yaml     every number you may want to change: layout, cameras, home pose, speeds
assets/so101/            official SO-101 MuJoCo model (Apache-2.0, see SOURCE.md)
scripts/                 smoke test, viewer, previews, reach analysis
tests/
docs/                    phase notes and the reach map
```

## The hardware interface

Planner, skills and perception only ever see `ArmInterface`: joint state, targets, gripper,
end-effector pose, camera frames (RGB, optional depth, intrinsics), `move_to_joints`, `stop`.
Joints are in radians, in LeRobot order (`shoulder_pan, shoulder_lift, elbow_flex, wrist_flex,
wrist_roll, gripper`). Targets are clipped to the joint limits and every move respects
`arm.max_joint_speed`. To run on the real SO-101 or a lab arm, add one subclass (Phase 5);
nothing above it changes.

`SimWorld` also exposes ground truth (`object_poses`, `tidy_state`). That is for building the
baseline and for scoring experiments, **not** for the system under test: from Phase 1 on, the arm
must find objects through the cameras.

## Known limits (see docs/phase0_notes.md)

- Grasp physics is untested. Contacts use convex hulls of the jaw meshes, so Phase 1 has to prove
  that picks actually hold before we trust any success numbers.
- The wrist camera pose is a placeholder until we know the real mount.
- The SO-101 has 5 joints plus the gripper: it can't point the gripper straight down everywhere.

## Reproducible install

`requirements-lock.txt` pins every dependency to the tested version (Ubuntu 22.04 / WSL2, Python 3.10):

```bash
pip install -r requirements-lock.txt
pip install -e . --no-deps
```
