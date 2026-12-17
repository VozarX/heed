# HEED

Language-controlled SO-101 robot arm. A spoken or typed instruction such as *"tidy the table: fruit in
the bowl, blocks in the bin"* is broken into steps by an LLM, carried out by classical and VLA
skills, and checked step by step by a perception loop (fast detector + depth, later touch sensing).
Simulation first, then the real arm.

**Status: Phase 0 done** (simulated arm, scene, hardware interface, tests, pinned installs).
Next: Phase 1, a classical zero-shot pick-and-place baseline with structured results and a goal-graph
executor. The roadmap and SWOT live on the project whiteboard. HEED = **H**ear, **E**xecute, **E**valuate, **D**ecide: the loop the system runs (and "heed" means to listen and pay attention). The Python package is still called `smartarm` for now.

## How it works

1. You say or type a command. A hosted LLM turns it into a **goal graph**: the relations that should be true
   at the end, e.g. `inside(apple, bowl)`. It never outputs coordinates.
2. The **Executive** (plain Python) checks which relations already hold, picks the next unmet one, calls a
   skill, reads the structured `SkillResult`, and retries or asks the LLM to replan when something fails.
3. **Skills** come in tiers behind the same `pick` / `place` signature: classical zero-shot (detector + depth +
   IK), a VLA in a re-frame wrapper, and later a demo-conditioned skill.
4. The **perception monitor** (detector, SAM2, depth) verifies each relation. It supervises; it never steers the arm.

Details, JSON examples and the evaluation plan: [docs/architecture.md](docs/architecture.md).

## Quick start

Python 3.10+. Developed on Ubuntu 22.04 under WSL2 (Windows); also runs on native Linux and macOS.
For exact versions see "Reproducible install" below.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python scripts/smoke_test.py       # end-to-end check, saves images to output/
pytest                              # unit tests
python scripts/view_scene.py       # interactive viewer (needs a display)
python scripts/render_preview.py   # overhead, wrist and third-person PNGs
python scripts/check_reach.py      # where can the arm grasp from straight above?
python scripts/grasp_reach_map.py  # where can the full grasp planner pick every object kind?
python scripts/grasp_trials.py --place   # 54 seeded pick+place trials with 95% intervals
python -m scripts.run_tidy --episodes 20           # tidy the whole table, seeded episodes (run from the repo root)
python -m scripts.perception_eval --layouts 30     # pose error of the perception pipeline vs ground truth
python scripts/grasp_trials.py --place --perception  # pick from overhead RGB-D poses instead of ground truth
python -m scripts.perception_eval --detector openvocab --layouts 5 --debug-dir output/ov  # OWLv2 + SAM2 (pip install torch transformers)
python -m scripts.evaluate --episodes 40 --workers 3  # splits S0/S1/S2/S6 with 95% CIs, resumable; writes results/eval/report.md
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
  core/                  SkillResult, goal graph, Executive (plain Python, no models)
  skills/                classical pick/place/nudge (tier 1) and ground-truth stand-ins for perception
  geometry.py            pixel + depth <-> world point
  config.py
configs/default.yaml     every number you may want to change: layout, cameras, home pose, speeds
assets/so101/            official SO-101 MuJoCo model (Apache-2.0, see SOURCE.md)
scripts/                 smoke test, viewer, previews, reach analysis,
                         grasp_trials.py (does the pick hold?), run_tidy.py (full tidy over seeded layouts), evaluate.py (test splits with CIs), perception_eval.py (pose accuracy)
tests/
docs/                    architecture, phase notes, reach map
requirements-lock.txt    pinned dependency versions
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

## Realistic object visuals (optional)

`python3 -m scripts.fetch_ycb` downloads the YCB apple and orange scans (needs huggingface.co) and converts them; the banana ships with the repo. They only change how objects look to the cameras, not the physics. Sources and licence: `assets/visuals/SOURCES.md`. Note: on WSL use `python3`, not `python`.
