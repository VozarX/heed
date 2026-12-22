<h1 align="center">HEED</h1>
<p align="center"><b>H</b>ear · <b>E</b>xecute · <b>E</b>valuate · <b>D</b>ecide<br>
Tell a robot arm what you want. It works out the steps, does them, and checks its own work.</p>

<p align="center"><img src="docs/media/heed_hero.gif" alt="HEED tidying a simulated table: fruit into the bowl, blocks into the bin" width="720"></p>
<p align="center"><sub>One tidy episode in simulation (about 6x real time): <i>"tidy the table: fruit in the bowl, blocks in the bin"</i>.
Left: third-person view. Right: the arm's own overhead and wrist cameras.</sub></p>

<p align="center">
<img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab">
<img alt="MuJoCo" src="https://img.shields.io/badge/sim-MuJoCo-orange">
<img alt="Robot" src="https://img.shields.io/badge/arm-SO--101%20%7C%20UR5e-yellow">
<img alt="Status" src="https://img.shields.io/badge/status-simulation%20%2B%20first%20VLA%20data-blue">
</p>

HEED turns a spoken or typed instruction into a task for a robot arm. A language model breaks the
instruction into a **goal** ("the apple is inside the bowl"), plain Python carries it out step by step with classical and learned
skills, and a camera loop checks whether each goal is true. Everything runs in simulation today, on two arms: the low-cost open-source
SO-101 and a UR5e with a Robotiq 2F-85 gripper (the lab arm the real-world work will use).
Python package name: `smartarm` (renaming it is on the to-do list).

## Where it stands

| Phase | What | Status |
|---|---|---|
| 0 | Simulated SO-101, scene, hardware interface, tests | done |
| 1 | Classical pick-and-place baseline, perception, goal-graph executor, demo recorder | **done for the hero task** |
| 2 | Voice and LLM planner: speech to text, goal graph from a hosted LLM, replanning after failures, pick order, web app, shape-diverse grasping, planner "dossier" | **mostly built** (open items in the project checklist) |
| 3 | Learned skills (VLA): demo datasets recorded in simulation, SmolVLA fine-tuning next | **in progress** (data recording; no trained policy yet) |
| 4 | Perception loop: step checks, interrupts, recovery, π1-style evaluation | harness built, VLA comparison pending |
| 5 | Real arm (UR5e) | simulator port done; real-arm work planned |

**Hero task:** *tidy the table*: apple, orange and banana go into the bowl; three blocks go into the bin.

| Measured in simulation | Result |
|---|---|
| SO-101, full tidy with ground-truth poses, 95 seeded episodes | 87/95 (92 %) |
| SO-101, full tidy with **no ground truth** (OWLv2 names objects, SAM2 masks, depth for geometry; the camera judges the goal), 12 seeded episodes | 12/12 |
| UR5e, ground-truth poses, split S0 (40 seeded episodes) | 39/40 (98 %) |
| UR5e, overhead-camera positions with simulator names, split S0 | 33/40 (82 %) |
| Seven-task suite S8 (tidy, sort, stack, line up, push, plus two tasks that must fail cleanly), 10 episodes each, ground truth | tidy 9/10, sort 10/10, stack 9/10, line up 6/10, push 8/10, both unsupported tasks 10/10 refused cleanly |
| Shape-diversity suite on the UR5e (pencil, coin, card, marble, mug, ...), held-out objects, 56 trials, exact poses | 96 % placed after the shape-specific grasps, up from 75 % |
| Same suite with a 1.5 cm / 25 degree pose error | 66 % without, 96 % with the wrist-camera "look" step |
| Evaluation harness baseline: 44 generated tasks of 2 to 12 skill calls, classical tier | 41/44 (93 %), no 50 % horizon reached |

These are simulation numbers on seeded layouts, with confidence intervals in `docs/`. The shape-suite rows come from several rounds
of tuning and fresh held-out seeds, and the write-up lists the caveats (`docs/shape_suite_heldout.md`). Known weak spots: coins and
marbles, picking out of containers, and balls under 25 mm in camera-only mode. Real-arm numbers will come later.
Phase 1 gaps: [docs/phase1_notes.md](docs/phase1_notes.md). Evaluation harness: [docs/horizon_results.md](docs/horizon_results.md).

## How it works

1. You say or type a command. A hosted LLM turns it into a **goal graph**: the relations that should be true
   at the end, e.g. `inside(apple, bowl)`. It never outputs coordinates.
2. The **Executive** (plain Python) checks which relations already hold, picks the next unmet one, calls a
   skill, reads the structured `SkillResult`, and retries or asks the LLM to replan when something fails.
3. **Skills** come in tiers behind the same `pick` / `place` signature: classical zero-shot (detector + depth +
   IK, with shape-specific grasps for thin and flat objects), a VLA (SmolVLA, in training), and later a demo-conditioned skill.
   Before each skill a **dossier** checks the preconditions (gripper empty, target visible, reachable) and afterwards records the
   evidence behind the verdict.
4. The **perception monitor** (detector, SAM2, depth) verifies each relation. It supervises; it never steers the arm.

Details, JSON examples and the evaluation plan: [docs/architecture.md](docs/architecture.md).

## Quick start

The language model needs a DeepSeek API key in a git-ignored `.env` file (`DEEPSEEK_API_KEY=...`); a command costs about a twentieth of a cent.
Everything else (simulation, classical skills, tests) runs without it.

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
python3 -m scripts.run_tidy --perception --episodes 12   # no ground truth: camera-only perception and goal check (add --namer owl --refine sam for the real models)
python3 -m scripts.record_demos --episodes 3        # save scripted episodes as a LeRobot-style dataset (pip install pyarrow imageio imageio-ffmpeg)
python3 -m scripts.make_clip                        # render the devlog clip and the README GIF
python -m scripts.evaluate --episodes 40 --workers 3  # splits S0/S1/S2/S6 with 95% CIs, resumable; writes results/eval/report.md

python3 -m scripts.app                              # the web app: type or speak a command, watch the goal graph and the arm (http://localhost:8000)
HEED_ARM=ur5e python3 -m scripts.app                # the same on the UR5e
python -m scripts.shape_suite --arm ur5e --split train --mode truth   # shape-diversity suite (add --mode generic for camera-only detection)
python -m scripts.run_tasks --episodes 10           # the S8 task suite
python -m scripts.horizon_eval --per-length 4       # task progress, successes per hour, horizon fit, ablations
bash scripts/record_all_ur5e.sh                     # the UR5e demo set for VLA training (hours; resumable)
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
  skills/                classical pick/place/nudge (tier 1), table pinch for thin objects, ground-truth stand-ins for perception
  core/dossier.py        preconditions before each skill, verified object states, evidence for the planner
  taskgen.py             goal graphs generated from the relation grammar (for the horizon evaluation)
  llm/, speech/, app/    planner and replanner, speech to text, the web app
  perception/            overhead-camera detection, naming, wrist-camera look-and-correct step
  recorder.py            demo recorder (LeRobot-style datasets with outcome fields per episode and skill)
  geometry.py            pixel + depth <-> world point
  config.py
configs/default.yaml     every number you may want to change: layout, cameras, home pose, speeds (SO-101)
configs/arms/ur5e.yaml   the UR5e profile, merged over the default (HEED_ARM=ur5e); configs/shape_suite.yaml: the shape-diversity objects
assets/so101/            official SO-101 MuJoCo model (Apache-2.0, see SOURCE.md); the UR5e and Robotiq 2F-85 models come from MuJoCo Menagerie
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
`arm.max_joint_speed`. To run on the real UR5e or the SO-101, add one subclass (Phase 5, planned as an `ur_rtde` wrapper tested against URSim);
nothing above it changes. The UR5e's seven values (six joints plus the gripper) go through the same calls.

`SimWorld` also exposes ground truth (`object_poses`, `tidy_state`). That is for building the
baseline and for scoring experiments, **not** for the system under test: from Phase 1 on, the arm
must find objects through the cameras.

## Known limits (see docs/phase0_notes.md and docs/ur5e_plan.md)

- All results are from simulation. Contacts use convex hulls, and the UR5e's gripper is the Robotiq 2F-85 model from MuJoCo Menagerie as a
  stand-in until the lab confirms its model. The sim-to-real gap is not measured yet.
- The wrist camera pose is a placeholder until the real mount exists.
- Not built: picking out of containers (some tasks that start from a partly tidied table score 0), side grasps for tall thin objects,
  sliding under flat objects, a trained VLA, the real-arm driver.
- The SO-101 has 5 joints plus the gripper: it can't point the gripper straight down everywhere (the UR5e can).

## Reproducible install

`requirements-lock.txt` pins every dependency to the tested version (Ubuntu 22.04 / WSL2, Python 3.10):

```bash
pip install -r requirements-lock.txt
pip install -e . --no-deps
```

## Realistic object visuals (optional)

`python3 -m scripts.fetch_ycb` downloads the YCB apple and orange scans (needs huggingface.co) and converts them; the banana ships with the repo. They only change how objects look to the cameras, not the physics. Sources and licence: `assets/visuals/SOURCES.md`. Note: on WSL use `python3`, not `python`.
