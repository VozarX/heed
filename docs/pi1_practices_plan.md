# Practices borrowed from π1, and object generalization (rows 2.12, 2.13, 3.9, 4.12)

Decided Dec 21, 2026, from the research report on Physical Intelligence's π1 (released Dec 16, 2026; closed weights;
all numbers are PI's own). We can't run π1. We copy its structure and practices where they fit HEED's scale.

The plan has two parts:
- **A. Object generalization** ("picks up the apple fine, struggles with the pencil").
- **B. Five π1 practices** for reliability, training and evaluation.

Current setup this plan assumes (checklist, Dec 20): UR5e + gripper (Robotiq 2F-85 placeholder until the lab confirms,
row 5.8) in sim and later real; D435i overhead camera; GPU training on AutoDL until a lab desktop exists (row 3.1).

---

## A. Object generalization

**Why π1 generalizes across objects.** Mostly its learned layers: an 8B backbone pre-trained with robot actions
(swapping it for an off-the-shelf VLM cut long-task throughput from 9.8 to 3.4 successes/hour in PI's ablation), a
vision encoder trained with action, depth and segmentation losses, 10,000+ hours of diverse data, and closed-loop
control that corrects mid-grasp. HEED's tier 1 is one fixed grasp recipe (top-down pinch at the middle, across the
narrow axis), so it generalizes only as far as that recipe fits the shape.

**Evidence that shape is the issue** (`docs/phase1_results.md`, novel suite): seen objects picked 95–100%, novel rigid
83–85%, flat objects (card, notepad) 14–25%. A pencil (about 7 mm tall, round, long) fails for the same reasons as the
flat objects: the pads stay above its middle, the 6 mm depth threshold barely catches it, and a 7 mm target leaves no
room for error.

### A1 · Shape-diversity suite (row 2.12) — first, half a day

- `configs/shape_suite.yaml` + a layout generator: objects grouped by **shape class**, not by name, several sizes and
  colours each, procedural meshes and YCB/Google Scanned Objects where available:

| Class | Examples | Rule of thumb |
| --- | --- | --- |
| thin-long | pencil, marker, chopstick, straw | height < 15 mm, length/width > 4 |
| flat | card, coin, notepad, coaster | height < 8 mm |
| small round | marble, cherry, grape | diameter < 25 mm |
| medium round | apple, orange, ball | 25–90 mm |
| box | blocks, small boxes | flat faces |
| tall-thin | bottle, can standing | height > 2 × width |
| irregular | mug, sponge, toy | everything else |

- Report per class: found, picked, placed, with Wilson CIs, ground truth and camera only. Tuning seeds and held-out seeds
  split before any change.
- This is the "before" table for A2–A4.

### A2 · Grasp strategy by shape class (row 2.12)

Discovery already measures length, width and height. A small router picks the strategy:
- **Thin-long and low:** "table pinch". Descend until the fingertips touch the table (contact force in sim, gripper
  current or force/torque on the UR5e), back off 1 mm, close slowly. The planner is allowed to touch the table with the
  fingertips for this class only.
- **Flat:** push to the table edge and pinch the overhang (reuses `push_to`), or slide one finger under it. Suction is
  the hardware alternative (row 5.9).
- **Small round:** open to width + 4 mm, close slowly with low force, grasp at the equator.
- **Tall-thin:** side grasp at mid-height. The UR5e's 6 joints allow it (the SO-101 couldn't).
- **Everything else:** the current top-down pinch.

### A3 · Closed-loop last centimetre (row 2.12)

Pause at the hover pose, look with the wrist camera, re-fit x, y and jaw angle on the target, then descend. One extra
look per pick; this is the cheapest version of π1's continuous correction, and it is what makes 7 mm targets work.

**Done when (2.12):** the shape suite reported before and after A2–A3 on held-out seeds; thin-long and flat classes
each improve by at least 30 points over the before table without lowering the other classes by more than 5 points.

### A4 · Later: learned tiers for what rules miss

- **Learned grasp network** (optional, Phase 3): a small GG-CNN-style network on depth, trained in MuJoCo on thousands
  of randomized procedural shapes. Runs on CPU. It is π's "diverse data → generalization" lesson at HEED's scale.
- **Shape-diverse VLA data** (rows 3.2b, 3.3): when re-recording demos in the UR5e scene, draw objects from the shape
  suite's training split instead of only the six hero objects. Keep the suite's held-out split out of training.

---

## B. Five practices from π1

### B1 · π1-style evaluation (row 4.12, feeds 4.6) — no compute, most thesis value

Per condition (VLA alone / + verification / + recovery / classical):
- **Task progress:** share of goal-graph relations verified true at the end, not only full success.
- **Successes per hour** of wall time: rewards reliability and speed together.
- **Horizon curve:** generate goal graphs procedurally from the relation grammar (inside, on, in_region, aligned, with
  order) at increasing length; define each task's duration as the scripted expert's time; fit progress against
  duration and report the 50% horizon per condition. Headline plot for the thesis: recovery should move the curve right
  whatever policy is inside.
- **One component removed at a time** (verification, recovery, replanning, dossier), matched demo budgets; screen on
  short tasks first, then run the important ablations on long ones.
- **Leakage audit:** for every test goal, record whether a near-identical one is in the VLA's training data; report
  results by duration bucket.

Code: `smartarm/tasks.py` grammar generator, `scripts/horizon_eval.py`, plots in `docs/horizon_results.md`.

### B2 · Written state record for the planner ("dossier") (row 2.13) — no training

π1 keeps a plan section and an object memory, and before each subtask checks that the last one worked (citing what it
saw) and that the next one can start. HEED does this implicitly; make it explicit:
- `smartarm/core/dossier.py`: `<plan>` (open / done / failed relations from the goal graph) and `<objects>` (each
  object's last verified position, region, container and what the gripper holds), updated **only** from perception
  checks, never from what a skill claims.
- **Precondition check before each skill:** target visible, reachable (IK), gripper empty, destination not blocked.
  A failed precondition becomes a typed failure before any motion.
- **Evidence in every SkillResult:** the numbers behind the verdict ("inside bin: centroid 2.1 cm inside the rim, 1.4 cm
  above its floor").
- The replanner gets the dossier plus the failure code instead of raw history; shorter prompts, and the app shows the
  dossier in its "what the LLM saw" tab.

**Done when (2.13):** the dossier is updated after every skill in sim, preconditions block at least the known bad
cases (out of reach, gripper not empty, target missing) in tests, and S0 / S8 results are no worse than before.

### B3 · Train SmolVLA on step instructions (rows 3.2b, 3.3) — already the plan, confirmed

One LeRobot episode per skill call, with the Executive's step text as the task string ("pick up the apple", "place it
in the bowl"), not the user's sentence. The goal graph does the high-level part; the VLA only learns the step
(π0.5's subtask conditioning). Optional experiment: add templated motion phrasing from the scripted planner.

### B4 · Outcome-tagged training from logged runs, "Recap-lite" (new row 3.9)

- Log every VLA execution in LeRobot format with outcome (the verified verdict and failure code), duration, and a flag
  when a human or the classical tier took over.
- **Simple version (π0.7-style):** put the tags in the task text ("quality: good; mistake: false"), drop all tags 15% of
  the time and each tag 5%, and ask for "quality: good" at run time. No architecture change.
- **Recap-flavoured version:** a per-skill baseline success rate; label each episode above or below it; condition on that
  with about 30% dropout.
- MuJoCo makes the volume cheap: run the VLA, let the verifier label, fine-tune again, measure.

**Done when (3.9):** one round of tagged fine-tuning compared with plain fine-tuning on the same data and seeds.

### B5 · Asynchronous, chunked execution (row 3.4)

LeRobot async inference with Real-Time Chunking (`--inference.type=rtc`). Measure, don't assume: in the SmolVLA paper
async made episodes faster but lowered average success (78.3% → 73.3%), so report both. Keep the verifier between
chunks, never mid-chunk. Run the simulator and the policy server as separate processes (GPU memory contention between
MuJoCo rendering and PyTorch was reported on 8 GB cards). On the real UR5e the policy server needs a local GPU: network
latency to AutoDL is too high for closed-loop control.

---

## Order of work

1. A1 shape suite (half a day) → A2 + A3 (2–3 days) → row 2.12 done.
2. B2 dossier (1–2 days), in parallel with Phase 3 data work.
3. B3 + A4 data choice when re-recording in the UR5e scene (3.2b), then 3.3.
4. B5 with 3.4, B4 after the first VLA checkpoint (3.9).
5. B1 evaluation code early (it only needs the existing Executive), used for the Phase 4 results (4.6, 4.12).

## Caveats

- π1's numbers are self-reported and from 8B-scale models with huge data. Whether metadata tags, subtask strings and
  RTC help a 450M SmolVLA on a few hundred sim demos is a hypothesis these rows test, not a given.
- Shape-class strategies are rules; on the real arm, friction and the actual gripper (row 5.8) decide how well the table
  pinch works.
