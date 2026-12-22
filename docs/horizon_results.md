# Horizon evaluation and dossier: first results (rows 2.13 and 4.12), Dec 22, 2026

Code: `smartarm/core/dossier.py`, `smartarm/taskgen.py`, `scripts/horizon_eval.py`. Tests: `tests/test_dossier.py` (10), `tests/test_taskgen.py` (6).
Raw rows: `results/horizon_v1/` (open table), `results/horizon_crowd_v1/` (crowded table), `results/s8_dossier/`. Tables: `docs/horizon_v1_open.md`, `docs/horizon_v1_crowd.md`.

## 2.13 The dossier

- `Dossier` is refreshed after every relation from the state provider and the locator only. It holds plan status (open, done, failed), each goal object's
  position and place (in the bowl, on the table, in the gripper) and what the gripper holds.
- **Preconditions before each skill**, as typed failures with nothing moved: gripper not empty for pick/push/nudge, nothing held for place (`PRECONDITION`),
  target not visible (`NOT_DETECTED`), out of reach (`IK_UNREACHABLE`, from `ClassicalSkills.can_reach`, which plans the pick without moving).
  A plan that fails because a neighbour is in the way is NOT pre-empted: that stays `pick`'s own COLLISION, which has the nudge recovery.
- **Evidence** in `SkillResult.evidence` ("apple centre 2.1 cm inside the bowl rim, 1.4 cm above its floor"); shown in `to_text()`.
- **Replanner:** `LLMReplanner(dossier_fn=...)` puts the dossier text in front of the failure lines. The raw history is still sent too; shortening the
  prompt is not done yet.
- Not done: the app's "what the LLM saw" tab does not show it yet (the app emits a `dossier` event); the camera path (`_camera_stack`) has no dossier.

**No-worse check (SO-101, ground truth, seeds as before).** S8 T1-T7, 10 episodes each: the same counts with and without the dossier (T1 9, T2 10, T3 9, T4 6, T5 8, T6 10,
T7 10 of 10). S0 20 episodes: 18/20 both ways. Two problems found on the way and fixed: pretend objects (T6 cup, T7 drawer) crashed the dossier, and a first
reach check that also pre-empted COLLISION cases cost 2 of 20 on S0.

## 4.12 The evaluation

- Tasks come from a grammar (`taskgen.py`): tidy 1-6 objects, stack 2-3 blocks, mix (fruit in the bowl + a stack): 11 (kind, size) combinations, task length 2-12 skill calls.
  Seeds 20000+ (fresh). 4 tasks per combination = 44 tasks.
- Duration of a task = the scripted expert's simulated seconds on that task (the `classical` row). Progress = share of relations true at the end (simulator verdict).
  Successes per hour use the simulated time of all episodes, failed ones too. Horizon = logistic fit of success against log duration; reported as `>max` when the curve
  never falls below 50% inside the tasks that were run.
- Conditions: classical (reference), camera (simulator names), no_dossier, no_retry (1 attempt), no_recover.
- Leakage audit: `--train-dataset <folder>` compares each task's step texts with the dataset's; the table then splits success by "every step seen" vs not. Not run yet (no VLA data on the UR5e).

| Condition | Open table | Crowded table |
| --- | --- | --- |
| classical | 41/44 = 93%, 74 successes/hour | 40/44 = 91%, 71/hour |
| camera | 41/44 = 93%, 53/hour | not run |
| no_dossier | 41/44 | 40/44 |
| no_retry | 41/44 | 40/44 |
| no_recover | 41/44 | 40/44 |

**What it says, honestly.** The evaluation code works, but the classical tier is so reliable here (about 92% at every length up to 12 calls) that no horizon exists
yet (`>max`) and none of the three ablations changes the success count. The failures left are IK_UNREACHABLE and COLLISION that neither retry nor recover can fix.
Removing retries even shows fewer failed steps (it stops trying), with the same successes. The camera is slower per success (53 vs 74/hour), not less accurate.
So this run is the baseline and the harness, not a finding about recovery. The comparison that matters needs the VLA (rows 3.5, 3.6), whose failures are
the ones retry, verification and recovery are meant to fix. Open table and crowded table share seeds 20000+; the crowded spawn is only mildly tighter
(radius 12-24 cm, +-38 deg), because tighter ones cannot place six objects.

Not yet in the table: the UR5e scene (`--arm ur5e`; spawn numbers for `--crowd` not set), longer tasks than 12 calls (six objects limit it; needs a second pass or the
shape-suite objects), task progress with the VLA, and the one-component ablations at matched demo budgets (they need training runs).
