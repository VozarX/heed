# HEED architecture (v2, Dec 2026)

HEED = Hear (speech to goal), Execute (skills), Evaluate (perception checks), Decide (retry or replan).

Goal: zero-shot behaviour on new layouts and objects, one-shot behaviour for new arrangements from a
single demo. Method: the LLM states *what* should be true, plain code works out *how* and *whether it
worked*, and skills come in tiers so a learned model is only used where it earns its place.

```
voice/text UI -> faster-whisper -> hosted LLM planner --goal graph--> Executive
                                                                         |  ^
                                         pick/place + args               |  | SkillResult (JSON + one-line text)
                                                                         v  |
                      Perception monitor <--- cameras      Skills: tier 1 classical | tier 2 VLA | tier 3 demo-conditioned
                      (relations true/false + confidence)               |
                                                                  ArmInterface -> MuJoCo | SO-101 | lab arm
(later) one demo video or teleop demo ------------------------------> goal graph (same Executive)
```

## Goal graph (planner -> Executive)
The LLM outputs the end state, not a step list. No coordinates, so it works on any layout.

```json
{"goal": [
  {"rel": "inside", "obj": "apple",  "to": "bowl"},
  {"rel": "inside", "obj": "banana", "to": "bowl"},
  {"rel": "inside", "obj": "blue_block", "to": "bin"}
]}
```

## Executive (plain Python, no model)
1. Ask perception which goal relations already hold; skip those (this is also how a half-tidied table resumes).
2. Take the next unmet relation and turn it into skill calls (`pick(apple)`, `place(bowl)`), checking preconditions.
3. Run the skill, read its `SkillResult`, then let perception confirm the postcondition.
4. On success tick it off. On a simple failure retry (re-detect, re-grasp). On repeated or unknown failure send the
   `SkillResult` text to the LLM and replan.
5. Stop when every relation holds.

## SkillResult (skill -> Executive -> LLM)
Text and numbers only. Raw images stay in the perception monitor and the logs (in CaP-X, images fed back to the
agent hurt, structured text helped).

```json
{"skill": "pick", "args": {"object": "apple"}, "status": "failed",
 "failure_code": "GRASP_MISSED",
 "pre":  {"visible(apple)": [true, 0.97], "reachable(apple)": [true, 1.0]},
 "post": {"in_gripper(apple)": [false, 0.93]},
 "pose_before": [0.18, -0.06, 0.02], "pose_after": [0.18, -0.06, 0.02],
 "attempts": 1, "visual_diff": "apple is still on the table, 2 cm left of where the gripper closed"}
```
Failure codes: `NOT_DETECTED, IK_UNREACHABLE, GRASP_MISSED, SLIPPED, PLACED_OUTSIDE, COLLISION, TIMEOUT, OBJECT_MOVED, ERROR` (`ERROR` = a skill crashed or was called wrongly; never retried).

Recovery skills are chosen by failure code (`Executive(recoveries=...)`, default `COLLISION -> nudge`). A recovery that succeeds lets the failed step run again even if its code is not retryable on its own.

## Skill tiers (same `pick` / `place` signature)
1. **Classical zero-shot:** open-vocab detector -> SAM2 mask -> depth -> top-down grasp -> IK. Includes a 5-DOF
   reachability check (gripper yaw is tied to the base angle on the SO-101).
2. **VLA (SmolVLA):** called with short subtask strings ("pick up the apple") inside a re-frame wrapper that maps
   state, images and actions to object/target offsets, so a frozen policy copes with moved bowls.
3. **Demo-conditioned (later):** Instant Policy or one-demo LoRA, only if measured gaps justify it.

## Perception monitor
Geometric predicates (`in_gripper`, `inside`) are authoritative. A VLM verifier (describe first, then judge against
the goal relation) is only a tiebreaker, because VLMs over-report success.

## Evaluation
Ladder: 0-shot, 1-shot in-context, 1-shot LoRA, 5-shot LoRA, each with its adaptation cost. At least 20 trials per
cell, Wilson 95% CIs, grouped by layout.

| Split | What changes |
| --- | --- |
| S0 | seen objects and layouts |
| S1 | bowl/bin shifted 2/5/10/15 cm |
| S2 | unseen instances (new apple, block colours/sizes) |
| S3 | unseen classes, new container, distractors |
| S4 | new task wording or semantics |
| S5 | perturbations: object moved or dropped mid-task |
| S6 | resume from a partly tidied table (some objects wrongly placed) |
| S7 | demo-faithfulness: fixed scene, varied demo, shuffled-demo control |

Source papers: CaP-X, ORION, Instant Policy, HOST, RoboKata, pi0.5, Don't Retrain Re-Frame, GR00T 2, plus ReKep,
MOKA, GVL, GraspGen and SO-101 Bench. HOST, RoboKata and GR00T 2 are used as protocols only.
