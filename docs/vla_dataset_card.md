# HEED sim demo dataset v1 (row 3.2), recorded Dec 20, 2026

Scripted demonstrations for fine-tuning SmolVLA (row 3.3). One episode = one skill + one sentence. Recorded in the MuJoCo SO-101 simulator with
ground-truth poses (the classical skills); the model sees only the two camera images, the six joint angles and the sentence.

| set | folder (not in git) | episodes | train / val | frames | per target (apple, orange, banana, blue, green, purple) |
|---|---|---|---|---|---|
| pick | `datasets/pick_v1` | 719 | 671 / 48 | 186,946 | 121, 122, 124, 116, 118, 118 |
| place | `datasets/place_v1` | 352 | 328 / 24 | 70,738 | 61, 61, 60, 54, 57, 59 |

Containers: pick 317 default + 402 wide; place 160 default + 192 wide. Size on disk (v2.1): 145 MB pick, 68 MB place.

## Format

- LeRobot dataset, recorded as v2.1 (`smartarm/recorder.py`), merged by `scripts/merge_datasets.py`, converted to **v3.0** by `scripts/to_lerobot_v3.py` (lerobot 0.4.4 reads only v3.0).
- 30 fps. Cameras `observation.images.overhead` 240x320 and `observation.images.wrist` 120x160 (h264). `observation.state` and `action`: 6 floats,
  radians for the five arm joints and the simulator's gripper scale, joint order shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
  `action` = the absolute joint position targets in force at that frame.
- Prompts: "pick up the apple", "pick up the blue block", ...; "put the apple in the bowl", "put the blue block in the bin" (fruit goes to the bowl, blocks to the bin). 12 task strings.
- **SmolVLA settings** (checked on CPU, stage 0): rename `overhead` -> `camera1`, `wrist` -> `camera2` (the third camera is left empty); use `delta_timestamps` for 50-step action chunks (1.7 s at 30 fps); decode videos with `pyav`.
- Per episode, `meta/episodes.jsonl` also holds seed, target object, objects on the table, containers, skill segment with success, source folder and split.

## What an episode contains

- **Pick:** starts at the home pose, gripper open; ends once the object is held about 7 cm up (about 8.8 s, median 265 frames). Saved only if the ground-truth check says the object was lifted and held.
- **Place:** starts with the object already held (an unrecorded set-up pick, so the first frame is the lifted pose, not the home pose); the arm carries it over the container, lets go and lifts away (about 6.7 s, median 200 frames). Saved only if the object ends inside its container.
- A failed attempt is never saved and never retried inside an episode.

## Randomization

Per seed: layout from the world's spawn sampler; 2-6 objects on the table (the target plus a random 1-5 others); target cycles over the six objects; object yaw random; containers default or wide preset (bowl floor radius 8 cm, bin 18x14 cm). No lighting, colour or camera jitter yet (stage 2 option).

## Seeds

Train 2000-2799, validation 2800-2899 (episodes with seed >= 2800 are `val`). Evaluation for row 3.6 stays on 1000+, dev and tuning seeds (0-499) are never used. Place episodes reuse the pick seeds (same scenes, other skill). `scripts/record_skills.py` refuses seeds outside 2000-2899.

## Yield

- Pick: 719 saved, 34 dropped (29 collisions with a neighbouring object, 5 missed grasps) = 95.5% scripted success; 9 seeds skipped because the wide containers left no room for the layout.
- Place: 352 saved, 0 dropped after a successful set-up pick; 13 seeds skipped because the set-up pick failed, 3 because no layout fit.

## Checks

- Open-loop replay (`scripts/replay_check.py`): the recorded actions alone, no camera or skill code, reproduce the outcome: pick 20/20 lifted the target (every 37th episode of the set), place 9/9 ended inside the container (every 40th).
- 4 pilot videos looked at by eye: arm reaches and lifts, wrist camera shows the object entering the gripper.
- Tests: `tests/test_record_skills.py` (30 fps, home-pose start, held-object start for place, failed episode never saved, seed range enforced, balanced targets, merge).

## Limits

- Scripted demonstrations are very regular (same approach height, speed and timing). A policy trained only on them may be brittle; randomizing speed and adding recovery demos are the follow-ups if 3.6 shows it.
- Simulated images look nothing like real camera images. The real fix is mixing in teleoperated demos from the real SO-101 (Phase 5).
- Place demos always start from the lifted pose, so the VLA cannot place from other starting poses.
- Wide containers are larger than the default; mixing both is on purpose, but real bowls and bins must match one of them.

Code version: record the commit hash after the scripts are committed (`git rev-parse --short HEAD`).

---

# UR5e sim demo dataset v1 (row 3.2b), recorded Dec 22-23, 2026

Same recorder, format and seed discipline as v1 above, in the UR5e scene (UR5e + Robotiq 2F-85 placeholder). Code: `scripts/record_skills.py --arm ur5e --objects mixed --prompts step`,
run by `scripts/record_all_ur5e.sh` (4 workers, about 9 hours on an Intel Ultra 7 255H laptop; 81-88 s per pick attempt with four running).

| | Episodes | Train / validation | Frames |
| --- | --- | --- | --- |
| `ur5e_pick_v1` | 715 | 653 / 62 | 202,963 |
| `ur5e_place_v1` | 453 | 417 / 36 | 138,276 |

- **Format:** 30 fps, overhead (240x320) and wrist (210x320) video, `observation.state` and `action` 7-dim (six joints + gripper driver joint, 0 open to 0.8 closed), robot type `ur5e_sim`.
  Converted to LeRobot v3.0 (`datasets/ur5e_*_v1_v3`); `scripts/lerobot_check.py --smolvla` passed on both (CPU forward pass, loss 0.207 pick and 0.271 place, camera rename overhead->camera1, wrist->camera2, 50-step chunks).
- **Objects (23):** the six hero objects plus the 17 TRAIN-split objects of the shape suite (`configs/shape_suite.yaml`): pencil, pen, chalk, coin, card, sticky pad, marble, cherry, ball, lemon, dice,
  matchbox, snack box, bottle, candle, mug, dumbbell. The suite's held-out objects (straw, coaster, grape, tennis ball, brick, spray, L-block) are never recorded.
  **purple_block is a hero object and is in the demos although the suite lists it as held out: exclude it from any held-out claim.**
- **Task strings:** the Executive's step text, one episode per skill call: 23 pick strings ("pick up the pencil") and 2 place strings ("put it in the bowl", "put it in the bin"; the held object is not named).
- **Scene per seed:** the target cycles over the 23 objects; 1-5 other objects from the same 23 on the table; default or wide containers. Train seeds 2000-2799, validation 2800-2899.
- **Locator:** exact poses with the suite's size and heading estimate (`ShapeTruth`), the same stand-in the shape suite's truth mode uses. Skills: the classical pick and place with the table pinch for thin objects; no wrist look.
- **Fields on every episode and skill segment:** outcome, failure code, duration, step text, per-relation verdict with confidence, takeover flag, tier (`scripted`). Only successful episodes were saved, so every row says success; the fields matter for the VLA runs of row 3.9.
- **Yield:** per-object train demos 27-31 for pick and 18-21 for place for most objects. Thin ones: marble 12 pick / 7 place, coin 23 / 15, candle 12 place.
- **Not done:** the open-loop replay check (as for v1: replay the recorded actions alone and see the outcome) has not been run on this set; the code commit hash is not recorded.

Limits that apply on top of the list above: the gripper model is a placeholder until the lab confirms its model (row 5.8), the wrist camera mount is a placeholder, and the demos come from the classical skills'
ground-truth poses, so a VLA trained on them can at best match the classical tier on the objects the classical tier handles; the thin and fiddly objects (marble, coin) have both fewer demos and a lower scripted success rate.
