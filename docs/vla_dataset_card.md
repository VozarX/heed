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
