# Row 3.2: the simulator demo dataset for SmolVLA (plan, Dec 19)

Goal: several hundred randomized, successful pick (and later place) demonstrations, in a format SmolVLA's training code reads directly, so that
3.3 (fine-tune) can start the day a GPU is available (3.1). Everything here runs on the laptop or in the sandbox: no GPU needed.

## What already exists (row 1.9)

- `smartarm/recorder.py` (`DemoRecorder`) writes a LeRobot **v2.1** layout: per-episode parquet (`observation.state` = 6 joint positions,
  `action` = 6 joint position targets in force, timestamps, task index) + one h264 mp4 per camera + `meta/` (info, episodes, tasks).
  Skill segments (skill, args, first/last frame, success) go into `meta/episodes.jsonl`.
- `scripts/record_demos.py` records whole hero-task episodes ("tidy the table…"), ground truth, seeds 2000+, 10 fps, overhead + wrist at half size.
- `datasets/hero_gt`: 3 episodes, 2674 frames, 4.8 MB. **Never loaded with the `lerobot` package itself.**

## Stage 0 result (Dec 20): passed

`scripts/lerobot_check.py --smolvla` on the laptop: v3.0 dataset loads (pyav backend; torchcodec needs system FFmpeg), batches stack, SmolVLA runs a forward pass
on CPU (loss 0.104). What training needs that the recorder does not do itself:
- **Camera names:** the policy expects `camera1..camera3`; our `overhead` -> `camera1`, `wrist` -> `camera2` through the pre-processor's `rename_observations_processor` rename map. The missing third camera is accepted.
- **Action chunks:** the policy takes 50 future actions per sample (`delta_timestamps` from `resolve_delta_timestamps`): 1.7 s at 30 fps, 5 s at 10 fps.
- **Device:** override `device_processor` to cpu on a laptop; training on a GPU keeps `cuda`.

## Decisions

1. **One episode = one skill, one sentence.** Not the whole tidy. Prompts are the goal-graph steps ("pick up the apple", later
   "put the apple in the bowl"), so 3.5 can hand the Executive's next step straight to the VLA (the π0.5-style subtask idea in the checklist).
   The recorder already marks skill boundaries; a pick episode starts at the home pose and ends after the lift (object held about 7 cm up).
2. **Format: v3.0** (checked Dec 20: lerobot 0.4.4 refuses our v2.1 with BackwardCompatibilityError). The recorder keeps writing v2.1 (many small episodes, parallel processes, resumable);
   `scripts/to_lerobot_v3.py` computes the per-episode stats the official converter needs and converts a COPY at the end. Always convert after merging, never during recording.
3. **Frame rate 30 fps** (up from 10), matching typical SO-101 LeRobot datasets and SmolVLA's action chunks. Re-check in the pilot: if rendering
   makes it too slow, 15 fps is the fallback; never mix rates in one dataset.
4. **Cameras: overhead + wrist**, the two the real arm will have, under the names the policy config expects (`observation.images.<name>`).
   Image size checked against SmolVLA's preprocessing in stage 0 (it resizes; store no larger than needed).
5. **Actions: absolute joint position targets, radians, in the simulator's joint order.** The real SO-101 in LeRobot uses its own units and
   calibration; the conversion is written down in `info.json` and handled in 3.5/sim-to-real, not hidden in the data.
6. **Successful demos only**, checked with ground truth (object lifted and held; for place: inside the container). A pick that needed a retry
   or a nudge is kept only from the successful attempt onward (the recorder starts a new episode at the retry), so the policy never learns to miss.
7. **Seeds.** Demos use 2000+ (as in 1.9): train 2000–2799, validation 2800–2899. Evaluation for 3.6 stays on 1000+ (S0/S1/S2),
   which no demo touches. Dev/tuning seeds (0–499) are not used for demos either.

## Randomization (what changes between episodes)

| what | how | why |
|---|---|---|
| layout | the world's normal spawn sampler, per seed | positions across the reachable fan |
| which objects are on the table | random subset of the six, 2–6 objects | neighbours and clutter vary |
| target object | balanced over the six (about equal episodes each) | no object under-represented |
| object yaw | already random | grasp direction varies |
| containers | default and `wide` presets, half each | the policy sees both sizes |
| lighting, table and object colour | small random changes (stage 2, optional) | first step toward sim-to-real |
| camera pose | ±1 cm / ±2° jitter of the overhead camera (stage 2, optional) | the real mount will not be exact |

## Size and cost (estimates; the pilot replaces them)

- A pick is about 8–10 simulated seconds: ~270 frames at 30 fps. Software rendering is about 0.1 s per frame per camera, so ~1 minute of wall time per episode.
- **First target: 600 pick episodes** (100 per object) ≈ 10 CPU-hours: 4 parallel processes ≈ 2.5 h, resumable (the recorder appends).
- Then **300 place episodes** (50 per object, bowl/bin), same rules.
- Storage: 1.9 measured ~1.8 KB per frame for both videos at half size → 600 × 270 frames ≈ 300 MB. Fine for the laptop and for upload.

## Stage 1 status (Dec 20)

`scripts/record_skills.py` written and run for 3 episodes in the sandbox: 3/3 saved, 250-278 frames (about 8.7 s at 30 fps), about 48 s wall time per episode on one CPU process.
Target cycles over the six objects by seed, table holds 2-6 objects, seeds outside 2000-2899 are refused, `--stride` splits seeds over parallel processes.

## Stages

0. **Format check (half a day).** Install the `lerobot` version we will train with (in a separate venv, it pins its own torch); load `datasets/hero_gt`
   with its loader; convert if needed; print one batch the way SmolVLA's training script sees it (camera keys, image size, state/action shapes,
   task text). Fix the recorder until a real training script accepts a 3-episode dataset without errors. **Nothing big is recorded before this passes.**
1. **Per-skill recording.** `scripts/record_skills.py --skill pick --episodes N --first-seed 2000 --containers default|wide --out datasets/pick_v1`:
   random subset and target, one pick per episode, success check, 30 fps. Resumable, parallel-safe (one output dir per process, merged after).
2. **Pilot: 30 episodes.** Measure seconds per episode, frames per episode, success rate of the scripted pick (episodes thrown away), size.
   Look at 5 videos by eye. Replay the recorded actions open-loop in the simulator from the same start: the object must be lifted again
   (proves state and action are aligned and the timing is right).
3. **Full pick set: 600 episodes**, then the place set: 300. Dataset card in `datasets/<name>/README.md`: seeds, randomization, success rate,
   code version (git hash).
4. **Upload** to wherever 3.1 trains (Hugging Face Hub, private, or the cluster's disk).

## Done when (row 3.2)

- At least 600 successful pick episodes and 300 place episodes, balanced over the six objects, seeds 2000–2899 only.
- The `lerobot` loader reads the dataset and a SmolVLA training step runs on a CPU batch of it (no GPU needed for one step).
- Open-loop replay reproduces success on 10 random episodes.
- Tests: recorder writes 30 fps, per-skill episodes start at home and end after the lift, a failed pick is never saved, seed ranges are enforced.

## Risks

- **LeRobot format/version drift.** Handled by stage 0 before anything big.
- **Scripted demos are very regular** (same approach height, same speed). A VLA trained only on them may be brittle; randomizing speed slightly
  and recording a few recovery-from-perturbation demos are the follow-ups if 3.6 shows it.
- **Sim-to-real gap.** Plain MuJoCo rendering looks nothing like a camera image. Stage 2 randomization is the cheap first step; the real fix
  is mixing in real teleop demos once the SO-101 exists (Phase 5).
