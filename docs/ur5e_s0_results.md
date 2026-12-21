# UR5e in the simulator: Phase 1 S0 (row 5.2)

Dec 20, 2026. Scene: UR5e + Robotiq 2F-85 (placeholder gripper), arm profile `ur5e`; hero task "tidy the table" (3 fruit to the bowl, 3 blocks to the bin).
Split S0, naive order, default containers. `HEED_ARM=ur5e python -m scripts.evaluate --splits S0 --episodes 40 ...` (and `--perception --namer oracle` for the camera runs).

## Which seeds are clean

- **Seeds 1000-1019: not clean.** The first full run on them (0/20, apple and banana never picked) is what showed the fixes needed (stiffer arm servos in the simulator, tip 6 mm above the
  object centre); seeds 1000 and 1001 were also used in debugging runs. The numbers are reported, but they are a development result.
- **Seeds 1020-1039: clean.** Run once, after the last code change, nothing tuned on them.

| Run | Seeds 1000-1019 (development) | Seeds 1020-1039 (clean) | All 40 (Wilson 95% CI) |
|---|---|---|---|
| UR5e, ground truth | 19/20 | **20/20** | 39/40 = 98% (87-100%) |
| UR5e, camera positions, oracle names | 18/20 | **15/20** | 33/40 = 82% (68-91%) |
| SO-101, camera positions, oracle names (same seeds, same code) | 19/20 | 18/20 | 37/40 = 92% (80-97%) |

(The Phase 1 final numbers for the SO-101, `docs/phase1_results.md`, are 90% ground truth and 90% camera only with the SigLIP namer.)

## What this says

- **Skills on the UR5e work:** with ground-truth positions it tidies the table in 39 of 40 episodes, as well as the SO-101 did. Only failure: seed 1017 (banana, the open fingers hit a neighbouring object).
- **Camera path is weaker on the UR5e scene:** 75% against 90% on the clean seeds (n = 20 each, so the intervals overlap, but the direction is clear). Of the 39 failed steps over the 20 clean episodes (many are retried and recovered), `NOT_DETECTED` is the largest group (15: an object is not found by a later re-scan), then `SLIPPED` (10), `GRASP_MISSED` (9) and `PLACED_OUTSIDE` (5); seed 1031 ended 5/6 with no failed step at all. At the start of an episode discovery finds all six objects within 6 mm
  (checked on seeds 1023, 1025, 1031 for both arms), so the misses arise later in the episode. To investigate (the arm in view from the overhead camera, the container rims, the wrist re-scan).
- **Not run here:** camera-only with the SigLIP namer (the sandbox has no model weights; the colour namer scores 0/20 on both arms, so it says nothing). On the laptop:
  `HEED_ARM=ur5e python -m scripts.evaluate --perception --namer siglip --splits S0 --episodes 20 --out results/ur5e_s0_cam`.

## What the port changed (SO-101 numbers unchanged; all in the arm profile)

Five IK joints (wrist 2 solved so the gripper stays vertical), symmetric jaws (tip frame on the object), a measured pad-gap curve, finger joints tabulated against the command for the pad-collision
check, tip 6 mm above the object centre, arm servos 10x stiffer in the simulator. See `docs/ur5e_plan.md`.
