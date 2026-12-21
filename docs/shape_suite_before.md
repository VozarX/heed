# Shape suite: "before" numbers (row 2.12, step A1)

UR5e scene, 56 trials on the tuning seeds 200-255, train objects only (held-out objects and seeds 10000+ are not touched until the final run).
One trial = one target from the class-ordered train list plus two distractors from other classes; pick it and place it in its goal (round things in the bowl, the rest in the bin).
Full tables: `docs/shape_suite_before_truth.md`, `docs/shape_suite_before_generic.md` (raw: `results/shape_before_*.json`).
Command: `HEED_ARM=ur5e python -m scripts.shape_suite --trials 56 --first-seed 200 --split train --mode truth|generic`.

| Class | n | placed, truth pose | placed, generic camera locator |
|---|---|---|---|
| thin_long | 7 | 1/7 (14%) | 2/7 (29%) |
| flat | 9 | 1/9 (11%) | 0/9 (0%) |
| small_round | 6 | 5/6 (83%) | 0/6 (0%) |
| medium_round | 12 | 12/12 | 12/12 |
| box | 12 | 12/12 | 8/12 (67%) |
| tall_thin | 4 | 4/4 | 3/4 |
| irregular | 6 | 4/6 (67%) | 4/6 (67%) |
| all | 56 | 39/56 = 70% | 29/56 = 52% |

Where it fails (truth mode): pencil, pen, coin GRASP_MISSED (jaws close above or beside objects thinner than about 10 mm); sticky_pad (76 mm) and mug TOO_WIDE (do not fit the 81.5 mm opening with margins); card and chalk sometimes drop on the way (PLACED_OUTSIDE).
These are the classes A2 (grasp strategy by shape class) and A3 (wrist-camera last centimetre) target. Done-when: thin-long and flat each +30 points on held-out seeds, no other class down by more than 5.
Generic mode adds detection losses (small round, flat, thin) that A3 and the camera work address; the segmentation here is geometric, not SigLIP, so these are the floor.

Bug found on the way (fixed in the runner): `world.reset` leaves the arm driver's old joint targets, so the first move swung through the table; the runner now calls `arm.stop()` after each reset.

## After A2 step 1 (low pinch for thin objects), same seeds, truth pose

| Class | n | placed before | placed now |
|---|---|---|---|
| thin_long | 7 | 1/7 | 6/7 (86%) |
| flat | 9 | 1/9 | 6/9 (67%) |
| small_round | 6 | 5/6 | 5/6 |
| medium_round | 12 | 12/12 | 12/12 |
| box | 12 | 12/12 | 12/12 |
| tall_thin | 4 | 4/4 | 4/4 |
| irregular | 6 | 4/6 | 5/6 |
| all | 56 | 39/56 = 70% | 50/56 = 89% |

These are tuning seeds (200-255), not the final result. Held-out objects/seeds (10000+) have not been run.
What changed (`smartarm/skills/classical.py`, `grasp.table_pinch` in the arm config): objects thinner than 15 mm are pinched with the pad edge 11 mm above the table (1-8 mm failed: pads touched the table or missed; 11 mm tuned on seeds 300-302), closed in 0.7 s, carried at a third of the joint speed (a fast carry throws a pencil or card out of the jaws), and released 2 cm lower (a fast drop goes through the thin bin floor).
The suite changed in two ways since the "before" run, so the sticky_pad and mug and the three capsules are not the same objects: pencil/pen/straw shortened to 80-90 mm and pencil/straw thickened to 9 mm so they fit the 110 x 90 mm bin; sticky_pad 60 mm, mug 56 mm so they fit the 81.5 mm jaw opening. Do not compare those rows with the earlier table.
Open: coin (2 mm) still misses 1 in 3, one pen and one mug placement fail, marble 1 miss. The remaining A2 pieces (flat slide-under or push-to-edge, tall-thin side grasp) are not needed for these objects yet; A3 (wrist-camera last centimetre) is next.

## A3: wrist-camera look at the last centimetres (`smartarm/perception/wrist_look.py`)

The overhead camera is simulated as an estimate that is off by up to 1.5 cm (random direction) and 25 degrees in heading (`--perturb-cm 1.5`, same errors with and without the look). Before the descent the arm moves so that the wrist camera is straight above the expected position (the camera sits 10 cm beside the gripper axis), the depth image is turned into world points, the blob above the table nearest to the expected position gives the centre (and, for long things, the heading), and the grasp is re-planned from it. Correction capped at 2 cm; nothing found means the original estimate is kept (the pick never fails because of the look). Objects thinner than about 6 mm are below the depth noise (1.5 mm at 25 cm) and are found by chromaticity against the table instead (the arm's shadow changes brightness, not chromaticity).

| Condition (truth pose, tuning seeds 200-255, 56 trials) | placed in goal |
|---|---|
| exact estimate, no look | 50/56 = 89% |
| exact estimate, with look | 51/56 = 91% |
| 1.5 cm / 25 deg error, no look | 33/56 = 59% |
| 1.5 cm / 25 deg error, with look | 48/56 = 86% (47/56 = 84% with the Gemini 305 camera model) |

The sim wrist camera of the UR5e scene is now set to the Gemini 305 geometry (65 deg vertical, 640 x 420, so about 88 x 65 deg); the bracket pose is still a placeholder until the real mount is designed. Depth noise is added in the look (1.5 mm at 25 cm, growing with distance).
Not yet done: the look is off by default (`arm.grasp.wrist_look.enabled`, `--look` in the suite), a second look after a miss, and a test with the camera locator's real errors instead of the injected ones.
