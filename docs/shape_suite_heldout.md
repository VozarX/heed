# Shape suite: held-out runs (row 2.12, Dec 21-22 2026)

UR5e scene, 56 trials per condition, held-out objects only (straw, coaster, grape, tennis, brick, purple_block, spray, l_block). Tuning (pinch height, close time, carry speeds, release height, look cap and thresholds) used the train objects on seeds 200-499. Each round of held-out seeds was used once for the numbers below; what I changed between rounds is listed, so read the last round as the result and the earlier ones as the history.

| Round | Seeds | What it showed | What changed afterwards |
|---|---|---|---|
| 1 | 10000-10055 | coaster (70 mm) and tennis ball (66 mm) are wider than the 2F-85 can take with the pick margin: TOO_WIDE in every condition (14 of 56 trials). A mistake in the held-out set, not a skill result (before 34/56 = 61%, after 39/56 = 70%). | coaster and tennis resized to 56 mm |
| 2 | 11000-11055 | before 79%, after 91%, estimate error 61% / with look 89%. Flat class only 3/7 to 4/7: the coaster fell out of the jaws on the carry (3 of 7). | thin objects sank through the 4 mm container floor (coin at z = 0): floors now reach 2 cm below the table, tops unchanged; discs thinner than 6 mm are carried at 0.15 of the joint speed (0.33 for other thin things) |
| 3 | 12000-12055 | (partial: before and after only) before 73%, after 89%; flat 4/7. | the same carry fix, found by tracing the failing seeds |
| 4 | 13000-13055 | the result for exact and estimate-error conditions (below) | the generic mode's lift check (carry to the home pose) ran at full speed and threw thin objects out: now slow |
| 5 | 14000-14055 | the result for the real overhead detection (below) | - |

## Round 4 (seeds 13000-13055): truth pose, placed in the goal

| Class | n | before (no low pinch) | after A2 | 1.5 cm / 25 deg estimate error | same + wrist look (A3) |
|---|---|---|---|---|---|
| thin_long (straw) | 7 | 0/7 | 6/7 | 2/7 | 6/7 |
| flat (coaster) | 7 | 1/7 | 7/7 | 5/7 | 7/7 |
| small_round (grape) | 7 | 6/7 | 6/7 | 5/7 | 7/7 |
| medium_round (tennis) | 7 | 7/7 | 7/7 | 7/7 | 7/7 |
| box (brick, purple block) | 14 | 14/14 | 14/14 | 7/14 | 14/14 |
| tall_thin (spray) | 7 | 7/7 | 7/7 | 6/7 | 7/7 |
| irregular (l_block) | 7 | 7/7 | 7/7 | 5/7 | 6/7 |
| all | 56 | 42/56 = 75% | 54/56 = 96% | 37/56 = 66% | 54/56 = 96% |

Each class is one or two objects at 7 trials each, so intervals are wide (7/7 is 65-100%).

## Round 5 (seeds 14000-14055): the real overhead detection (generic locator, no injected error)

| Class | n | generic locator | generic locator + wrist look |
|---|---|---|---|
| thin_long | 7 | 7/7 | 7/7 |
| flat | 7 | 7/7 | 7/7 |
| small_round (grape) | 7 | 2/7 | 1/7 |
| medium_round | 7 | 7/7 | 7/7 |
| box | 14 | 13/14 | 13/14 |
| tall_thin | 7 | 7/7 | 6/7 |
| irregular | 7 | 7/7 | 7/7 |
| all | 56 | 50/56 = 89% | 48/56 = 86% |

Detection finds all 56 targets. The grape is the weak point: picked 6 of 7 but it ends outside the bowl (PLACED_OUTSIDE, 3-5 of 7), and the look does not help it here. Why is not diagnosed. In this mode the look makes no difference overall (89% vs 86%, inside the noise); it matters when the planning estimate is off by more than the real detection is.
Before the lift-check fix the same mode gave 41/56 = 73% on seeds 13000+ (flat 1/7, small round 2/7): every flat pick was thrown out of the jaws during the check.

## Against the done-when for row 2.12

- thin-long +30 points: met (0/7 to 6/7).
- flat +30 points: met (1/7 to 7/7), after the carry and floor fixes; the first attempt (round 2) missed it.
- other classes not down by more than 5 points: met (all equal or better).
- A3 under a 1.5 cm / 25 deg estimate error: 66% without the look, 96% with it.

Caveats: held-out objects were resized after round 1 and the skills were changed between rounds after tracing failures (the list above), so the claim "held-out, never looked at" holds for the objects' identities only; the real test of the changes is rounds 4 and 5, whose seeds were not seen before. The grape in the bowl in generic mode, the 2 mm coin on the train set, and the camera-less demo of the full tidy on shapes are open. The suite objects were sized to fit the 2F-85; a bigger or smaller gripper changes what counts as too wide.

## Why the grape fails with the real detection (diagnosed Dec 22)

Seeds 14000-15055 generic mode: the grape (small ball, 19 mm) was picked 6 of 7 but ended outside the bowl in 3-5 of 7. Traces of single trials show the grape leaving the jaws at speed (it ends 1-2 m away, below the table), at different moments: during the lift-and-check move to the home pose, or on the carry.

What the checks showed:
1. The lift check (carry to the home pose, run only with a scanner) ran at full speed. Slowing it to half speed took the grape from 1/10 to 8/10 placed (the cherry, 16 mm, was already 10/10 in that mode). Fixed: small balls (under 25 mm, round footprint) are carried at half speed everywhere; the banana is excluded by its length (a first version slowed it too and broke its test).
2. The grasp itself is marginal. The tip sits 6 mm above the ball's centre (`grasp_drop -6 mm`, chosen for the thin banana), so the pad's lower edge is about 1.5 mm above the equator: the ball is wedged between pad edges and not enclosed. Going lower (-3 mm, 0) made it worse, 0/10, and closing slower made it worse (3 s: 0/10), faster did not help (0.2 s: 7/10). I do not know why a lower grasp fails; the pad edge geometry is the first suspect.
3. The detection under-estimates the ball (half width 7-8 mm against 9.5 mm true, because only part of it is seen), which narrows the opening slightly; the truth-pose runs (exact radius) place the grape 6/7.
4. The 8 mm marble is not detected at all by the overhead locator in single-object scenes (0/10 NOT_DETECTED): its cap above the 6 mm height threshold is under the 40 pixel minimum. The grape and cherry are above it.

After the fixes a fresh round (seeds 15000-15055, generic locator) gave 49/56 = 88% placed; small round 3/7, still the weak class (all four failures PLACED_OUTSIDE). Open: the grasp height for balls under 25 mm, and the detector's size threshold. Not tuned on these seeds.
