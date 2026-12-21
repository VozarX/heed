# Picking an object out of the bowl or the bin (Phase 3 start)

Dec 19, sandbox, ground truth, existing `pick` skill, one object alone in the container, 5 spots each (centre and +-15 mm in x and y). Seed 9600 layout.
Not tuned on any evaluation seed; this is a design finding, not a result.

| containers | apple | orange | banana | block | total |
|---|---|---|---|---|---|
| default (bowl floor radius 5 cm, bin 11 x 9 cm inside) | 0/5 | 0/5 | 4/5 | 3/5 | 7/20 |
| bowl 5.5 cm, bin 12 x 10 cm | 4/5 | 2/5 | 3/5 | 3/5 | 12/20 |
| **bowl 6 cm, bin 13 x 11 cm ("roomy")** | 5/5 | 5/5 | 5/5 | 5/5 | **20/20** |
| bowl 7 cm, bin 15 x 13 cm | 5/5 | 5/5 | 5/5 | 5/5 | 20/20 |

**Why:** the fixed pad is 48 mm wide and its back edge stands about 41 mm from the object. In the default bowl (rim radius 6.3 cm, flaring 20 degrees) it touches the wall
at every jaw direction, so the skill's collision check refuses the grasp (COLLISION). Nothing is wrong with the grasp itself. The same gripper will meet the same
limit with a real bowl: **pick a bowl whose flat floor is at least 12 cm across (rim about 15 cm) and a bin at least 13 x 11 cm inside.**

**Two small skill fixes (in `smartarm/skills/classical.py`, no effect on objects on the table):** an object lying on a container floor is grasped
`floor_z` higher (`_floor_under`), and the pad check no longer counts the bowl or bin floor as an obstacle (it already ignored the table).

**Preset:** `smartarm.config.with_preset(cfg, "roomy")` (bowl 6 cm, bin 13 x 11 cm, centres moved to y = -0.17 / +0.17 so six objects still fit on the table: 43/43 layouts;
without moving the centres only 33/43). Use it in the app with `--containers roomy`. Phase 1 results and the default config are unchanged.

**Still open (found with the same test):** after "tidy the table" the containers are crowded (three fruits in the bowl, three blocks in the bin). Picking one
object out of the crowd fails with COLLISION: the pads touch the neighbours. A lone object works. Next: choose the least crowded object first, or push the
neighbours aside, then measure on S6 (resume from a partly tidied table) with the held-out seeds untouched.

## Stage 0 on S6-style start states (row 2.10; development seeds 200-219, ground truth, `scripts/s6_diagnose.py`, raw rows in `results/s6_diag/`)

Every object that must come out of a container (the 1-2 objects the S6 start puts in the wrong one), picked on a fresh copy of its start state.

| containers | objects to take out | lifted | failures |
|---|---|---|---|
| default | 32 | 4 (12%) | COLLISION by a wall 21, by another object 1, GRASP_MISSED 6 |
| roomy | 33 | 3 (9%) | COLLISION by a wall 15, wall + neighbour 5, other object 1, GRASP_MISSED 9 |

**This corrects the lone-object result above:** bigger containers do not help on S6, because the S6 start packs 3 to 5 objects into the container (25 of 32 are in a container with 3+ objects,
every object touches a neighbour). Container size is necessary (a lone object: 7/20 default, 20/20 roomy) but not sufficient. What is left is **clutter plus wall**: the fixed pad stands about
41 mm from the object, so an object 2 cm off the bowl's centre puts the pad against the wall, whichever way the jaws point, and the neighbours take away the rest.

Reading for stage 1: wall-aware jaw direction (fixed pad on the side of the container centre, moving jaw toward the wall) is the first thing to test; a finger sweep that also counts the neighbours would
at least name the real blocker; drag-to-centre (stage 2) is likely needed for the touching cases. Seeds 6000-6019 stay untouched for the final S6 number.

### Stage 1, first step: more jaw directions inside a container (same seeds 200-209, 18 objects)

`ClassicalSkills.wall_aware` (default on): inside a container, after the usual 2-4 jaw directions, also try every 15 degrees; the pad check keeps only those that clear walls and neighbours.
Lifted: default containers 2/18 -> 3/18, roomy 1/18 -> 3/18. A small gain. Failures that remain: wall 10 / 7, GRASP_MISSED 3 / 7 (grasps that were refused before are now tried and slip).

Why direction is not enough (`$HOME/exp_az.py` style check, 24 directions per object, pad contacts at the grasp pose and while closing): for the S6 objects almost every direction is blocked by BOTH a wall
(fixed pad or moving jaw) AND a neighbour. The S6 start drops objects 3 cm above each other, so neighbours overlap in footprint (gaps of -5 to -11 mm: they rest on each other). Only 1-5 of 24 directions are clear
for the apple in the bin, none for the blocks in the bowl. So the next stage has to change the scene, not the grasp: drag the object (or the neighbour) toward the open side or the centre, then pick.

### Taking an object out after a full "tidy the table" (the case a user asks for in a demo) — dev seeds 200-205, ground truth

Tidy all six, then take ONE object (each of the six in turn, on a fresh tidy) to a table region (`in_region(obj, left_half|right_half)`), through the normal Executive (pick, nudge as recovery, place).

| containers | tidy | taken out |
|---|---|---|
| default (bowl floor r 5 cm, bin 11 x 9 cm) | 3/3 (seeds 200-202) | 2/18 (11%) |
| roomy (r 6 cm, bin 13 x 11 cm) | 3/3 | 3/16 (19%) |
| **wide (r 8 cm, bin 18 x 14 cm, centres y = -/+0.19, x 0.17)** | 6/6 | **20/33 (61%)** |

(The runs were cut at ~160 s, so the counts differ by a few objects per row; the "wide" tidy is also 6/6.) The existing `nudge` cannot help inside a container: it needs room behind the object for a 14 mm paddle, and
there is 1-7 mm between an off-centre block and the wall. What helps is room: with a wide container three objects do not touch each other or the wall, and the existing pick with the extra jaw directions works.

**Design rule for the real arm (with the SO-101 gripper): a bowl whose flat floor is about 16 cm across (rim about 19 cm) and a bin about 18 x 14 cm inside** for "take it out again" to be reliable;
12 cm / 13 x 11 cm is enough only when the object is alone in it. Preset `wide` = those sizes in the simulator (`with_preset(cfg, "wide")`, app flag `--containers wide`).
Phase 1 numbers keep the default containers.

### What still fails in "wide", and spreading what is put into a container (dev seeds 206-217, tidy, then each object out to a table region)

| setting | taken out | apple | orange | banana | blue | green | purple |
|---|---|---|---|---|---|---|---|
| wide, release at the container centre (as before) | 35/63 (56%) | 1/11 | 5/11 | 5/11 | 6/10 | 10/11 | 8/9 |
| wide + spread release spots (`free_spot_release`, `bowl_free_spots`, bowl spots within 0.75 of the floor radius) | 44/71 (62%) | 1/12 | 6/12 | 4/12 | 11/11 | 12/12 | 10/12 |
| same, spots within 0.5 of the floor radius | 42/70 (60%) | 0/12 | 1/12 | 9/12 | 10/10 | 12/12 | 10/12 |

- **Blocks in the bin are fixed by spreading**: 24/30 -> 33/35 -> 32/34. Releasing at the bin's centre piled the blocks on top of each other.
- **Fruit in the bowl are not fixed**: 11/33 -> 11/36 -> 10/36, the differences are noise at this sample size. Where apples lie after a tidy (55-62 mm from the bowl centre in a 80 mm floor) they touch the sloped wall; with every spot
  moved inward the neighbours block instead. The two failure families: the pick itself (COLLISION: the fixed pad or the moving jaw hits the wall or a neighbour; no candidate direction is clear) and **the place afterwards**:
  a sphere put down in `left_half` (`place_at`) sometimes rolls out of the region (PLACED_OUTSIDE), so part of the apple's score is a place problem, not a pick problem.
- The app turns the spreading on with `--containers roomy|wide`; the defaults of the skill (Phase 1) stay off.

**Next candidates:** (1) a gentler release for spheres onto a table region (lower drop, or a rim to stop rolling), (2) bowl with a flatter floor and a lip instead of a 20-degree slope (a hardware choice: a flat-bottomed salad bowl), (3) a drag only if a free
side exists. Final S6 on seeds 6000-6019 is still to do, default and wide.

### Bowl shape and sphere release (Dec 19, dev seeds 206-211, wide size, spread release)

| bowl | taken out (35 tries) | apple | orange | banana | blocks |
|---|---|---|---|---|---|
| 20-degree dish (`wide`, 12 seeds) | 44/71 (62%) | 1/12 | 6/12 | 4/12 | 33/35 |
| 8-degree sides (`wide_flat`) | 18/35 (51%) | 0/6 | 2/6 | 2/6 | 14/17 |
| vertical sides (`wide_straight`) | 19/35 (54%) | 0/6 | 0/6 | 4/6 | 15/17 |

A steeper bowl does not help the fruit. With vertical sides the failures change kind (more GRASP_MISSED: the grasp is allowed and the sphere slips out) but not number, so **the bowl's shape is not the lever**. Of 55 failed take-outs
in the wide runs, the first failing step was: pick COLLISION 35, pick GRASP_MISSED 13, place_at PLACED_OUTSIDE 7 (13%). A gentler sphere release onto a table region could win at most that 13%, so it was not built.

### S6 on seeds 6000-6019, once (`scripts/s6_final.py`, rows in `results/s6_final/`)

These seeds gave the Phase 1 S6 number (0/20), so they are a before/after on the same layouts, not untouched.

| containers | episodes fully tidy | objects taken out of the wrong container | destructive moves | crashes |
|---|---|---|---|---|
| default (Phase 1 S6: 0/20) | 0/20 | 2/30 (7%) | 0 | 0 |
| wide + spread release | 4/20 | 9/30 (30%) | 0 | 0 |

Done condition of row 2.10 (at least half of the objects that must come out do): **not met** (7% and 30%). Nothing was ever dropped or knocked out of a correct container (destructive 0).
