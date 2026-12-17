# Phase 1 notes: scripted pick and place in simulation

Status as of 2026-12-16 (evening). Ground-truth object poses stand in for perception (1.7-1.8 replace them).

## Results (seeded, headless)

| Test | Result |
|---|---|
| 1.2 grasp physics: `scripts/grasp_trials.py --place`, 234 picks (6 objects x 39 layouts, seeds 100-138) | **held 213 of 214 attempted grasps = 99.5% (95% CI 97.4-99.9%): target met.** Placed in the right container 213/213. Refused before trying: 20 blocked by a neighbour or wall, 0 out of reach |
| Nudge on those 20 blocked picks | 14/20 freed and then picked. Failures: 2 neighbour where the paddle must go, 2 no push helps, 2 slid too far and blocked again |
| 1.5 full tidy: `python -m scripts.run_tidy`, final code incl. the banana yaw fix, fresh seeds 400-449 and 450-494 (95 episodes) | **87/95 = 92% (95% CI 84-96%)**, ~98% of objects placed. Before the fix: 102/115 = 89% (CI 82-93%). Point estimate is above the 90% target, the lower bound is not. 6 of the 8 failed episodes in the last 50 involve the orange |
| Unit tests | 56 pass; mutation checks on the Executive's retry and recovery logic |

The five tidy failures are all cascades: a first try goes wrong (a banana grasp slips, or an orange bounces out
of the bowl on a full bowl), and the object ends up out of reach or against the bin wall where no skill can fix
it. Recovering objects that land out of reach is Phase 4 work (4.4); counted as known limits here.

## The workspace (configs/default.yaml, docs/grasp_reach_map.txt)

`scripts/grasp_reach_map.py` runs the full grasp planner (every object kind, several orientations, collisions
off) over a polar grid. The arm can grasp everything from 0.12 to 0.27 m from the shoulder at +-42 deg; inside
0.12 m it cannot fold back far enough to stay upright. The spawn fan is now 0.12-0.26 m at +-40 deg (was
0.11-0.25 at +-38). The earlier far-corner failures were a planner bug, not reach: it picked a jaw direction
first and checked the descent afterwards; it now only accepts directions whose descent works.

## What the simulator needed (and why; do not undo)

1. **Box pads on the jaws.** The SO-101 jaw meshes collide as convex hulls, which fill the gap between the
   fingers: objects were squeezed out past the fingertips. The meshes now collide only with the arm; two
   box pads (`world.py: _JAW_PADS`) carry all contact with objects and the table.
2. **Moving pad tilted to be parallel at gripper = 0.45.** The moving jaw hinges at the back, so at smaller
   openings the faces form a wedge. A wedge that diverges toward the tips rolls balls out of the grip;
   one that converges holds. Tested: parallel at 0.15/0.25/0.35 loses oranges or apples, 0.45 holds all four
   object kinds.
3. **Elliptic friction cone, impratio 10, 3 no-slip iterations.** The default soft pyramidal cone let a held
   banana creep out under load; with these settings it holds 9/9.
4. **Gripper servo force capped at 0.8 N m** (`sim.gripper_force`). At the 3.35 N m stall torque the sim
   crushes light objects (9 mm penetration into a banana).
5. **Pad rolling friction 0.1, condim 6.** Without it a sphere squeezed between flat pads rolls out.

## What the skills needed

- Open the gripper only as far as the object needs (`_opening_for`): wide open, the moving jaw swings down
  into the table.
- Plan the jaw direction explicitly with a sign: the fixed pad stands half the object's width plus 6 mm away
  from its centre, so the tip position follows from the chosen direction. Spheres try 8 directions, boxes 4,
  capsules 2 (across the long axis; the capsule axis is its local z, not the body yaw).
- The IK must use the wrist roll that was chosen, not the last one tried (cost one afternoon: the arm
  descended 15 mm off target).
- Swept-pad collision check against everything but the target (`_pad_collision`); refusals come back as
  `COLLISION` so the Executive can try another object first.
- Carry between two upright poses in joint space. A straight tip line tilts the gripper up to the tilt limit
  and balls roll out.
- A pick only counts as held if the object rose, is near the gripper and the jaws stopped on it (not fully
  closed): a fully closed gripper with an object sitting on top was a false success.
- Executive: a failed relation is retried after something else succeeds (a blocked object may be free
  by then); the replanner is asked only when nothing else is left to try.
- Recovery skills by failure code: `Executive(recoveries={FailureCode.COLLISION: "nudge"})` is the default.
  A recovery that succeeds lets the step be retried even when its code is not retryable on its own. New
  recovery skills (re-detect, re-grasp, push out of a corner) plug in the same way.
- Nudge (`ClassicalSkills.nudge`): the closed jaws make a paddle about 50 x 14 mm. It goes down on the
  crowded side (14 mm of room needed) and sweeps 3.5 or 5 cm. A direction is kept only if the pick planner
  could grasp the object where it would land; the shortest such push wins. Objects can slide further than
  planned (up to 10 cm seen); the re-pick checks again.
- Tried and reverted: releasing over the emptiest spot of the container instead of its centre. Round fruit
  rolled over the rim more often (72/80 vs 75/80 tidies).
- Planning speed: IK stops iterating once converged and warm-starts from the previous solution; a pick plan
  went from 1.2 s to 0.15 s.

## Spawn layout

Objects keep 16 mm between footprints and 18 mm from the bowl and bin (was 8 and 15). Larger gaps make some
seeds impossible to lay out. The simulated jaw pads are 25 mm thick; the real SO-101 jaws measure 10-20 mm in
the mesh, so the sim refuses slightly more crowded grasps than the real arm would.

## Next

1.6 evaluation harness with splits (S1 position shift should include the 0.26-0.27 m edge), then 1.7-1.9
perception v1. Re-measure 1.2 and 1.5 once perception replaces ground truth: position errors will change the
failure pattern. Real-arm note: the wedge and pad geometry are properties of this model; the real fingers are
rubber-tipped and the numbers above are sim settings, not calibration.

## Banana yaw bug (found while settling 1.5)

The capsule geom is rotated so its long axis is the body's **x** axis (`world.py`), but `yaw_of` read the body's z axis, which is always vertical for a lying capsule. The yaw then came out as 0 or numerical noise, so the jaws often closed along the banana instead of across it (GRASP_MISSED with a fully closed gripper). Fixed in `smartarm/skills/ground_truth.py`; 8/8 test bananas lift now, and the tidy runs lost most banana failures. The earlier "capsule yaw from R[:,2]" note was wrong. A regression test on yaw would be worth adding.

## Remaining tidy failures (orange)

1. A neighbouring pick shoves the orange toward the base, inside the 0.12 m minimum reach (seed 330: apple pick moves it from 0.165 to 0.111 m). The nudge only fires on COLLISION, and can't push outward from inside the arm's own reach.
2. A lifted orange bounces out of the bowl and off the table (seed 346, PLACED_OUTSIDE).
3. A pick sweep knocks an object off the table (seed 330, green_block).
Picking rollers first (checklist 2.8) addresses 1 and 3; 2 needs a gentler release (lower drop height).

## 1.6 Evaluation harness

`python -m scripts.evaluate --splits S0,S1,S2,S6 --episodes 40 --out results/phase1_baseline --workers 3`
(code in `smartarm/evaluation.py`, tests in `tests/test_evaluation.py`).

- Every finished episode is appended to `episodes.jsonl`; reruns skip finished episodes (`--budget` stops cleanly,
  `--redo` discards the chosen splits after a code change). Outputs: `episodes.jsonl`, `summary.json`, `report.md`.
- Seeds: 0-99 development, 100-199 grasp trials, 200-499 tidy tuning, **1000+ evaluation** (S0 1000, S1 2000, S2 3000,
  S6 6000). Never tune on those.
- S0 fresh layouts of the seen objects. S1 bowl and bin each moved 2/5/10/15 cm in a random direction (cycled by
  episode); if the move leaves no room for a layout the directions are redrawn. S2 sizes (spheres x0.89-1.16, banana
  x0.9-1.2, blocks x0.85-1.2) and colours changed. S6 three objects start in the right container, one or two in the
  wrong one, the rest on the table.
- Each episode logs success, objects placed, sim time, failed-step codes, unplaced objects, nudges, replans, and for S6
  objects that went from right to wrong and redundant pick-ups. A crash is logged as a failed episode (`error`).
- 40 episodes a split, 3 workers: about 4 minutes for all four splits on the laptop.

### Baseline (classical skills, ground truth, 160 episodes, seeds 1000+/2000+/3000+/6000+)

| Split | Full tidy | 95% CI |
| --- | --- | --- |
| S0 | 38/40 = 95% | 83-99% |
| S1 | 22/40 = 55% | 40-69% |
| S2 | 24/40 = 60% | 45-74% |
| S6 | 3/40 = 8% | 3-20% |

What the numbers say:
- **S0 confirms 1.5** on seeds the code was never tuned on (95%, CI 83-99%).
- **S1 is mostly the arm's reach.** Both containers inside the grasp band: 22/26; one outside it: 0/14. By shift: 2 cm 9/10,
  5 cm 10/10, 10 cm 3/10, 15 cm 0/10. Reported in `by_in_reach` so a wider-reach arm (lab arm) can be compared fairly.
- **S2 failures are bin capacity, not object size.** The third block lands on the first two in the middle of the bin
  (stack height 0.08 m), and `is_in_container` rejects it above the rim. `place` releases over the centre every time.
  A free-spot release (tried in 1.5 for S0, which only has 0.03 m blocks and was neutral or worse there) would fix this.
- **S6 fails on picking out of a container.** 128 COLLISION steps: the pads hit the bowl or bin wall. No destructive
  moves and no redundant pick-ups: the Executive leaves finished objects alone. Needs a retrieve-from-container skill
  (checklist 4.4).

## 1.7 Perception: mask + depth -> pose (geometry done, open-vocabulary detector still to plug in)

`smartarm/perception/`: `PerceptionLocator` renders the overhead RGB-D camera, asks a `Detector` for the object's mask,
back-projects the masked depth to world points and fits the object's shape: a sphere fit for fruit, a minimum-area
rectangle of the top face for blocks, the principal axis plus silhouette width for the banana. It returns the same
`ObjectEstimate` as the ground-truth locator, so `ClassicalSkills(arm, plan_locate=PerceptionLocator(world))` plans
from perception with no other change. Sizes are measured (so S2 sizes work), the object's kind (sphere/box/capsule)
comes from its class, the table height is known.

Detector used now: `SimSegmentationDetector`, perfect masks from MuJoCo's labels, i.e. the best any detector + SAM2 could
do. A colour rule was tried first and dropped (rendered colours are washed out by the lighting). Real detector: OWLv2 or
Grounding DINO + SAM2 behind the same `Detector.detect(frame, names)` interface; the VM this was built in cannot reach
Hugging Face, so that part is untested and runs on the laptop/desktop.

Accuracy vs ground truth (`python -m scripts.perception_eval --layouts 25`):

| Condition | Worst xy error | Box/banana heading p95 |
| --- | --- | --- |
| perfect depth and masks | 1.4 mm | 0.5 deg |
| 2 mm depth noise, masks 2 px too wide | 3.0 mm | 0.9 deg |
| 5 mm depth noise, masks 4 px too wide | 2.5 mm | 1.6 deg |

Target (1.5 cm) met with a wide margin. Bug found on the way: the highest depth point is a noise outlier, so the "top face"
band missed the real top and box headings were off by up to 40 degrees at 2-5 mm noise; the top height is now a percentile.
Picking from perception poses: 65/65 held, 65/65 placed (`grasp_trials.py --place --perception`, seeds 100-111), the same as
ground truth (all picks incl. planner refusals 90.3% vs 91.0%).

Still on ground truth (1.8 replaces them): neighbour positions for the collision check, "is it lifted" after a pick,
the held object, container checks, and the Executive's `inside(...)` state. The overhead camera cannot see an object in
the gripper, so the verification needs the wrist camera.

### Open-vocabulary detector (written Dec 17, not yet run on real weights)

`smartarm/perception/openvocab.py`: `OpenVocabDetector(vocabulary=list(world.object_cfg))`. OWLv2 (`google/owlv2-base-patch16-ensemble`)
proposes boxes for every object name at once ("a photo of a blue block"), boxes bigger than 5% of the image (table, bowl, arm)
or below the score threshold are dropped, each name gets one box and no two names share a box (so the apple cannot be reported
as the orange), then SAM2 (`facebook/sam2.1-hiera-tiny`) turns the chosen boxes into masks. The models sit behind a two-method
`Backend`, so the logic is tested with a deliberately bad fake backend (`tests/test_openvocab.py`); the real `HFBackend` follows
the current Hugging Face docs but has not been run, because the VM it was written in cannot reach Hugging Face.

Run on the laptop (needs `pip install torch transformers`; CPU torch is enough):
`python -m scripts.perception_eval --detector openvocab --layouts 5 --debug-dir output/ov`
It prints the same accuracy table, lists objects not found and objects found more than 15 mm off, and saves an overlay image
per layout (masks and boxes) so a wrong detection is visible at a glance.

## Realistic object visuals (1.7 follow-up)

Why: OWLv2 never boxed the smooth yellow capsule as "a banana" (2 of 10 layouts missed, top proposals were arm parts), and the first
real-detector run also showed the scene was overexposed (green block rendered mint, purple pink). Fixes:

- **Lighting** (`world.py`): headlight and the overhead light toned down; rendered colours now within 0.2 of each object's rgba
  (`test_rendered_colours_stay_close_to_object_colours`).
- **Visual meshes** (`visual:` key per object in `configs/default.yaml`): textured YCB scans for banana, apple and orange. The mesh
  geom has contype 0 and density 0 (it never collides and has no mass); segmentation and depth renders see it. Apple and orange
  keep their sphere as the physics shape (hidden, group 3); a missing asset falls back to the plain colour.
- **Banana physics is a chain of 3 capsules** (`chain:` key, `assets/visuals/banana/chain.json`) following the curve of the real
  scan (ends 13 mm off the middle), radius 9.5 mm (the mesh is 19 mm thick), mass split evenly. Body origin = middle of the curve,
  body x axis = tangent there, so the ground-truth pose, yaw and the grasp point are unchanged in meaning. `size[0]` scales the
  chain and the mesh together, so S2 resizing still works (S2 does not recolour textured objects).
  `scripts/prepare_visual_asset.py banana ... --chain 3` makes the chain from the visible silhouette's centreline.
- Perception: the capsule width/centre use a thin slab around the middle (jaws close there), not the whole silhouette, which a
  bent banana inflates (9 mm error before). Sim-mask perception over 20 layouts: banana xy 1.6 mm mean, size 0.7 mm, yaw p95 3.8 deg;
  fruit size within 3.3 mm (real fruit is not a perfect sphere). Test tolerances for textured objects loosened accordingly.
- The banana footprint (`_extent`) changed, so layouts for the same seed changed: `test_nudge_frees_a_blocked_block` moved from
  seed 105 to seed 129 (green block).
- Results with everything in: perception-planned picks 66/72 = 91.7% (66/67 held, 66/66 placed; banana 12/12); evaluation
  baseline `results/phase1_visuals` S0 37/40 = 92% [80-97%], S1 22/40 = 55%, S2 24/40 = 60%, S6 3/40 = 8%: unchanged within noise
  from `results/phase1_baseline` (S0 95%). Use `phase1_visuals` as the baseline from now on.
- Licence: YCB is CC BY 4.0, attribution in `assets/visuals/SOURCES.md`.

## Open-vocabulary detector v2: relative scores instead of thresholds (1.7)

First real run with realistic visuals (10 layouts, OWLv2 + SAM2 on CPU): banana found 10/10 and fruit fine, but the blue block was
missed in 7 layouts and boxed on the wrong thing in 3 (114-275 mm off). `ov_debug` showed why: for "a photo of a blue block" OWLv2's
best box was the BIN (score 0.05) and the real saturated-blue cube scored under 0.005. Absolute scores are fragile (earlier, in the
overexposed render, the same cube scored 0.53), so no threshold works. New design (`openvocab.py`):

1. OWLv2 objectness picks the top 100 candidate boxes; boxes that are not object-sized (> 2.5% of the image, < 6 px) are dropped and
   duplicates merged (NMS 0.5).
2. For each remaining box, a softmax over all names says how the box splits among them (the box's *relative* preference).
3. Names are assigned to boxes one-to-one by Hungarian assignment on those shares; a name only takes a box if its share is >= 0.3
   (1/6 would mean "no idea"), so junk stays nameless and an absent object stays absent.

`python3 -m scripts.ov_debug --seed 100 --count 10 --only-missing` prints the candidate table (objectness, best names, assignment).
Unit tests use faint logits (-6 own / -9 others), a louder decoy, a table-sized box, duplicates and a missing object; replacing the
shares by absolute logits makes 4 of them fail. Not yet validated on real weights.


## 1.7.1 geometry-first discovery (Dec 17)

New: `smartarm/perception/discovery.py` (`TableDiscovery`, `Candidate`, RANSAC `fit_plane`, `world_points`), `fixtures.py`
(`FixtureRegistry`), sim helpers `SimWorld.render_arm_mask` and `render_without_objects`, `perception_eval --detector geometry`,
`tests/test_discovery.py` (14 tests). Result on 30 layouts: recall 180/180, 0 false positives, also with 2 and 4 mm depth noise
(details in `docs/perception_v2_plan.md`). The name-first `OpenVocabDetector` stays for now (it becomes the namer's backend in 1.7.4);
its relative-assignment rewrite was not validated on real weights before the plan changed.

## 1.7.3 generic grasps (Dec 17)

`GenericLocator` / `estimate_from_candidate` in `smartarm/perception/locator.py`, `kind="generic"` in `ClassicalSkills._candidate_directions`,
`FailureCode.TOO_WIDE`, `grasp_trials.py --locator {truth,kind,generic}` and `--depth-noise-mm`. Held 194/196 vs 195/196 from ground truth
(`results/phase1_generic36.json`). Details in `docs/perception_v2_plan.md`.

## 1.7.2 SAM2 refinement (Dec 17)

`SamRefiner` (`perception/refine.py`), `TableDiscovery(refiner=)`, `SimPromptSegmenter`, `HFBackend.segment_points`, `perception_eval --refine {none,oracle,sam}`,
`tests/test_refine.py`. Verified with the stand-in backend only; real SAM2 run pending on the laptop (see `docs/perception_v2_plan.md`).

## 1.7.4 naming (Dec 17)

`perception/naming.py` (`CandidateNamer`, `LabelSet`, `ColourBackend`, `tidy_goal`), `GenericLocator.locate_all()`, `HFBackend.score_crops`, `naming:` in the
config, `perception_eval --detector names --namer {owl,colour}`, `tests/test_naming.py`. Real OWLv2 run pending on the laptop (see `docs/perception_v2_plan.md`).

## 1.7.5 notes
- Lift verification by re-scan from the home pose: 0 false accepts, 1 false reject in 67 grasps; place 65/65 after carrying via home.
- Retry changes the jaw direction (skips tried azimuths); it does not re-send identical args.
- Touching blocks are pushed across the pair, tilted 20 deg, not along the line (no paddle room there). 20/26 separated in sim; remaining failures are wall/reach geometry.
- Refiner needs the `min_cover` rule: IoU alone accepted half a pair.
- Self-labels accumulate in `output/self_labels` for later detector fine-tuning.
- Real SAM2: its best mask for one point is the whole touching pair; the single block is an alternative (multimask index 1). Probes use the part-sized alternative. Real run: flagged 10/10, separated 7/10, both picked 7/10.

## Novel-object suite notes
- 11 novel objects (tiers B-E) from primitives; cloth is a rigid plate, not simulated cloth. The free spawn area holds only ~4 objects of this size, so a layout is 1 seen + 2 novel + 1 cloth/distractor.
- Dev baseline (seeds 200-229): discovery 120/120; table clear 14/30 with primitives, 8/30 with the YCB meshes and real-sized objects (card 0/9, can placed outside, snack box slips). Evaluation seeds 1000+ stay untouched.

## 1.8 (done for the hero task; real models 12/12 on seeds 400-411)
`python scripts/run_tidy.py --perception --episodes 12 --first-seed 400` runs the hero task with no ground truth in pick/place/state (oracle namer).
Real models on the laptop: `python3 -m scripts.run_tidy --perception --namer owl --refine sam --episodes 12 --first-seed 400`.
Known gaps: nudge uses ground truth; an object that rolls off the table after placement can be missed (2 of ~36 episodes).

## 1.9 Demo recorder (done; first dataset recorded)
`smartarm/recorder.py` (`DemoRecorder`, `load_episode`), `scripts/record_demos.py`, `tests/test_recorder.py`. Writes a LeRobot v2.1-layout dataset:
`meta/{info.json,episodes.jsonl,tasks.jsonl}`, `data/chunk-000/episode_NNNNNN.parquet` (observation.state = 6 joint positions, action = the 6 position
targets in force, timestamp, frame_index, episode_index, index, task_index) and `videos/chunk-000/observation.images.<cam>/episode_NNNNNN.mp4` (h264).
Sampling is every 1/fps of simulated time (default 10 fps) by replacing the arm's `wait` while an episode is open. Skill segments (skill, args, first/last frame,
success, failure code) go into `episodes.jsonl` for per-skill cutting in Phase 3. Failed episodes are dropped unless `--keep-failures`; seeds 2000+ so no overlap with dev/tuning/eval.
Software rendering costs about 0.1 s per frame per camera, so a full tidy episode (about 60-100 sim-s) takes minutes: `pip install -e .[record]` then
`python -m scripts.record_demos --out datasets/hero_gt --episodes 3`. Not yet checked: loading the result with the `lerobot` package itself.

First dataset (laptop, seeds 2000-2002, 573 s): 3/3 episodes saved, 897/876/901 frames (about 90 s each at 10 fps, 2674 frames total), 12 skill segments each (6 pick + 6 place, all successful), 4.8 MB with overhead and wrist video. Read back with `load_episode`; not yet loaded with the `lerobot` package itself.

## F1.1 / F1.2 (devlog clip, README)
`python3 -m scripts.make_clip --seed 2000` renders one tidy episode: third-person view, overhead and wrist cameras, caption with the running skill and a tidy counter. Writes `output/clips/heed_hero.mp4` (devlog clip, 3x real time) and `docs/media/heed_hero.gif` (README, about 6x). Weekly: re-run with a new seed after each milestone and post the mp4.

## 1.7.7 Personal-item safety (built; real-model numbers pending)
Five textured personal items, a lower bar for leaving them alone, unknown goes to ask (not the bin). See the progress log in docs/phase1_close_and_2_2_plan.md.
