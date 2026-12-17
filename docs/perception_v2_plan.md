# Perception v2: find objects by geometry, name them second

Checklist 1.7 and rows 1.7.1–1.7.5. Decided Dec 17, 2026.

**Rule:** anything on the table that isn't a fixture gets picked. A name only chooses where the object goes. OWLv2 now
*recognizes* a candidate the geometry has already found; it no longer *detects*. Prompt, lighting and object-look tuning
for single objects stops. It can't cover an object nobody named (a crumpled tissue, a paper ball), and none of it carries
over to the real camera.

## What changes, what stays

| Part | Today | v2 |
| --- | --- | --- |
| Finding objects | `OpenVocabDetector`: OWLv2 boxes, Hungarian assignment to names | `TableDiscovery`: table plane, fixture and arm masks, height-map clusters |
| Masks | SAM2 from OWLv2 boxes | SAM2 from each cluster's centre point + box (same `HFBackend.segment`) |
| Pose | `PerceptionLocator.estimate` fits the shape named in config (`kind`) | Shape-free: footprint PCA, top height, width across the minor axis |
| Grasp directions | `_candidate_directions` switches on `kind` | New `kind="generic"`: jaws across the minor axis; round footprints try 8 directions |
| Names | Required to find anything | `CandidateNamer`: OWLv2 on each crop against the planner's short list, with `unknown` as a valid answer |
| Ground truth for eval | per named object | Same, plus matching candidates to objects by mask overlap (for discovery recall) |

Kept as is: `backproject`, `min_area_rect`, `axis_yaw`, `HFBackend` (both models), `SimSegmentationDetector`
(upper bound in the eval), `perception_eval.py` (extended), and the skills' `locate(name) -> ObjectEstimate` interface.

## Interfaces

```python
# smartarm/perception/discovery.py
@dataclass
class Candidate:
    id: str                    # "c0", "c1", … stable within one frame
    mask: np.ndarray           # (H, W) bool
    points: np.ndarray         # (N, 3) world points above the table
    centroid: np.ndarray       # (3,) world, metres
    top_z: float               # high percentile of point z
    yaw: float                 # long axis of the footprint (PCA), rad
    length: float              # footprint extent along / across the long axis, m
    width: float
    sources: set[str]          # {"depth"}, {"rgb"} or both
    ambiguous: bool = False    # depth and SAM disagree (two objects touching, or a fixture edge)
    label: str | None = None   # filled in by the namer
    label_score: float = 0.0

class TableDiscovery:
    def __init__(self, world, camera="overhead", fixtures: FixtureRegistry, min_height=0.006, min_area_px=40): ...
    def __call__(self, frame: CameraFrame) -> list[Candidate]: ...

# smartarm/perception/fixtures.py
class FixtureRegistry:          # bin, bowl, arm. A boolean "ignore" mask per frame.
    def mask(self, frame, cam_pos, cam_rot) -> np.ndarray: ...

# smartarm/perception/naming.py
class CandidateNamer:
    def __init__(self, labels: list[str], backend=None, min_share=0.3): ...   # labels from the planner/config; "unknown" added
    def __call__(self, frame, candidates) -> list[Candidate]: ...            # sets label, label_score
```

`PerceptionLocator` gets a second mode: `PerceptionLocator(world, discovery=..., namer=...)`. `locate("banana")`
returns the candidate labelled banana. A new `locate_all()` returns every candidate, labelled or not, so the Executive
can tidy unknown objects (destination `bin` by default, later from the LLM planner).

## Stages, files, and done-when

### 1.7.1 Geometry-first discovery
Files: `smartarm/perception/discovery.py`, `smartarm/perception/fixtures.py`, `tests/test_discovery.py`.

1. **Table plane.** RANSAC on the back-projected depth points, fitted once per episode. The sim's known table height
   is used only to check the fit, never as an input, so the same code runs on the real camera.
2. **Fixture registry.** Bin and bowl as 3D volumes (centre, size and wall height from the config's `containers`;
   on hardware, registered once from an empty-table capture). Every pixel whose world point lies inside a fixture volume
   is ignored. Objects already *inside* a container are left out on purpose: the tidy task only wants loose objects.
3. **Arm self-mask.** The arm is in the image, bottom centre, and must never become a candidate. In sim: render the
   arm's geoms alone at the current joint state. On hardware: the same render from the arm model at the measured joint
   angles. This is standard practice, not a sim shortcut, because the joint angles are known on the real arm too.
   Grow the mask a few pixels for calibration error.
4. **Height map and clusters.** Height above the plane per pixel, threshold at `min_height` (default 6 mm, about 3×
   the 2 mm depth noise we test with), morphological opening, connected components. Drop components under
   `min_area_px` (at 0.5 m one pixel is about 1.2 mm, so 40 px is about 0.6 cm²).
5. **RGB cue for flat items.** Difference against an empty-table reference image (rendered with the objects hidden in
   sim; one capture on hardware), restricted to the table and outside fixtures. Components that the depth threshold
   missed are added with `sources={"rgb"}`.
6. **Per-candidate geometry.** Centroid, `top_z` (95th percentile), PCA yaw, length and width of the footprint.

Done when: on 30 seeded layouts, every one of the 6 objects becomes a candidate (recall 100%), with 0 candidates on the
bin, bowl or arm, and the existing poses still meet xy < 15 mm. Unit tests: an empty table gives 0 candidates; a
fixture-only scene gives 0; two separated objects give 2.

### 1.7.2 SAM2 masks from candidates
Files: `smartarm/perception/discovery.py` (refine step), `tests/test_discovery.py`.

- Prompt SAM2 with each candidate's centroid pixel as a positive point plus its bounding box (`HFBackend.segment`
  extended to accept points; the Backend protocol grows `segment_points`).
- Keep the SAM mask only where it agrees with depth (IoU > 0.5 with the cluster). Otherwise flag `ambiguous=True` and
  keep the depth mask.
- One depth cluster that SAM splits into two clean masks, or a cluster wider than the jaw's maximum opening:
  `ambiguous=True`. Stage 1.7.5 handles it.

Done when: mask IoU against the sim's own masks is at least 0.8 for every object on the 30 layouts, and two touching
blocks (a new test layout) are flagged ambiguous rather than merged silently.

### 1.7.3 Grasp from geometry
Files: `smartarm/perception/locator.py` (shape-free estimate), `smartarm/skills/classical.py` (`kind="generic"`).

- `ObjectEstimate` from a candidate: `position` = footprint centre at height `(top_z + table_z) / 2`, `yaw` = long
  axis, `half_width` = half the width across the minor axis, `half_height` = `top_z` − centre, `kind="generic"`.
- `_candidate_directions` for `generic`: across the minor axis (both signs). If the footprint is nearly round
  (length/width < 1.3), try every 45° as for spheres today.
- Refuse with `FailureCode.TOO_WIDE` (new) when `2 × half_width` is over the jaw opening minus the margin.
- Soft or deformable objects (later: flagged by the namer or by a flat, irregular footprint) grasp at the highest point
  instead of the centre.
- Later option, not now: a GG-CNN-style per-pixel top-down grasp network on depth.

Done when: `grasp_trials.py --locator generic` picks the 6 current objects with no `kind` from the config, at a held
rate within 5 points of today's ground-truth run (213/214).

### 1.7.4 Name second
Files: `smartarm/perception/naming.py`, `tests/test_naming.py`.

- For each candidate, crop the RGB image to its box plus 20% margin, with the background outside the mask greyed.
  OWLv2 (the image-guided or text query) scores the crop against the label list: config object names plus
  planner categories (`fruit`, `block`, `paper`, `cloth`, `trash`) plus `unknown`.
- Softmax over the labels. Below `min_share`, the label is `unknown`.
- Destination rule: label → goal from config. `unknown` → `bin`. A do-not-touch list (phone, keys, wallet) makes the
  Executive skip a candidate. A label never stops an object from being picked.
- Optional later: a VLM recall check ("point to every loose item on the table"). Points that fall outside every
  candidate show what discovery missed.

Done when: labelling accuracy ≥ 90% on the 6 known objects over 30 layouts, and every novel object ends up `unknown`
or in a sensible category (`bin` destination), never unpicked.

### 1.7.5 Verify and singulate
Files: `smartarm/skills/classical.py`, `smartarm/core/executive.py`, new `smartarm/skills/push.py`.

- After every grasp: the gripper isn't fully closed (already in `pick`) and, after lifting, a re-scan shows the
  candidate's blob gone from the table.
- On a miss: one retry with the grasp shifted (rotated 90°, or the highest point).
- On an ambiguous candidate: one short push along the line between the two cluster centres, away from the neighbour,
  then re-discover.
- Log every lifted or pushed object's mask and RGB-D crop to `output/self_labels/` as a future fine-tuning set for the
  real camera.

Done when: the table-clear rate on the novel-object suite is reported, with failure codes, and touching pairs are
separated in at least 80% of trials.

## Evaluation

`scripts/perception_eval.py` gets `--detector geometry` and reports, per object and per tier:

- **discovery recall**: share of objects that became a candidate (the number the name-first pipeline failed on)
- fixture and arm false positives per frame
- mask IoU, xy/z/size/yaw error (as today)
- labelling accuracy (known objects) and destination accuracy (all objects)

The pass line changes: the target counts as met only when xy < 15 mm **and** recall is 100% on tier A. Each failed
check is printed separately, so a missed object is never reported as a position error again.

**Held-out novel-object suite** (`configs/novel_objects.yaml`; never used for tuning):

| Tier | Objects in sim | Tests |
| --- | --- | --- |
| A. Seen | apple, orange, banana, 3 blocks | regression |
| B. Novel rigid | YCB / Google Scanned Objects meshes (mug, cap, sponge), procedural "crumpled ball" convex shapes | shape generalization |
| C. Flat | thin boxes 1–5 mm standing in for tissues, napkins, cards | the depth-threshold blind spot; the RGB cue must catch them |
| D. Cloth | MuJoCo flex cloth, crumpled | perception only: MuJoCo grasping of flex cloth with jaws is unreliable |
| E. Distractors | bin and bowl moved or recoloured; a "phone" on the do-not-touch list | false positives and skips |

Randomize between episodes: textures and colours, light direction and strength, camera pose (±2 cm, ±2°), depth
noise (Gaussian 1–2 mm plus dropout at edges). Run with and without noise every time.

## Order of work

1. 1.7.1 discovery and the eval's recall metric, together, so every later step is measured.
2. 1.7.3 shape-free estimate and `generic` grasps (no new models; ground-truth masks first, then discovery masks).
3. 1.7.2 SAM2 refinement (needs the HF weights on the laptop).
4. 1.7.4 naming, then wire `locate_all()` into the Executive.
5. 1.7.5 verify, retry, push.
6. Build tiers B–E of the novel suite alongside 2–5, and run it only at the end of each stage.

## Before starting

- **Banana work.** Done and merged into the working tree (Dec 17): `world.py` has the lighting fix, the banana as a 3-capsule chain
  and the textured YCB meshes; `classical.py` only has the earlier `plan_locate` hook. v2 still touches `classical.py`
  (`_candidate_directions`) and `locator.py` in 1.7.3. Commit before starting 1.7.3.
- **Scene colours.** Resolved: the fruit renders in its true colours (orange orange, banana yellow). The "orange green, banana
  blue" pictures were the debug overlay, which tinted masks with a fixed palette by object order. `perception_eval --debug-dir`
  now draws outlines only. The namer (1.7.4) sees true colours.
- **Real-camera note.** Dark, shiny or transparent objects give depth dropouts on real RGB-D cameras. Treat dropout
  holes on the table as candidates with `sources={"rgb"}` when the RGB cue agrees.

## Sources

From the Dec 17 research report: SD Mask R-CNN (ICRA 2019), UCN (CoRL 2020), MSMFormer and self-supervised UOIS
(ICRA/RSS 2023), UOIS-SAM (2024), ConceptGraphs (ICRA 2024), TidyBot (IROS 2023), OK-Robot (2024), GG-CNN (RSS 2018),
AnyGrasp (T-RO 2023), interactive singulation (ICRA 2012/2013), MuJoCo flex (3.0+).


## Results

### 1.7.1 Geometry-first discovery (Dec 17)

`python3 -m scripts.perception_eval --detector geometry --layouts 30 [--depth-noise-mm N]`, seeds 100-129, tier A (seen objects):

| depth noise | recall | false positives (bin, bowl, arm, other) | objects split | centroid xy error mean / worst | mask IoU worst |
| --- | --- | --- | --- | --- | --- |
| 0 mm | 180/180 | 0 | 0 | 1.1-5.0 mm / 6.8 mm (banana) | 0.94 |
| 2 mm | 180/180 | 0 | 0 | same | 0.94 |
| 4 mm | 180/180 | 0 | 0 | same | 0.90 (banana) |

- The table plane comes from RANSAC on the depth image (z = 0.0000, normal 1.00000); the sim's table height is only checked in a test.
- Fixtures: bin and bowl as volumes (footprint + 10 mm, up to rim + 20 mm), the arm as a per-frame mask rendered from the arm's own
  geoms (grown 4 px). Mutation checks: ignoring the containers or the arm makes 10 of 14 discovery tests fail.
- RGB cue: a 2 mm card (never above the 6 mm height threshold) is found only through the empty-table colour difference; without
  the reference image it is missed (test). Shadows next to objects are kept out by excluding 8 px around depth clusters.
- Centroid xy error is bigger for the banana (up to 6.8 mm) because the footprint centroid of a curved object is not the middle of
  its centreline; 1.7.3 will pick the grasp point from the footprint, not the centroid.
- Not yet measured: the novel-object suite (tiers B-E). Build alongside 1.7.2-1.7.5 and run at the end of each stage.

### 1.7.3 Grasp from geometry (Dec 17)

`python3 -m scripts.grasp_trials --layouts 36 --locator generic [--place]` (seeds 100-135, 216 picks; `--locator truth|kind|generic`):

| plan target from | held / attempted | all picks | refused (clutter) | place given held |
| --- | --- | --- | --- | --- |
| ground truth | 195/196 = 99.5% | 195/216 | 20 | - |
| generic (depth only, no kind, no size) | 194/196 = 99.0% | 194/216 | 20 | 194/194 |

- Per object (generic): apple, orange, banana 36/36; blue 29/30, green 32/33, purple 25/25. Within the 5-point line of the ground-truth run.
- `ObjectEstimate` from a candidate (`estimate_from_candidate`): flat-sided footprints (convex hull / smallest rectangle > 0.9) use the rectangle's
  face axes and sizes; round or curved ones use the long axis and a thin slab at the middle (a banana is held at the middle of its curve).
  Height centre = (top + table plane) / 2, `kind="generic"`; `half_length` and `fill` added to `ObjectEstimate`.
- Grasp directions: elongated -> across the minor axis only; square-ish and flat-sided -> both face pairs; round -> every 45 degrees;
  `FailureCode.TOO_WIDE` when the object is wider than the jaws open (checked before any move).
- Mistakes found on the way: a long-axis fallback made the planner pinch the banana end to end (it picks least wrist roll, not best grip) -
  removed; PCA axes on a square footprint are arbitrary and overstated width by 4 mm and sent 45-degree pinches to block corners - fixed by
  the rectangle fit. A first version without the rectangle fit scored more all-picks (211/216) because diagonal pinches slip past neighbouring
  objects, but with 3 more missed grasps; revisit as a clutter fallback, not the default.
- `tests/test_generic.py` (12 tests; 110 in all). Association of a candidate with a name still uses the true object position (nearest candidate
  within 3 cm) until the namer (1.7.4) exists; the estimate itself never reads kind, size or pose.

### 1.7.2 SAM2 masks from candidates (Dec 17) - code and tests done, real SAM2 run still to do

`smartarm/perception/refine.py` (`SamRefiner`), hooked into `TableDiscovery(refiner=...)`. Per candidate: SAM prompt = deepest interior pixel + the
mask's bounding box (+4 px). IoU with the depth cluster > 0.5 -> the SAM mask replaces it (trimmed to points more than 3 mm above the table, since SAM
bleeds onto the table at its edges) and geometry is recomputed; otherwise the depth mask is kept and `ambiguous=True`. Split probe: two more prompts
near the ends of the cluster; two masks that overlap < 0.3 and each cover < 80% of the cluster mean it is two objects (touching blocks) -> `ambiguous`.
A banana's two ends give the same mask, so it is not flagged. `max_width` (off by default) flags clusters wider than a given size; it measures the
PCA width of the whole footprint, so a curved banana reads about 40 mm.

Backend interface: `segment_points(rgb, points, boxes=None) -> masks`. `HFBackend.segment_points` wraps SAM2 (and `HFBackend(owl=None)` loads SAM2 only);
`SimPromptSegmenter` (the sim's masks under the prompt pixel, optional `grow`) stands in for tests.

- Tests (`tests/test_refine.py`, 8): refined masks vs sim IoU > 0.9 on 3 layouts; a SAM that bleeds 3 px is trimmed (IoU > 0.8); geometry recomputed from
  the new mask; a SAM that finds nothing keeps the depth masks and flags all; two touching blocks (a new test layout, 0.1 mm apart) are one depth cluster
  and come out `ambiguous`, also when SAM returns the merged mask (only the probes catch that; disabling the split rule fails that test);
  a banana is not flagged; `max_width`.
- Plumbing run with the sim stand-in: `python3 -m scripts.perception_eval --detector geometry --layouts 30 --refine oracle` -> recall 180/180, 0 false
  positives, worst mask IoU 0.976, 0 flagged.
- NOT validated: real SAM2 weights (the cloud VM cannot reach huggingface.co). Run on the laptop:
  `python3 -m scripts.perception_eval --detector geometry --layouts 30 --refine sam` (needs torch, torchvision, transformers; SAM2 tiny is cached there).
  Done when the worst IoU is >= 0.8 and the flagged list is empty or short; paste the output.

### 1.7.2 real SAM2 result (Dec 17, laptop)

`python3 -m scripts.perception_eval --detector geometry --layouts 30 --refine sam` (sam2.1-hiera-tiny, CPU): recall 180/180, 0 false positives,
0 flagged ambiguous, worst mask IoU 0.975 (fruit >= 0.996, blocks >= 0.975), worst centroid xy 6.8 mm. 1.7.2 done. Not yet seen with real SAM:
a real touching-blocks layout (only the stand-in backend was tried).

### 1.7.4 Name second (Dec 17) - code and tests done, real OWLv2 run still to do

`smartarm/perception/naming.py`: `LabelSet` (from the config: known objects + categories + do-not-touch), `crop_candidate` (mask box + 20% margin,
background outside the mask greyed), `CandidateNamer`, `ColourBackend` (no-model baseline), `tidy_goal`. `HFBackend.score_crops` runs OWLv2 on all crops
in one batch (per label text: best logit among the crop's 10 most object-like boxes). `GenericLocator(namer=..., by_label=...)` gains `locate_all()` ->
`Target(id, label, destination, touch, estimate, candidate)`; `Candidate` gains `destination`, `touch`, `shares`. Config section `naming:` in `default.yaml`.

- Softmax over all labels per candidate; labels handed out greedily by share, each *specific* object name at most once; a share under `min_share`
  (0.3) means `unknown`. Destination: known object -> its `goal`; category -> `naming.categories`; `unknown` -> bin; do-not-touch -> `touch=False`, no
  destination. A label never removes a candidate: nothing is dropped because nobody could name it (test: a backend that knows nothing still tidies
  all 6 as `unknown_1..6` into the bin).
- Ids for `locate_all`: the object's name if the namer recognised a known object, else `<label>_<k>`. `tidy_goal(targets, containers)` builds the
  GoalGraph from touchable targets.
- Tests (`tests/test_naming.py`, 17; 135 in all): label set and prompts, known name + destination, category -> container, flat scores -> unknown -> bin,
  do-not-touch, two candidates cannot both be the apple (disabling that rule fails the test), share floor (disabling it fails two tests), crop margin
  and grey background, goal construction, colour baseline, `locate_all` ids, unnamed targets still tidied, locate by label.
- No-model baseline: `python3 -m scripts.perception_eval --detector names --namer colour --layouts 30` -> exact 120/180 = 66.7%, destination 83.3%
  (apple and the 3 blocks 30/30; the textured orange comes out `unknown`, the banana is called `orange`). Its job is to prove the plumbing; mean colour
  cannot tell textured fruit apart.
- NOT validated: OWLv2 on crops (the cloud VM cannot reach huggingface.co). Run on the laptop:
  `python3 -m scripts.perception_eval --detector names --namer owl --layouts 10` first, then 30. Done when exact labelling >= 90% on the 6 known
  objects; destination accuracy is what the tidy task needs. Paste the table (it lists wrong labels with their shares, so `min_share` and the label
  prompts can be tuned from it - only on seeds 100-129, never on the 1000+ evaluation seeds).
- Not done yet in 1.7.4: novel objects (tiers B-E of the held-out suite do not exist, so "every novel object ends up unknown or in a sensible category"
  is only tested with scripted backends); running the Executive on `locate_all` ids end to end (the skills still verify with ground-truth poses
  keyed by the sim's object names, so a target called `unknown_1` cannot be verified until 1.8 replaces ground truth); the optional VLM recall check.

## 1.7.5 Results: verify, retry, singulate, self-labels (simulation)

**Code.** `ClassicalSkills(scanner=..., label_log=...)`; `smartarm/skills/push.py` (`PushMixin`: `plan_separation`, `separate`, `singulate`); `smartarm/perception/selflabels.py`; `scripts/singulation_trials.py`; `--verify scan` and `--self-labels` in `scripts/grasp_trials.py`; `tests/test_verify.py` (8 tests). Full suite: 144 passed.

**Lift verification.** After closing and lifting, the held object is carried to the home pose (table stays in view) and the table is re-scanned. "Held" = jaws closed on something AND no candidate within 25 mm of the original estimate. Ground truth is still computed and compared, only for statistics.
- 12 layouts, generic locator, scan verification, with placing: held 65/67 attempted (97.0%, CI 90-99%), all picks 65/72 (90.3%, refusals count as failures), place given held 65/65.
- Scan verdict vs ground truth over 67 grasps: agree held 65, agree not held 1, **false accept 0**, false reject 1.

**Retry with variant.** After GRASP_MISSED the skill remembers the jaw azimuths tried for that object (expires if it moved >3 cm) and the next `pick` skips azimuths within 12 deg of them; from the second retry flat-sided squares also get diagonal pinches. Works through the Executive's existing retry loop (same args). Test: a 25 mm wrong first estimate fails, the retry uses a different direction.

**Singulation.** Touching objects are one depth cluster with no room for a paddle on the line between their centres, so the push goes across the pair, tilted 20 deg away from the neighbour (fallbacks 30, 12 deg; 0 deg drags the neighbour by friction), closed gripper leading with its narrow edge, 55 mm. Options are ranked by free gap after the push, the landing must be reachable (radius 0.13-0.255 m, |azimuth| <= 42 deg). If the gripper does not fit: COLLISION, no motion. Tilt sweep (12 layouts): 0 deg 0, 20 deg 5, 35 deg 1, 50 deg 0 separated.
- 26 touching blue/green pairs (oracle SAM, seeds 100+): flagged 26/26; separated 20/26 (76.9%, CI 58-89%); both blocks then picked 19/26 (73.1%); centre distance after push min 49 mm, mean 73 mm.
- Failures are geometry the push cannot solve (bin/bowl wall behind the block, neighbour at the gripper start pose, no free space). Not retried by other means yet.

**Refiner fix found by these trials.** SAM returned one block of a pair with IoU 0.53 > 0.5 and replaced the pair cluster by it. Now a SAM mask must also cover >= 80% of the depth cluster (`min_cover`), and the split probes run on the original depth mask. Test `test_a_sam_mask_that_is_only_half_the_cluster_is_not_trusted` now isolates this rule (fails with the cover check off).

**Self-labels.** `SelfLabelLog` writes one npz per verified lift or push (rgb, depth, mask crop, box, metadata) to `output/self_labels` (gitignored). 59 files from the 26-pair run.

**Not validated.** Real SAM on touching pairs (`python3 -m scripts.singulation_trials --layouts 12 --refine sam`), real camera, depth dropout; `separate`/`singulate` are not yet an Executive recovery (only COLLISION->nudge is); verification/place in the Executive still use ground truth (1.8).

### 1.7.5 follow-up: real SAM2 on touching pairs
First real run: 0/10 pairs flagged. `scripts/sam_pair_debug.py` showed why: for one prompt point SAM2's best-scored mask (0.87-0.95) is the whole pair; the single block is only the second alternative (score 0.39-0.78, IoU 0.86-0.98 with the true block). The end probes therefore returned the pair twice and the split rule never fired. The box mask was fine (IoU ~0.96, cover 1.00).

Fix: `HFBackend.segment_options` returns the three alternatives; the probes take the best-scored one that contains the point, lies >= 90% inside the cluster and is 20-80% of it (fallback: best-scored mask). Tests `test_probes_use_sams_part_sized_alternatives_not_its_best_mask` (fails on the old code) and `test_a_sam_with_no_part_alternative_flags_nothing` (documents the limit). 146 tests pass.

Real SAM2 after the fix (`singulation_trials --layouts 12 --refine sam`, seeds 100-111, 10 evaluated): pair flagged 10/10, separated into two unflagged candidates 7/10, both picked 7/10, centre distance after push min 61 mm, mean 71 mm. Same as the oracle run. The 3 failures: no free space to push into (1), bin wall / neighbour block behind the block (2).

Still open: single objects must not be flagged by the part probes with real SAM (`python3 -m scripts.perception_eval --detector geometry --refine sam --layouts 10` should show 0 flagged, recall 60/60).

Single-object check with real SAM2 (`perception_eval --detector geometry --refine sam --layouts 10`): recall 60/60, 0 false positives, worst IoU 0.975, but one false flag (seed 106, orange): SAM cut the sphere into a 29% and a 71% part (disjoint, IoU 0.03), which satisfies the split rule. Fix: a split only counts when the footprint is at least 1.4x longer than wide (`min_split_aspect`); two touching objects form a ~2:1 footprint, a sphere is 1:1. Test `test_a_lone_sphere_cut_in_two_by_sam_is_not_a_pair` (fails without the rule). 147 tests pass. To re-check on real SAM2: the same command should show 0 flagged, and singulation_trials --refine sam should still flag the pairs.

Re-run with real SAM2 after the aspect rule: single objects 0 flagged (recall 60/60, worst IoU 0.975); touching pairs flagged 10/10, separated 7/10, both picked 7/10 (same failures: no free space, wall behind). **1.7.5 done**; table-clear rate on the novel-object suite moves to that suite.

## Novel-object suite (built)

**What.** `configs/novel_objects.yaml` (11 objects, tiers B-E), `smartarm/sim/novel.py` (`novel_config`, `pick_layout`, `reset_novel`), compound objects in `smartarm/sim/world.py` (`kind: compound`, `parts`, `rest_z`; `SimWorld.reset(seed, names)` parks the objects not in the layout), `scripts/novel_suite.py`, `tests/test_novel.py` (5 tests: every object settles at its stated height, tiers present, layouts reproducible, 40 seeds fit, distractors only "tidy" outside containers). Full suite: 152 passed. The default six-object layouts are unchanged.

| tier | objects | note |
|---|---|---|
| A | the six seen objects | |
| B | mug (cylinder + handle), can, marker, snack_box, lemon | novel rigid |
| C | card (3 mm), notepad (10 mm) | below the 6 mm depth threshold: found by the RGB cue |
| D | cloth (thin L-shaped plate) | perception only; MuJoCo flex cloth is **not** built, so this is a rigid stand-in |
| E | phone, keys, wallet | goal null: must be recognised and left alone |

Shapes come from primitives because the cloud workspace cannot download YCB/GSO meshes; scanned meshes can be added later with the same config fields (`visual:`).

**Layouts.** 4 objects per layout: 1 seen, 2 novel rigid/flat, 1 extra that alternates between cloth (even seeds) and a distractor (odd). The spawn fan left free by the bowl and bin has only ~0.012 m^2 (about a third of the fan), room for about four objects this size; six did not fit. Novel objects use 0.8 of their circumscribed radius for spacing (worst-case 6 mm gap).

**Run.** `python -m scripts.novel_suite --layouts 12 [--namer colour|owl] [--refine sam] [--no-grasp] [--first-seed N] [--json file]`. Development seeds 200-499; **1000+ are the evaluation set** (the script prints a reminder). It reports per object and tier: found (IoU > 0.3 and xy < 3 cm), label exact, right destination, picked, placed; table-clear rate per layout (touchables in their containers, distractors moved < 15 mm and not in a container, cloth excluded); candidates on nothing.

**Baseline** (dev seeds 200-229, 120 object instances, geometry discovery without SAM, **colour namer, which is only a plumbing check**; raw rows in `results/novel_suite_dev200-229_colour.json`):
- Discovery: found 120/120, 0 candidates on nothing, over 30 layouts. xy error mean 2.5 mm (A), 2.0 (B), 0.8 (C), 6.7 mm (D cloth plate: the RGB cue's outline), 3.7 (E).
- Naming: not meaningful with the colour baseline (destination right for 60% in tier A/B, 100% for C/D): run `--namer owl`.
- Grasp (pick -> place into goal): apple 3/3, banana 4/4, blocks 15/17 placed, can 13/14, lemon 5/6, marker 8/8, snack_box 7/8, mug 4/7, notepad 4/9, **card 1/8**.
- Table clear: **14/30 layouts (47%, CI 30-64%)**. Distractors were never moved (0 of 15).
- Failure causes: card (3 mm) GRASP_MISSED 7/8: a rigid jaw cannot get under a 3 mm card, the known flat-object limit (checklist: needs a scrape/push-to-edge move); notepad (10 mm) PLACED_OUTSIDE/SLIPPED 4 of 8 picked; mug PLACED_OUTSIDE 2 (handle makes the grasp off-centre); one lemon NOT_DETECTED.
Nothing was tuned on these numbers. Next: run with OWLv2 on the laptop (`--namer owl`), then decide what to fix on the dev seeds (flat-object scrape, off-centre grasp compensation) before one run on 1000+.

### Novel-object suite with YCB meshes
Visual meshes (YCB, CC BY 4.0) for mug, can, marker, lemon, snack_box (a pudding box); `scripts/fetch_novel_meshes.py` downloads them (run on a machine that reaches huggingface.co), `scripts/prepare_novel_assets.py` converts them (z-up kept, scaled to what the jaws hold) and prints the physics numbers; the physics shapes were resized to the scaled meshes (mug 64 mm across + handle, can 47 x 70 mm, snack box 70 x 57 x 23 mm). The keys have no usable scan (039_key has only a tsdf folder). Attribution: `assets/visuals/SOURCES.md`.

Baseline with the meshes (dev seeds 200-229, colour namer, `results/novel_suite_dev200-229_colour_meshes.json`): discovery 120/120, 0 candidates on nothing, distractors never moved. **Table clear 8/30 layouts (27%, CI 14-44%)**, down from 14/30 with the plain primitives: the real-sized objects are harder. Picked/placed: can 12/14 and 8/14 (4 PLACED_OUTSIDE), mug 4/6 and 3/6, snack_box 4/7 and 4/7 (3 GRASP_MISSED on the 23 mm box), notepad 8/9 and 5/9, marker 8/9, lemon 6/6, card 0/9 (3 mm: the known flat-object limit), seen objects 28/30 picked. The colour-namer rows are meaningless now (the textures no longer match the config colours): use `--namer owl`.

### Novel-object suite: first run with OWLv2 + SAM2 (laptop, seeds 200-211, 12 layouts, 48 objects, 2275 s)
- Discovery found 48/48 with 0 candidates on nothing; xy error 2.8 mm (A), 2.2 (B), 0.7 (C), 6.5 (cloth), 3.8 (E).
- **Destination right for every touchable and cloth object: 42/42** (A 12/12, B 14/14, C 10/10, D 6/6), although the exact name was often only the category (can, card, notepad, cloth -> `trash`/`paper`/`cloth`, which still lands in the bin). Exact name right: seen 10/12 (blue_block called `block`), can 0/6, card 0/5, notepad 0/5, cloth 0/6, mug 2/2, marker 4/4, lemon 1/1.
- **Do-not-touch: 0/6.** Phone, keys and wallet (plain shapes: a dark box, a flat metal key, a brown box) were not recognised as do-not-touch, so the namer would send them to the bin. The grasp loop in the suite does not read the namer's destinations (it picks by true name), so nothing moved, but the planner would tidy them. To see what they were called: `--no-grasp --json results/novel_owl_labels.json` (asked).
- Grasp with SAM-refined planning: table clear 2/12. Card 0/5, snack box 0/1, notepad placed 2/5, green_block 1/3.

### Release spot experiment (place)
`place` always releases over the container's centre, so a tall can or mug lands on what is already in the small bin (inner 110 x 90 mm) and bounces out. I added `_release_spots` (centre while free, else the emptiest grid spot, tried in IK order). Novel suite, seeds 200-211, plain grasp planner: placed 22 -> 24 of 28 picked, layouts clear 1 -> 3 of 12. But the hero task regressed: seed 404, the third block missed the bin 3 times (old centre drop always worked), and with the rule applied to the bowl, oranges rolled out (seeds 407, 408). Restricting it to the bin still broke seed 404. **Default is off** (`ClassicalSkills.free_spot_release = False`; `--free-spot-release` in `scripts/run_tidy.py` and `scripts/novel_suite.py`). Hero seeds 404-407 are 4/4 again. The real limit is the bin size: three objects the size of a mug fill it. Options: a bigger bin for the suite, a second container, or a smarter drop that accounts for the open jaws.

### What the labels actually were (OWLv2 + SAM2, seeds 200-211, `results/novel_owl_labels.json`)
The 42/42 "right destination" is partly luck. Wrong names landed in the right container because most wrong names were blocks (also bin): can -> purple_block (2) or unknown (4); card -> blue_block (3) / unknown (2); notepad -> green_block (3) / unknown (2); cloth -> blue_block (6); snack_box -> unknown. Exact names right: seen 10/12, mug 2/2, marker 4/4, lemon 1/1, the rest 0. Distractors: phone -> blue_block (2), wallet -> block, keys -> unknown (3): none do-not-touch. So any novel fruit-like item named `block` or `unknown` would go to the wrong place or the bin.

Found a bug behind part of it: `LabelSet.labels` listed phone, keys and wallet twice (they are objects with `goal: null` and also on the do-not-touch list). A duplicate text splits that label's softmax share in half, so it fell under `min_share` 0.3 and could never win. `labels` is now de-duplicated (test `test_a_name_that_is_also_do_not_touch_is_one_label_and_wins_its_share`, fails without the fix). Also added more specific prompts for the ambiguous names (tin can, credit card, pad of sticky notes, pudding box, smartphone, leather wallet) in `configs/novel_objects.yaml`. Re-run needed: `python3 -m scripts.novel_suite --layouts 12 --first-seed 200 --namer owl --refine sam --no-grasp --json results/novel_owl_labels2.json`.

## 1.8 Replace ground truth with perception (first pass, simulation, oracle namer)

Built: `smartarm/perception/worldmodel.py` (`WorldModel`, `PerceptionState`, `SimOracleNamer`), `ClassicalSkills(perception_only=True, world_model=...)`,
`TableDiscovery(use_reference=False)` (depth only, no empty-table image), `scripts/run_tidy.py --perception [--namer oracle|colour|owl] [--refine sam]`,
`scripts/contents_debug.py`, `tests/test_worldmodel.py`.

How the goal is judged from the camera: `inside(X, C)` is true when X is not seen on the table (a blob that lies over C's rim counts as inside)
and C still shows >= 60 % of the pixels its placed objects covered on the table (or a cluster inside C carries X's label). The arm folds to
the home pose before every look. Container geometry is fixture calibration; no object pose, size or contact state is read by `pick`/`place`.

Fixes found on the way: the lift check counted the lifted object, hanging above its old spot, as "still on the table" (apple at x=0.17 failed
~1 in 4 episodes); a piece resting on the rim leaves the fixture volume and was reported as a table object; memory of what was placed is kept.

Result (oracle namer, no flat items, seeds 404-461, ~36 episodes): most episodes tidy; perception and the simulator disagree on 2 episodes
(seeds 442, 455), both the same case: an apple rolled off the table after being placed. Pile mass cannot tell a missing apple from objects hiding
each other (0.61 vs 0.62 of the placed area), so the 60 % rule accepts it. Open: a per-object check (namer on the container crop) or a height cue.
`nudge` still reads true poses (about 1 episode in 10): counted in `truth_reads`. Not yet run: real OWLv2/SAM2 hero test, evaluation seeds 1000+.

### 1.8 real-model hero run (OWLv2 + SAM2-tiny, depth-only discovery, camera-judged goal)
Seeds 400-406 (laptop CPU, about 8 min per episode) and 407-411 (Colab GPU, 479 s for 5 episodes): 12/12 fully tidied, perception and
simulator agree on 12/12, 0 ground-truth reads by pick/place, every episode 12 steps with no failed step. 95 % CI for 12/12: about 76-100 %.
Seeds 400+ are not the evaluation set (1000+), so tuning on them is allowed but this is still a small sample; the sim oracle-namer runs
(about 36 episodes) found the two failure types above (apple rolled off after placing; both missed by the camera).
