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
