# Picking from containers and from dense piles (rows 2.10, 2.11, 5.9)

Decided Dec 19, 2026, from the research report on container and dense-pile picking. Goal: S6 ("resume from a partly
tidied table") goes from 0% to a real number, and HEED can pick one item out of a bowl of many similar items.

**What the research says, in one line:** this is mostly a software and strategy problem. In a 25 cm deep bin,
Corner-Grasp went from 45.7% to 86.3% grasp success with wall-aware execution (turn the grasp so the jaws close along
the wall, or push the object off the wall first). AnyGrasp cleared bins at 93.3% with grasps no more than 25° from
vertical, which is what a 5-DoF arm can do. Cheap finger changes (narrower, longer, a thin "fingernail" tip) multiply
the gain on the real arm, but don't replace it.

## What the code does today (checked Dec 19)

- **Collisions:** `_pads_hit` already counts container walls as obstacles (only the table, the floor and the container
  floors are ignored). So the planner sees the walls, but has no move that avoids them: every jaw direction it tries
  hits a wall or a neighbour, and it gives up with `COLLISION`. That matches S6 in `docs/phase1_results.md`: 76
  COLLISION and 13 GRASP_MISSED failures with ground truth.
- **Grasp height:** `_floor_under` already raises the grasp to the container floor.
- **Only the pads are checked**, at the grasp pose and while closing, not the whole finger volume along the descent and
  lift.
- **Camera:** `FixtureRegistry` masks out the container volumes on purpose ("the tidy task only wants loose objects"),
  so discovery never sees objects inside. `WorldModel._contents` does look inside containers, but only to confirm a
  placement. Camera-only S6 failures include `NOT_DETECTED`.

## Stage 0 · Diagnose S6 before changing anything (half a day)

`scripts/s6_diagnose.py` on the 20 S6 seeds (6000–6019), ground truth:
- For each object that must come out of a container: which container, its position class (centre / against one wall /
  in a corner / touching another object, by distance to the wall and to neighbours), and its height above the floor.
- For each jaw direction the planner tried: why it was rejected (unreachable, too tilted, which body the pads hit:
  wall, rim or neighbour).
- Output: one table per container. This tells us how much each later stage can win, and becomes the before-numbers.

## Stage 1 · Container-aware grasping (row 2.10) — software, sim now

1. **Container model.** `smartarm/perception/containers.py`: each container's rim, wall height and floor in its own
   frame. In sim from the config and the body pose; from the camera by fitting the rim (circle for the bowl, rectangle
   for the bin) on the height map, so the same code runs on the real arm. Collision primitives for the walls.
2. **Finger-volume sweep.** Check the whole finger geometry (not just the pads) at hover, along the descent, while
   closing and along the lift, against walls, rim and neighbours. Same scratch-copy method as `_pads_hit`, sampled
   every 5 mm.
3. **Wall-aware jaw direction.** For an object within finger-thickness plus 5 mm of a wall, try first the direction
   that closes *parallel* to that wall, so no finger has to go between the object and the wall. In a corner, try both
   wall directions. Then the usual candidates.
4. **Grasp depth from the object and the floor.** Grasp height = a fraction of the object's height above the container
   floor, never below the jaw clearance; descend until the fingertips are at that height, instead of a fixed 7 cm hover
   and drop.
5. **Radial approach tilt.** The SO-101 can tilt its approach only in the vertical plane through the base. Allow up to
   20° of tilt in that plane when it moves the fingers away from the wall nearest the arm or farthest from it.
6. **Bowl orientation.** Turn the tilted bowl so its low side lies on the arm's radial line (config change). Objects
   collect on the low side, and the radial tilt then matches the slope.

**Tests:** wall-adjacent block in the bin closes parallel to the wall; corner object tries both walls; finger sweep
rejects a descent that clips the rim; grasp height follows the floor of the tilted bowl.

## Stage 2 · Drag to centre (row 2.10) — software, sim now, re-check on the real arm

- New skill `drag(object, toward)` in `smartarm/skills/placing.py` style: closed jaws lowered beside the object on the
  wall side, a 2–3 cm pull toward the container centre, lift, re-look.
- The Executive uses it as a recovery: when a pick from a container fails with `COLLISION` and the object is near a
  wall or in a corner, drag, then retry the pick (`recoveries` map, like the existing nudge).
- Corner-Grasp used this rule for 15.9% of its actions, so expect it often, not as an edge case.
- Friction decides how far an object slides: sim results here are indicative only.

## Stage 3 · Seeing inside containers (row 2.10) — software, sim now

1. **Contents as candidates.** Discovery gets a mode that keeps container contents: inside a container's rim, cluster
   the height map relative to the container *floor* (not the table plane) and return those clusters as candidates with
   `inside=<container>`. The tidy task still ignores them unless the goal says they are in the wrong place (S6).
2. **Unknown, not free.** Pixels with no depth inside the rim are marked unknown and count as obstacles in the finger
   sweep.
3. **Second look with the wrist camera.** Before picking from a container: one scripted pose above the rim, looking in
   at about 45°, rendered and fused into the height map. In sim, add synthetic depth holes along walls and rims so the
   second look is actually needed.
4. **Naming inside containers.** Same SigLIP crop namer; crops are taken from the overhead image, background greyed.

**Done when (row 2.10, stages 0–3):** S6 reported again with ground truth and camera only on seeds 6000–6019, plus a
per-position table (centre / wall / corner / touching) for each container; at least half of the objects that must come
out of a container come out (ground truth); no container ever pulled off the table.

## Stage 4 · One item from a dense pile (row 2.11) — software, sim now

**Scene.** A new sim layout: the bowl filled with 12–20 "cherries" (spheres, radius 11 ± 1 mm, light, a red texture),
plus a goal like `inside(cherry_*, bin)` for one, three or all of them.

1. **Instance seeds from geometry, not SAM's grid.** On the height map inside the container: local maxima spaced at
   least one radius apart, then a sphere fit with a radius prior; reject seeds with a poor fit. Grid-prompted SAM is
   known to over-segment clutter and miss small objects.
2. **SAM2 as the refiner.** Each seed is a point prompt; keep masks whose area fits one item. A mask the size of two
   items is re-prompted, never grasped (that is how double picks happen).
3. **Which one to pick.** Score each instance: height (top layer first), how complete its visible mask is, free depth on
   both sides along the jaw-closing direction, distance from the wall. Pick the best.
4. **How to grasp.** Close along the direction with the deepest gaps; open only to item width plus 4 mm; low closing
   force.
5. **No candidate has room:** the arm can't shake the bowl, so it makes room with a short push into the pile from
   above (singulation), re-look, try again. At most two pushes per item.
6. **Check the pick.** Jaw opening after closing (one item vs two) and the count change in the next overhead frame.

**Metrics:** single-pick success, double-pick rate, neighbours moved more than 5 mm (before/after height maps),
attempts per item, items left when "all" is asked.

**Done when (row 2.11):** on 20 seeded piles, at least 80% single-pick success with a double-pick rate under 10%,
reported with Wilson CIs; tests for seed finding, the double-size mask rule and the pick score.

## Stage 5 · Hardware, on the real arm (row 5.9)

Sim can't tell us how much these help, so they wait for the real SO-101. Order by value for effort:
1. **Long, narrow printed fingers** with a thin tapered "fingernail" at the tip and a TPU or rubber pad above it
   (near-zero cost). Check the new finger geometry in MuJoCo first for wall clearance and reach, then test on the arm.
2. **ParaFlex Fin Ray fingers** (TPU, stock servo, under $20) for round or soft items like cherries; bulkier, so check
   wall clearance.
3. **Suction add-on** (SO-ARM101 mount listed from about $19, plus a small pump): flat-topped items, items pinned
   against walls, and the top layer of a cherry pile. Check the payload with the pump on STS3215 servos.
4. Optional later: a true parallel gripper (about $62–100 in parts) or an asymmetric "dig" finger for thin objects.

**Real-arm test set (fixed):** the S6 position classes and the dense pile, 10 trials each, before and after each
hardware change, reported separately from sim. Add: container bumps per pick and fruit damage for soft items.

## Order of work

1. Stage 0 (diagnosis) → Stage 1 → Stage 2, with S6 re-run after each, so each change has its own before/after number.
2. Stage 3 (camera inside containers), then S6 camera only.
3. Stage 4 (dense pile) after S6 is stable; it reuses the container model and the finger sweep.
4. Stage 5 when the real arm arrives (Phase 5).

## Things sim can and can't tell us

- **Trust sim for:** reachability with 5 joints, finger–wall collisions, jaw direction and tilt choice, the drag and
  push logic, and the perception code on rendered depth with injected holes.
- **Don't trust sim for:** compliant fingers, nail insertion under objects, suction seals, how far an object slides when
  dragged, soft-fruit deformation and damage, real stereo depth artefacts.
- Camera note: keep the overhead camera at least about 30 cm above the container floor (the Gemini 335's best range
  starts at 0.26–0.3 m). A wrist camera a few centimetres above a bin won't give usable stereo depth.
