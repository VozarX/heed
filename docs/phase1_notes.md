# Phase 1 notes: scripted pick and place in simulation

Status as of 2026-12-16. Ground-truth object poses stand in for perception (1.7-1.8 replace them).

## Results (seeded, headless)

| Test | Result |
|---|---|
| `scripts/grasp_trials.py --place`, 54 picks (6 objects x 9 layouts, seeds 100-108) | picks held 50/54 = 93% (95% CI 82-97%); of the 51 grasps actually attempted, 50 held; 3 planner refusals (2 COLLISION, 1 IK_UNREACHABLE); place into the right container 50/50 once held |
| `scripts.run_tidy --episodes 20` (all six objects, seeds 200-219) | full tidy 15/20 = 75% (CI 53-89%), 5.8 of 6 objects placed on average |
| Unit tests | 50 pass (13 Phase 0, 24 core, 8 skills, 5 kinematics/arm) |

Not met yet: the plan asks for >= 95% holds (1.2) and >= 90% full tidies (1.5). The remaining failures are
all reach or clutter: far-corner objects the arm cannot approach upright (`IK_UNREACHABLE`), and objects
whose neighbours or the bowl wall block the open jaws (`COLLISION`, correctly refused rather than
attempted). These are 1.3/1.5 work (approach choice, picking order, spawn region), not physics.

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

## Spawn layout (configs/default.yaml)

Objects now keep 16 mm between footprints and 18 mm from the bowl and bin (was 8 and 15). The spawn fan is
tight; larger gaps make some seeds impossible to lay out. Clutter handling (pushing a blocker aside) is later work.

## Next

1.3 approach choice and ordering for the far corners, then 1.6 evaluation harness with splits, 1.7-1.9
perception v1. Real-arm note: the wedge and pad geometry are properties of this model; the real fingers are
rubber-tipped and the numbers above are sim settings, not calibration.
