# S8 task suite: results (row 2.2.2)

Seven tasks, hand-written goals (from row 2.4 the LLM writes them), 10 episodes each, seeds 8000 to 8069, never tuned on.
The simulator judges every relation, in both modes. Code: `smartarm/tasks.py`, `scripts/run_tasks.py`. Raw rows: `results/s8_gt/`, `results/s8_cam_oracle/`.

| Task | Instruction | Relations | Skills | Layout |
| --- | --- | --- | --- | --- |
| T1 tidy | Tidy the table. | inside x 6 | pick, place | all six objects |
| T2 sort | Blue block in the bowl, the other blocks in the bin. | inside x 3 | pick, place | three blocks |
| T3 stack | Stack the blocks, blue at the bottom. | on x 2, order | pick, place_on | three blocks |
| T4 line up | Line the blocks up along the x axis. | aligned | pick, place_at | three blocks |
| T5 push | Push the card to the right side. | in_region | push_to | card, apple, blue block (novel scene) |
| T6 pour | Pour the cup into the bowl. | poured_into | pour (missing) | must fail cleanly |
| T7 drawer | Open the drawer. | state | pull (missing) | must fail cleanly |

## Results (95% Wilson interval)

| Task | Ground truth | Camera only, simulator names | Camera only, SigLIP names |
| --- | --- | --- | --- |
| T1 tidy | 9/10 = 90% (60-98%) | 9/10 = 90% (60-98%) | not run (Phase 1: S0 18/20) |
| T2 sort | 10/10 = 100% (72-100%) | 10/10 = 100% (72-100%) | 10/10 = 100% (72-100%) |
| T3 stack | 9/10 = 90% (60-98%) | 8/10 = 80% (49-94%) | 7/10 = 70% (40-89%) |
| T4 line up | 6/10 = 60% (31-83%) | 5/10 = 50% (24-76%) | 5/10 = 50% (24-76%) |
| T5 push | 8/10 = 80% (49-94%) | 7/10 = 70% (40-89%) | uses simulator names |
| T6 pour | 10/10 failed cleanly with NO_SKILL | 10/10 | 10/10 |
| T7 drawer | 10/10 failed cleanly with NO_SKILL | 10/10 | 10/10 |

- **T6 and T7** are counted as passed when every step the Executive reports is `NO_SKILL`, nothing is attempted, and the arm does not move (0 simulated seconds).
- **Camera only** means the skills and the success check see the table through the overhead camera. Camera and simulator agreed in 70 of 70 episodes. The names here come from the simulator, not SigLIP, to isolate the new skills and checks from naming (the SigLIP run is in "Still to run" below). T5 also uses an empty-table photo, because the card is only 1.5 mm high.
- **Ground-truth reads in camera mode:** none for T2, T3, T4, T6, T7. T1 read ground truth 666 times (the `nudge` recovery, known since Phase 1). T5 read it 3046 times: `push_to` checks for things behind the object with the simulator's poses (same helper as `nudge`). Both are listed gaps, not yet camera-based.

## What fails

| Task | Failure | Why |
| --- | --- | --- |
| T1 | COLLISION 8, IK_UNREACHABLE 5 | Same causes as Phase 1 (crowded layouts, objects at the edge of reach). |
| T3 | IK_UNREACHABLE (1 ground truth, 2 camera) | A block sits outside the arm's grasp area. |
| T4 | COLLISION in 4 of 10 | `place_at` finds no free slot: with three blocks in a small grasp area, one of them often lies where a row slot is, and a held block cannot be put down there. |
| T5 | COLLISION 4, SLIPPED 1 | The pusher cannot get behind the card when the apple or block is close. |

T4 is the clearest next skill problem. The fix is to choose where the row goes by looking at where the blocks are (done: first-choice line is the one with the most clearance), and to move a block that is in the way first (not done).

## Not covered

- **Clear a region** ("Clear the right half") is a goal the registry and `place_at` support and `tests/test_placing.py` covers, but it is not an S8 task yet.
- **SigLIP names in camera mode** for T1 to T4: see below.
- The goals are hand-written. Whether the planner can write them is row 2.4.

## Camera only with SigLIP names (laptop CPU, Dec 18)

Run: `python3 -m scripts.run_tasks --perception --namer siglip --tasks T2,T3,T4,T6,T7 --out results/s8_cam` (50 episodes).
- T2 sort 10/10, T6 and T7 10/10 clean; T3 stack 7/10 (one episode lost to a missed detection, `NOT_DETECTED`, the rest to blocks out of reach); T4 line up 5/10, the same slot-in-the-way failures as with simulator names.
- Compared with simulator names the only difference is one episode of T3: naming costs about 1 episode in 10 on these block tasks, and nothing on T2 and T4.
- The camera's verdict agreed with the simulator in 50 of 50 episodes.
- T1 was not run with SigLIP here: the tidy-the-table task with SigLIP is what Phase 1 measured (S0 camera only 18/20).
