# Pick order (row 2.8)

The Executive picks the next relation among those that are ready. `smartarm/core/ordering.py` has four orders:

| Order | What it does |
| --- | --- |
| naive | the order the planner wrote the goal in |
| reverse | the planner's order backwards (a stand-in for a planner that writes the awkward order first) |
| far_first | objects far from the arm first |
| strategy | things that roll first, then ordinary objects (far first), hard and fragile objects last |

Tags (`rolls`, `hard`, `fragile`) come from the planner's optional `hints` in the goal (see `goal_schema.md`); in the simulator tests they come from
the object shapes (`sim_hints`). `order` pairs in the goal always win.

## Development result (tuning seeds 200-239, S0 hero layouts, ground truth, same 40 layouts for every order)

| Order | Tidy | 95% CI | Collisions | Failed steps |
| --- | --- | --- | --- | --- |
| naive | 39/40 = 98% | 87-100% | 8 | 14 |
| strategy | 39/40 = 98% | 87-100% | 4 | 12 |
| far_first | 36/40 = 90% | 77-96% | 4 | 25 |
| reverse | 34/40 = 85% | 71-93% | 35 | 45 |

Paired: strategy tidied 5 layouts that reverse did not, reverse tidied 0 (exact p = 0.06). Strategy against naive: 1 layout each way.

What this says (tuning seeds, so not a final number):
- The planner's natural order for "tidy the table" (apple, orange, banana, blocks; all 20 plans in `results/plan_check.jsonl` were identical) already puts
  the round things first, so the strategy cannot beat it on S0: the table is at 98% with either.
- What the strategy does is make the result independent of the order the planner happens to write: the worst order (reverse) loses 13 points and
  causes four times the collisions, the strategy loses none. Far-first alone is worse than naive (the far objects are the reach-limited ones).
- The S0 spawn region is already at the densest the six objects fit (every narrower region fails to place them), so there is no denser layout to test on.
- S1 (shifted containers) is dominated by the containers being out of reach, not by the order (4 pilot layouts, 0-1 tidied with every order).

Held-out run, once, at the end (seeds 1000-1049):

    for m in naive reverse strategy; do xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.order_eval --splits S0 --n 50 --seed0 1000 --modes $m --out results/order_final & done; wait
    python3 -m scripts.order_eval --splits S0 --n 50 --seed0 1000 --out results/order_final --report-only
