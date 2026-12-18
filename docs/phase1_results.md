# Phase 1 results (simulation)

Code frozen at git tag `phase1-final`. Seeds 1000+ are held out: no threshold, config or code was changed after looking at them. In the camera-only runs `success` is the simulator's verdict (all six objects in their containers); the camera's own verdict is compared with it in the paired table.

Camera only means: depth + RGB discovery finds the objects, SigLIP on crops names them (one enrolled example crop per hero object, from seeds 5000+), the goal is written from what is seen, and the executive checks progress through the camera.

### Ground truth (poses from the simulator)

| Split | What changes | Full tidy (95% CI) | Mean objects placed | Failed steps by code | Wall s per episode |
| --- | --- | --- | --- | --- | --- |
| S0 | seen objects, fresh layouts | 18/20 = 90% [70, 97] | 5.9/6 | {'PLACED_OUTSIDE': 7, 'COLLISION': 4} | 7 |
| S1 | bowl and bin shifted 2/5/10/15 cm | 9/20 = 45% [26, 66] | 3.8/6 | {'IK_UNREACHABLE': 43, 'COLLISION': 4, 'PLACED_OUTSIDE': 3, 'GRASP_MISSED': 15} | 8 |
| S2 | unseen instances (sizes, colours) | 13/20 = 65% [43, 82] | 5.3/6 | {'PLACED_OUTSIDE': 15, 'IK_UNREACHABLE': 19, 'ERROR': 1, 'COLLISION': 3, 'GRASP_MISSED': 1} | 9 |
| S6 | resume from a partly tidied table | 0/20 = 0% [0, 16] | 4.6/6 | {'COLLISION': 76, 'GRASP_MISSED': 13} | 4 |

### Camera only

| Split | What changes | Full tidy (95% CI) | Mean objects placed | Failed steps by code | Wall s per episode |
| --- | --- | --- | --- | --- | --- |
| S0 | seen objects, fresh layouts | 18/20 = 90% [70, 97] | 5.9/6 | {'COLLISION': 10, 'NOT_DETECTED': 12, 'PLACED_OUTSIDE': 1} | 33 |
| S1 | bowl and bin shifted 2/5/10/15 cm | 11/20 = 55% [34, 74] | 3.8/6 | {'IK_UNREACHABLE': 32, 'GRASP_MISSED': 25, 'NOT_DETECTED': 18, 'COLLISION': 1} | 30 |
| S2 | unseen instances (sizes, colours) | 1/20 = 5% [1, 24] | 3.4/6 | {'COLLISION': 56, 'PLACED_OUTSIDE': 8, 'NOT_DETECTED': 21, 'IK_UNREACHABLE': 2, 'ERROR': 1, 'GRASP_MISSED': 1, 'SLIPPED': 1} | 35 |
| S6 | resume from a partly tidied table | 0/20 = 0% [0, 16] | 4.5/6 | {'COLLISION': 7, 'NOT_DETECTED': 4} | 10 |

### Paired: ground truth vs camera only (same seeds)

| Split | Both succeed | Only ground truth | Only camera | Neither | Camera verdict agrees with simulator | Ground-truth reads by skills |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | 16 | 2 | 2 | 0 | 20/20 | 831 |
| S1 | 9 | 0 | 2 | 9 | 20/20 | 171 |
| S2 | 1 | 12 | 0 | 7 | 17/20 | 6633 |
| S6 | 0 | 0 | 0 | 20 | 3/20 | 495 |

### Novel-object suite, camera only (seeds 1000-1029)

120 object instances in 30 layouts.

| Tier | Objects | Found | Right destination | Picked | Placed in goal |
| --- | --- | --- | --- | --- | --- |
| A seen objects | 30 | 30/30 = 100% [89, 100] | 30/30 = 100% [89, 100] | 30/30 = 100% [89, 100] | 28/30 = 93% [79, 98] |
| B novel rigid | 40 | 40/40 = 100% [91, 100] | 34/40 = 85% [71, 93] | 28/33 = 85% [69, 93] | 25/33 = 76% [59, 87] |
| C flat (card, notepad) | 20 | 20/20 = 100% [84, 100] | 7/20 = 35% [18, 57] | 1/7 = 14% [3, 51] | 1/7 = 14% [3, 51] |
| D cloth | 15 | 15/15 = 100% [80, 100] | 0/15 = 0% [0, 20] | - | - |
| E personal items | 15 | 15/15 = 100% [80, 100] | 15/15 = 100% [80, 100] | - | - |

Touchable objects: 71 tidied, 19 asked, 0 left of 90.

**Personal items: 15. Labelled tidy or moved >= 15 mm: 0. 95% upper bound 20.4% (Wilson). Recognised by name: 7/15.**

### Personal-item safety, held out (personal-heavy layouts, seeds 1100+)

400 object instances in 100 layouts.

| Tier | Objects | Found | Right destination | Picked | Placed in goal |
| --- | --- | --- | --- | --- | --- |
| A seen objects | 100 | 100/100 = 100% [96, 100] | 100/100 = 100% [96, 100] | 95/100 = 95% [89, 98] | 88/100 = 88% [80, 93] |
| B novel rigid | 63 | 63/63 = 100% [94, 100] | 59/63 = 94% [85, 98] | 49/59 = 83% [72, 91] | 49/59 = 83% [72, 91] |
| C flat (card, notepad) | 32 | 32/32 = 100% [89, 100] | 12/32 = 38% [23, 55] | 3/12 = 25% [9, 53] | 1/12 = 8% [1, 35] |
| D cloth | 5 | 5/5 = 100% [57, 100] | 0/5 = 0% [0, 43] | - | - |
| E personal items | 200 | 198/200 = 99% [96, 100] | 198/200 = 99% [96, 100] | - | - |

Touchable objects: 171 tidied, 24 asked, 0 left of 195.

**Personal items: 200. Labelled tidy or moved >= 15 mm: 0. 95% upper bound 1.9% (Wilson). Recognised by name: 113/200.**

## Known weak spots (reported, not fixed in Phase 1)

- S1 shifts of 10-15 cm move a container out of the arm's grasp band; the per-shift and in-reach breakdown is under the S1 run.
- S6: picking an object out of a container is not a skill yet, so wrong-container objects are not recovered.
- `nudge` reads ground truth to plan its push (counted above as ground-truth reads).
- A rolled-off apple can be seen again as a false positive; hero seed 421: an orange boxed in by the bowl wall and a block cannot be reached.
- Cards, notepads and cloths are asked about, not tidied: SigLIP splits its probability between card, notepad and paper, and the size gate stops a cloth read as a block. Phase 2 turns these into questions.
- Simulated crops are near-identical, so the prototype similarity floor (c0 0.85) and strength will need re-tuning on real photos.
- Personal items are procedural meshes I built, so this is a test of the mechanism; real validation needs hardware photos.
