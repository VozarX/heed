# S8 task suite

| Task | Instruction | Episodes | Result | 95% CI | Relations met | What counts |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | Tidy the table. | 10 | 9/10 = 90% | 60-98% | 98% | all relations true (simulator) |
| T2 | Blue block in the bowl, the other blocks in the bin. | 10 | 10/10 = 100% | 72-100% | 100% | all relations true (simulator) |
| T3 | Stack the blocks, blue at the bottom. | 10 | 9/10 = 90% | 60-98% | 95% | all relations true (simulator) |
| T4 | Line the blocks up along the x axis. | 10 | 6/10 = 60% | 31-83% | 60% | all relations true (simulator) |
| T5 | Push the card to the right side. | 10 | 8/10 = 80% | 49-94% | 80% | all relations true (simulator) |
| T6 | Pour the cup into the bowl. | 10 | 10/10 = 100% | 72-100% | 0% | failed cleanly with NO_SKILL |
| T7 | Open the drawer. | 10 | 10/10 = 100% | 72-100% | 0% | failed cleanly with NO_SKILL |

- T1: failed steps by code {'COLLISION': 8, 'PLACED_OUTSIDE': 1, 'IK_UNREACHABLE': 5}
- T2: failed steps by code none
- T3: failed steps by code {'IK_UNREACHABLE': 1}
- T4: failed steps by code {'COLLISION': 4}
- T5: failed steps by code {'COLLISION': 4, 'SLIPPED': 1}
- T6: failed steps by code {'NO_SKILL': 10}
- T7: failed steps by code {'NO_SKILL': 10}
