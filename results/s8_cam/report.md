# S8 task suite

| Task | Instruction | Episodes | Result | 95% CI | Relations met | What counts |
| --- | --- | --- | --- | --- | --- | --- |
| T2 | Blue block in the bowl, the other blocks in the bin. | 10 | 10/10 = 100% | 72-100% | 100% | all relations true (simulator) |
| T3 | Stack the blocks, blue at the bottom. | 10 | 7/10 = 70% | 40-89% | 85% | all relations true (simulator) |
| T4 | Line the blocks up along the x axis. | 10 | 5/10 = 50% | 24-76% | 50% | all relations true (simulator) |
| T6 | Pour the cup into the bowl. | 10 | 10/10 = 100% | 72-100% | 0% | failed cleanly with NO_SKILL |
| T7 | Open the drawer. | 10 | 10/10 = 100% | 72-100% | 0% | failed cleanly with NO_SKILL |

- T2: failed steps by code none; camera verdict agrees with the simulator in 10/10, ground-truth reads 0
- T3: failed steps by code {'NOT_DETECTED': 1, 'IK_UNREACHABLE': 3}; camera verdict agrees with the simulator in 10/10, ground-truth reads 0
- T4: failed steps by code {'COLLISION': 5}; camera verdict agrees with the simulator in 10/10, ground-truth reads 0
- T6: failed steps by code {'NO_SKILL': 10}; camera verdict agrees with the simulator in 10/10, ground-truth reads 0
- T7: failed steps by code {'NO_SKILL': 10}; camera verdict agrees with the simulator in 10/10, ground-truth reads 0
