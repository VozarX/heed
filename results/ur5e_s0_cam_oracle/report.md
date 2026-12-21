# Evaluation ur5e-cam-oracle

| Split | What changes | Episodes | Full tidy | 95% CI | Mean objects placed | Sim s per success |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | seen objects, fresh layouts | 40 | 33/40 = 82% | 68-91% | 5.8/6 | 157 |

## S0: seen objects, fresh layouts
- Failed steps by code: {'SLIPPED': 14, 'PLACED_OUTSIDE': 10, 'GRASP_MISSED': 12, 'NOT_DETECTED': 32}
- Objects left unplaced: {'blue_block': 3, 'green_block': 3, 'purple_block': 3}
- Camera verdict agrees with the simulator in 36/40 episodes (camera says tidy in 35); ground-truth reads by skills (nudge only): 0
