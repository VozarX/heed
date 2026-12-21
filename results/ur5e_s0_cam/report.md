# Evaluation ur5e-cam-colour

| Split | What changes | Episodes | Full tidy | 95% CI | Mean objects placed | Sim s per success |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | seen objects, fresh layouts | 20 | 0/20 = 0% | 0-16% | 3.1/6 | n/a |

## S0: seen objects, fresh layouts
- Failed steps by code: {'PLACED_OUTSIDE': 38, 'COLLISION': 130, 'SLIPPED': 4, 'GRASP_MISSED': 2, 'NOT_DETECTED': 8}
- Objects left unplaced: {'apple': 19, 'purple_block': 16, 'green_block': 3, 'blue_block': 1}
- Camera verdict agrees with the simulator in 20/20 episodes (camera says tidy in 0); ground-truth reads by skills (nudge only): 10560
