# Evaluation so101-cam-oracle

| Split | What changes | Episodes | Full tidy | 95% CI | Mean objects placed | Sim s per success |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | seen objects, fresh layouts | 40 | 37/40 = 92% | 80-97% | 5.9/6 | 122 |

## S0: seen objects, fresh layouts
- Failed steps by code: {'COLLISION': 14, 'SLIPPED': 1, 'NOT_DETECTED': 11, 'PLACED_OUTSIDE': 1}
- Objects left unplaced: {'apple': 1, 'orange': 1}
- Camera verdict agrees with the simulator in 39/40 episodes (camera says tidy in 38); ground-truth reads by skills (nudge only): 1332
