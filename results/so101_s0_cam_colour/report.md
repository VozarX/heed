# Evaluation so101-cam-colour

| Split | What changes | Episodes | Full tidy | 95% CI | Mean objects placed | Sim s per success |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | seen objects, fresh layouts | 20 | 0/20 = 0% | 0-16% | 4.0/6 | n/a |

## S0: seen objects, fresh layouts
- Failed steps by code: {'PLACED_OUTSIDE': 19, 'COLLISION': 127, 'NOT_DETECTED': 8, 'IK_UNREACHABLE': 1, 'SLIPPED': 1}
- Objects left unplaced: {'apple': 14}
- Camera verdict agrees with the simulator in 14/20 episodes (camera says tidy in 6); ground-truth reads by skills (nudge only): 11274
