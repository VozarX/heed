# Evaluation phase 1 baseline (classical, ground truth)

| Split | What changes | Episodes | Full tidy | 95% CI | Mean objects placed | Sim s per success |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | seen objects, fresh layouts | 40 | 38/40 = 95% | 83-99% | 6.0/6 | 88 |
| S1 | bowl and bin shifted 2/5/10/15 cm | 40 | 22/40 = 55% | 40-69% | 4.0/6 | 88 |
| S2 | unseen instances (sizes, colours) | 40 | 24/40 = 60% | 45-74% | 5.5/6 | 90 |
| S6 | resume from a partly tidied table | 40 | 3/40 = 8% | 3-20% | 4.7/6 | 44 |

## S0: seen objects, fresh layouts
- Failed steps by code: {'COLLISION': 8, 'GRASP_MISSED': 4, 'IK_UNREACHABLE': 8, 'PLACED_OUTSIDE': 1}
- Objects left unplaced: {'orange': 1, 'apple': 1}

## S1: bowl and bin shifted 2/5/10/15 cm
- Failed steps by code: {'IK_UNREACHABLE': 85, 'COLLISION': 7, 'GRASP_MISSED': 39, 'SLIPPED': 1}
- Objects left unplaced: {'apple': 10, 'banana': 11, 'blue_block': 15, 'green_block': 15, 'orange': 12, 'purple_block': 15}
- By container shift: 2 cm 9/10, 5 cm 10/10, 10 cm 3/10, 15 cm 0/10
- By whether both containers stay inside the grasp band: in reach 22/26, out of reach 0/14

## S2: unseen instances (sizes, colours)
- Failed steps by code: {'PLACED_OUTSIDE': 44, 'IK_UNREACHABLE': 14, 'COLLISION': 14, 'GRASP_MISSED': 9}
- Objects left unplaced: {'orange': 3, 'purple_block': 12, 'banana': 1, 'blue_block': 2}

## S6: resume from a partly tidied table
- Failed steps by code: {'COLLISION': 128, 'GRASP_MISSED': 50, 'PLACED_OUTSIDE': 1}
- Objects left unplaced: {'blue_block': 11, 'apple': 5, 'purple_block': 8, 'banana': 12, 'green_block': 10, 'orange': 5}
- Objects that started correct and ended wrong: 0; redundant pick-ups of finished objects: 0; objects needing a fix at the start: 3.0 on average
