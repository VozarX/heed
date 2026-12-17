# Evaluation

| Split | What changes | Episodes | Full tidy | 95% CI | Mean objects placed | Sim s per success |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | seen objects, fresh layouts | 40 | 37/40 = 92% | 80-97% | 5.9/6 | 89 |
| S1 | bowl and bin shifted 2/5/10/15 cm | 40 | 22/40 = 55% | 40-69% | 4.0/6 | 90 |
| S2 | unseen instances (sizes, colours) | 40 | 24/40 = 60% | 45-74% | 5.5/6 | 91 |
| S6 | resume from a partly tidied table | 40 | 3/40 = 8% | 3-20% | 4.7/6 | 47 |

## S0: seen objects, fresh layouts
- Failed steps by code: {'PLACED_OUTSIDE': 9, 'COLLISION': 7, 'IK_UNREACHABLE': 5}
- Objects left unplaced: {'purple_block': 2, 'orange': 1}

## S1: bowl and bin shifted 2/5/10/15 cm
- Failed steps by code: {'IK_UNREACHABLE': 89, 'COLLISION': 4, 'PLACED_OUTSIDE': 2, 'GRASP_MISSED': 43}
- Objects left unplaced: {'apple': 10, 'banana': 10, 'blue_block': 15, 'green_block': 15, 'orange': 13, 'purple_block': 15}
- By container shift: 2 cm 9/10, 5 cm 10/10, 10 cm 3/10, 15 cm 0/10
- By whether both containers stay inside the grasp band: in reach 22/26, out of reach 0/14

## S2: unseen instances (sizes, colours)
- Failed steps by code: {'PLACED_OUTSIDE': 44, 'IK_UNREACHABLE': 28, 'COLLISION': 8, 'GRASP_MISSED': 11}
- Objects left unplaced: {'orange': 4, 'purple_block': 12, 'apple': 2, 'blue_block': 1}

## S6: resume from a partly tidied table
- Failed steps by code: {'COLLISION': 146, 'GRASP_MISSED': 34}
- Objects left unplaced: {'blue_block': 12, 'apple': 6, 'purple_block': 8, 'banana': 12, 'green_block': 10, 'orange': 5}
- Objects that started correct and ended wrong: 0; redundant pick-ups of finished objects: 0; objects needing a fix at the start: 3.0 on average
