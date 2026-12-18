# Pick order: same layouts, different order

| Split | Order | Tidy | 95% CI | Mean sim seconds | Failed steps | Failure codes |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | naive | 39/40 = 98% | 87-100% | 89 | 14 | {'COLLISION': 8, 'PLACED_OUTSIDE': 1, 'IK_UNREACHABLE': 5} |
| S0 | reverse | 34/40 = 85% | 71-93% | 90 | 45 | {'COLLISION': 35, 'IK_UNREACHABLE': 9, 'PLACED_OUTSIDE': 1} |
| S0 | far_first | 36/40 = 90% | 77-96% | 91 | 25 | {'COLLISION': 4, 'IK_UNREACHABLE': 15, 'GRASP_MISSED': 4, 'PLACED_OUTSIDE': 2} |
| S0 | strategy | 39/40 = 98% | 87-100% | 90 | 12 | {'COLLISION': 4, 'PLACED_OUTSIDE': 3, 'IK_UNREACHABLE': 5} |

Paired against the naive order (layouts where exactly one of the two succeeded):

| Split | Order | Only this order tidied | Only naive tidied | Both | Neither | Exact p |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | reverse | 1 | 6 | 33 | 0 | 0.12 |
| S0 | far_first | 1 | 4 | 35 | 0 | 0.38 |
| S0 | strategy | 1 | 1 | 38 | 0 | 1.00 |
