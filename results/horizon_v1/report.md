# Horizon evaluation (open SO-101 table, seeds 20000+)

| Condition | Tasks | Success (95% CI) | Task progress | Successes/hour | 50% horizon (task seconds) |
| --- | --- | --- | --- | --- | --- |
| camera | 44 | 41/44 = 93% (82-98%) | 98% | 53 | >max |
| classical | 44 | 41/44 = 93% (82-98%) | 97% | 74 | >max |
| no_dossier | 44 | 41/44 = 93% (82-98%) | 97% | 74 | >max |
| no_recover | 44 | 41/44 = 93% (82-98%) | 97% | 74 | >max |
| no_retry | 44 | 41/44 = 93% (82-98%) | 97% | 74 | >max |

Success by task length (skill calls a perfect run needs):

| Condition | 2 | 4 | 6 | 8 | 10 | 12 |
| --- | --- | --- | --- | --- | --- | --- |
| camera | 8/8 | 10/10 | 7/8 | 7/8 | 5/6 | 4/4 |
| classical | 8/8 | 9/10 | 8/8 | 7/8 | 5/6 | 4/4 |
| no_dossier | 8/8 | 9/10 | 8/8 | 7/8 | 5/6 | 4/4 |
| no_recover | 8/8 | 9/10 | 8/8 | 7/8 | 5/6 | 4/4 |
| no_retry | 8/8 | 9/10 | 8/8 | 7/8 | 5/6 | 4/4 |

- camera: failed steps by code {'PLACED_OUTSIDE': 1, 'COLLISION': 2, 'IK_UNREACHABLE': 2}
- classical: failed steps by code {'PLACED_OUTSIDE': 1, 'IK_UNREACHABLE': 3}
- no_dossier: failed steps by code {'PLACED_OUTSIDE': 1, 'IK_UNREACHABLE': 3}
- no_recover: failed steps by code {'PLACED_OUTSIDE': 1, 'IK_UNREACHABLE': 3}
- no_retry: failed steps by code {'PLACED_OUTSIDE': 1, 'IK_UNREACHABLE': 2}
