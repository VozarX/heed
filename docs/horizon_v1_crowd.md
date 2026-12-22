# Horizon evaluation (crowded SO-101 table, seeds 20000+)

| Condition | Tasks | Success (95% CI) | Task progress | Successes/hour | 50% horizon (task seconds) |
| --- | --- | --- | --- | --- | --- |
| classical | 44 | 40/44 = 91% (79-96%) | 97% | 71 | >max |
| no_dossier | 44 | 40/44 = 91% (79-96%) | 97% | 71 | >max |
| no_recover | 44 | 40/44 = 91% (79-96%) | 97% | 73 | >max |
| no_retry | 44 | 40/44 = 91% (79-96%) | 97% | 72 | >max |

Success by task length (skill calls a perfect run needs):

| Condition | 2 | 4 | 6 | 8 | 10 | 12 |
| --- | --- | --- | --- | --- | --- | --- |
| classical | 8/8 | 10/10 | 7/8 | 7/8 | 6/6 | 2/4 |
| no_dossier | 8/8 | 10/10 | 7/8 | 7/8 | 6/6 | 2/4 |
| no_recover | 8/8 | 10/10 | 7/8 | 7/8 | 6/6 | 2/4 |
| no_retry | 8/8 | 10/10 | 7/8 | 7/8 | 6/6 | 2/4 |

- classical: failed steps by code {'IK_UNREACHABLE': 8, 'GRASP_MISSED': 2, 'COLLISION': 12}
- no_dossier: failed steps by code {'IK_UNREACHABLE': 8, 'GRASP_MISSED': 2, 'COLLISION': 12}
- no_recover: failed steps by code {'IK_UNREACHABLE': 8, 'GRASP_MISSED': 3, 'COLLISION': 12}
- no_retry: failed steps by code {'IK_UNREACHABLE': 5, 'GRASP_MISSED': 2, 'COLLISION': 8}
