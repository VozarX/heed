Shape suite, arm ur5e, mode generic, split train, seeds 200-255, 56 trials, 105 s

| Class | n | found | picked | placed in goal |
|---|---|---|---|---|
| thin_long | 7 | 5/7 = 71% (36%-92%) | 2/7 = 29% (8%-64%) | 2/7 = 29% (8%-64%) |
| flat | 9 | 6/9 = 67% (35%-88%) | 2/9 = 22% (6%-55%) | 0/9 = 0% (0%-30%) |
| small_round | 6 | 3/6 = 50% (19%-81%) | 3/6 = 50% (19%-81%) | 0/6 = 0% (0%-39%) |
| medium_round | 12 | 12/12 = 100% (76%-100%) | 12/12 = 100% (76%-100%) | 12/12 = 100% (76%-100%) |
| box | 12 | 12/12 = 100% (76%-100%) | 11/12 = 92% (65%-99%) | 8/12 = 67% (39%-86%) |
| tall_thin | 4 | 4/4 = 100% (51%-100%) | 4/4 = 100% (51%-100%) | 3/4 = 75% (30%-95%) |
| irregular | 6 | 6/6 = 100% (61%-100%) | 5/6 = 83% (44%-97%) | 4/6 = 67% (30%-90%) |
| **all** | 56 | 48/56 = 86% (74%-93%) | 39/56 = 70% (57%-80%) | 29/56 = 52% (39%-64%) |

| Object | class | n | picked | placed | failure codes |
|---|---|---|---|---|---|
| chalk | thin_long | 3 | 2 | 2 | {'GRASP_MISSED': 1} |
| pen | thin_long | 2 | 0 | 0 | {'GRASP_MISSED': 2} |
| pencil | thin_long | 2 | 0 | 0 | {'NOT_FOUND': 2} |
| card | flat | 3 | 2 | 0 | {'SLIPPED': 2, 'GRASP_MISSED': 1} |
| coin | flat | 3 | 0 | 0 | {'NOT_FOUND': 3} |
| sticky_pad | flat | 3 | 0 | 0 | {'TOO_WIDE': 3} |
| cherry | small_round | 3 | 3 | 0 | {'PLACED_OUTSIDE': 3} |
| marble | small_round | 3 | 0 | 0 | {'NOT_FOUND': 3} |
| apple | medium_round | 3 | 3 | 3 |  |
| ball | medium_round | 3 | 3 | 3 |  |
| lemon | medium_round | 3 | 3 | 3 |  |
| orange | medium_round | 3 | 3 | 3 |  |
| blue_block | box | 3 | 3 | 2 | {'SLIPPED': 1} |
| dice | box | 2 | 2 | 0 | {'SLIPPED': 1, 'PLACED_OUTSIDE': 1} |
| green_block | box | 3 | 3 | 3 |  |
| matchbox | box | 2 | 2 | 2 |  |
| snack_box | box | 2 | 1 | 1 | {'GRASP_MISSED': 1} |
| bottle | tall_thin | 2 | 2 | 1 | {'SLIPPED': 1} |
| candle | tall_thin | 2 | 2 | 2 |  |
| banana | irregular | 2 | 2 | 2 |  |
| dumbbell | irregular | 2 | 2 | 2 |  |
| mug | irregular | 2 | 1 | 0 | {'TOO_WIDE': 1, 'PLACED_OUTSIDE': 1} |
