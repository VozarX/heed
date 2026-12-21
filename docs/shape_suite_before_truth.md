Shape suite, arm ur5e, mode truth, split train, seeds 200-255, 56 trials, 63 s

| Class | n | found | picked | placed in goal |
|---|---|---|---|---|
| thin_long | 7 | 7/7 = 100% (65%-100%) | 2/7 = 29% (8%-64%) | 1/7 = 14% (3%-51%) |
| flat | 9 | 9/9 = 100% (70%-100%) | 2/9 = 22% (6%-55%) | 1/9 = 11% (2%-44%) |
| small_round | 6 | 6/6 = 100% (61%-100%) | 5/6 = 83% (44%-97%) | 5/6 = 83% (44%-97%) |
| medium_round | 12 | 12/12 = 100% (76%-100%) | 12/12 = 100% (76%-100%) | 12/12 = 100% (76%-100%) |
| box | 12 | 12/12 = 100% (76%-100%) | 12/12 = 100% (76%-100%) | 12/12 = 100% (76%-100%) |
| tall_thin | 4 | 4/4 = 100% (51%-100%) | 4/4 = 100% (51%-100%) | 4/4 = 100% (51%-100%) |
| irregular | 6 | 6/6 = 100% (61%-100%) | 4/6 = 67% (30%-90%) | 4/6 = 67% (30%-90%) |
| **all** | 56 | 56/56 = 100% (94%-100%) | 41/56 = 73% (60%-83%) | 39/56 = 70% (57%-80%) |

| Object | class | n | picked | placed | failure codes |
|---|---|---|---|---|---|
| chalk | thin_long | 3 | 2 | 1 | {'PLACED_OUTSIDE': 1, 'GRASP_MISSED': 1} |
| pen | thin_long | 2 | 0 | 0 | {'GRASP_MISSED': 2} |
| pencil | thin_long | 2 | 0 | 0 | {'GRASP_MISSED': 2} |
| card | flat | 3 | 2 | 1 | {'PLACED_OUTSIDE': 1, 'GRASP_MISSED': 1} |
| coin | flat | 3 | 0 | 0 | {'GRASP_MISSED': 3} |
| sticky_pad | flat | 3 | 0 | 0 | {'TOO_WIDE': 3} |
| cherry | small_round | 3 | 3 | 3 |  |
| marble | small_round | 3 | 2 | 2 | {'GRASP_MISSED': 1} |
| apple | medium_round | 3 | 3 | 3 |  |
| ball | medium_round | 3 | 3 | 3 |  |
| lemon | medium_round | 3 | 3 | 3 |  |
| orange | medium_round | 3 | 3 | 3 |  |
| blue_block | box | 3 | 3 | 3 |  |
| dice | box | 2 | 2 | 2 |  |
| green_block | box | 3 | 3 | 3 |  |
| matchbox | box | 2 | 2 | 2 |  |
| snack_box | box | 2 | 2 | 2 |  |
| bottle | tall_thin | 2 | 2 | 2 |  |
| candle | tall_thin | 2 | 2 | 2 |  |
| banana | irregular | 2 | 2 | 2 |  |
| dumbbell | irregular | 2 | 2 | 2 |  |
| mug | irregular | 2 | 0 | 0 | {'TOO_WIDE': 2} |
