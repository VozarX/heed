Shape suite, arm ur5e, mode generic, split train, seeds 200-311, 112 trials, 575 s

| Class | n | found | picked | placed in goal |
|---|---|---|---|---|
| thin_long | 16 | 16/16 = 100% (81%-100%) | 16/16 = 100% (81%-100%) | 16/16 = 100% (81%-100%) |
| flat | 16 | 16/16 = 100% (81%-100%) | 13/16 = 81% (57%-93%) | 13/16 = 81% (57%-93%) |
| small_round | 10 | 10/10 = 100% (72%-100%) | 10/10 = 100% (72%-100%) | 10/10 = 100% (72%-100%) |
| medium_round | 20 | 20/20 = 100% (84%-100%) | 20/20 = 100% (84%-100%) | 20/20 = 100% (84%-100%) |
| box | 25 | 25/25 = 100% (87%-100%) | 22/25 = 88% (70%-96%) | 17/25 = 68% (48%-83%) |
| tall_thin | 10 | 10/10 = 100% (72%-100%) | 10/10 = 100% (72%-100%) | 8/10 = 80% (49%-94%) |
| irregular | 15 | 15/15 = 100% (80%-100%) | 13/15 = 87% (62%-96%) | 8/15 = 53% (30%-75%) |
| **all** | 112 | 112/112 = 100% (97%-100%) | 104/112 = 93% (87%-96%) | 92/112 = 82% (74%-88%) |

| Object | class | n | picked | placed | failure codes |
|---|---|---|---|---|---|
| chalk | thin_long | 6 | 6 | 6 |  |
| pen | thin_long | 5 | 5 | 5 |  |
| pencil | thin_long | 5 | 5 | 5 |  |
| card | flat | 5 | 5 | 5 |  |
| coin | flat | 6 | 4 | 4 | {'GRASP_MISSED': 2} |
| sticky_pad | flat | 5 | 4 | 4 | {'GRASP_MISSED': 1} |
| cherry | small_round | 5 | 5 | 5 |  |
| marble | small_round | 5 | 5 | 5 |  |
| apple | medium_round | 5 | 5 | 5 |  |
| ball | medium_round | 5 | 5 | 5 |  |
| lemon | medium_round | 5 | 5 | 5 |  |
| orange | medium_round | 5 | 5 | 5 |  |
| blue_block | box | 5 | 5 | 3 | {'SLIPPED': 2} |
| dice | box | 5 | 5 | 4 | {'PLACED_OUTSIDE': 1} |
| green_block | box | 5 | 5 | 3 | {'SLIPPED': 2} |
| matchbox | box | 5 | 5 | 5 |  |
| snack_box | box | 5 | 2 | 2 | {'GRASP_MISSED': 3} |
| bottle | tall_thin | 5 | 5 | 4 | {'SLIPPED': 1} |
| candle | tall_thin | 5 | 5 | 4 | {'SLIPPED': 1} |
| banana | irregular | 5 | 4 | 4 | {'GRASP_MISSED': 1} |
| dumbbell | irregular | 5 | 5 | 4 | {'PLACED_OUTSIDE': 1} |
| mug | irregular | 5 | 4 | 0 | {'TOO_WIDE': 1, 'PLACED_OUTSIDE': 2, 'SLIPPED': 2} |
