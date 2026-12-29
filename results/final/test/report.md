Final objects: 200 trials with 100 objects, each done by every method

| | picked up | 95% range | right at the first try | says it holds it, but does not |
|---|---|---|---|---|
| Old script | 138 of 200 (69%) | 62-75% | 138 | 4 |
| Grasp network (GR-ConvNet) | 163 of 200 (82%) | 76-86% | 154 | 14 |
| HEED | 187 of 200 (94%) | 89-96% | 182 | 3 |

| shape | Old script | Grasp network (GR-ConvNet) | HEED |
|---|---|---|---|
| thin | 29 of 34 (85%) | 27 of 34 (79%) | 32 of 34 (94%) |
| small | 34 of 34 (100%) | 32 of 34 (94%) | 34 of 34 (100%) |
| round | 29 of 34 (85%) | 30 of 34 (88%) | 33 of 34 (97%) |
| box | 20 of 32 (62%) | 29 of 32 (91%) | 32 of 32 (100%) |
| irregular | 24 of 34 (71%) | 29 of 34 (85%) | 33 of 34 (97%) |
| one_spot | 2 of 32 (6%) | 16 of 32 (50%) | 23 of 32 (72%) |

HEED against Old script: 50 trials won only by HEED, 1 only by the other; p = 4.6e-14: a real difference
HEED against Grasp network (GR-ConvNet): 30 trials won only by HEED, 6 only by the other; p = 7e-05: a real difference

HEED's failures: 3d_dollhouse_lamp (dropped), bunny_rattle (GRASP_MISSED), canon_ink_cartridge_green (COLLISION), canon_ink_cartridge_green (GRASP_MISSED), dancing_alligator (dropped), full_circle_happy_scraps (GRASP_MISSED), google_cardboard_original_package (GRASP_MISSED), google_cardboard_original_package (GRASP_MISSED), perricone_md_cold_plasma_2 (GRASP_MISSED), perricone_md_cold_plasma_2 (GRASP_MISSED), scissors (GRASP_MISSED), scissors (GRASP_MISSED), top_ten_hi (dropped)

DeepSeek: 275 looks, 0.118 USD
