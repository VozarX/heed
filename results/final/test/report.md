Final objects: 200 trials with 100 objects, each done by every method

| | picked up | 95% range | right at the first try | says it holds it, but does not |
|---|---|---|---|---|
| Old script | 138 of 200 (69%) | 62-75% | 138 | 4 |
| Grasp network, first run (weaker grip check) | 163 of 200 (82%) | 76-86% | 154 | 14 |
| HEED, first run (helped by true positions) | 187 of 200 (94%) | 89-96% | 182 | 3 |
| Grasp network (GR-ConvNet) | 166 of 200 (83%) | 77-88% | 154 | 10 |
| HEED | 185 of 200 (92%) | 88-95% | 177 | 4 |

| shape | Old script | Grasp network, first run (weaker grip check) | HEED, first run (helped by true positions) | Grasp network (GR-ConvNet) | HEED |
|---|---|---|---|---|---|
| thin | 29 of 34 (85%) | 27 of 34 (79%) | 32 of 34 (94%) | 30 of 34 (88%) | 32 of 34 (94%) |
| small | 34 of 34 (100%) | 32 of 34 (94%) | 34 of 34 (100%) | 32 of 34 (94%) | 34 of 34 (100%) |
| round | 29 of 34 (85%) | 30 of 34 (88%) | 33 of 34 (97%) | 30 of 34 (88%) | 34 of 34 (100%) |
| box | 20 of 32 (62%) | 29 of 32 (91%) | 32 of 32 (100%) | 29 of 32 (91%) | 31 of 32 (97%) |
| irregular | 24 of 34 (71%) | 29 of 34 (85%) | 33 of 34 (97%) | 29 of 34 (85%) | 32 of 34 (94%) |
| one_spot | 2 of 32 (6%) | 16 of 32 (50%) | 23 of 32 (72%) | 16 of 32 (50%) | 22 of 32 (69%) |

HEED against Old script: 48 trials won only by HEED, 1 only by the other; p = 1.8e-13: a real difference
HEED against Grasp network, first run (weaker grip check): 28 trials won only by HEED, 6 only by the other; p = 0.0002: a real difference
HEED against Grasp network (GR-ConvNet): 25 trials won only by HEED, 6 only by the other; p = 0.00088: a real difference

HEED's failures: canon_ink_cartridge_green (COLLISION), canon_ink_cartridge_green (GRASP_MISSED), crayola_crayons_120_crayons (COLLISION), dancing_alligator (dropped), dancing_alligator (dropped), flat_screwdriver (GRASP_MISSED), google_cardboard_original_package (GRASP_MISSED), google_cardboard_original_package (GRASP_MISSED), perricone_md_cold_plasma_2 (GRASP_MISSED), schleich_allosaurus (dropped), schleich_lion_action_figure (GRASP_MISSED), scissors (GRASP_MISSED), scissors (GRASP_MISSED), top_ten_hi (GRASP_MISSED), top_ten_hi (dropped)

true positions read during the picks: 0

DeepSeek: 941 looks, 0.397 USD
