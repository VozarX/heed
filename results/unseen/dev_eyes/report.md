Unseen objects, dev, method eyes: 60 trials, up to 3 grasps each

| shape | picked | | 95% range | why not |
|---|---|---|---|---|
| thin | 9 of 9 | 100% | 70%-100% |  |
| small | 13 of 13 | 100% | 77%-100% |  |
| round | 8 of 8 | 100% | 68%-100% |  |
| box | 6 of 7 | 86% | 49%-97% | NOT_DETECTED 1 |
| irregular | 12 of 12 | 100% | 76%-100% |  |
| one_spot | 11 of 11 | 100% | 74%-100% |  |
| **all** | 59 of 60 | 98% | 91%-100% | NOT_DETECTED 1 |

objects picked at least once: 59 of 60
never picked: closetmaid_premium_fabric_cube_mini

Seeing, first look at each scene:
  the vision model put a box on the target (overlap 0.5 or more): 60 of 60
  a good outline of it from SAM 2 (overlap 0.5 / 0.75 or more): 59 / 57 of 60
  things it saw where there is nothing: 0
  time per look: 2.8 s finding + 4.3 s tracing; 1.1 looks per object; 0.027 USD in all

The same 60 trials: 59 picked here, 57 in results/unseen/dev_real_080cm
  only here: c_toy_airplane (NOT_DETECTED), dell_ink_cartridge_mini (dropped)
  only there: none
