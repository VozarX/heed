# Pick order: same layouts, different order

| Split | Order | Tidy | 95% CI | Mean sim seconds | Failed steps | Failure codes |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | naive | 0/30 = 0% | 0-11% | 0 | 0 | {'ERROR': 30} |
| S0 | far_first | 0/30 = 0% | 0-11% | 0 | 0 | {'ERROR': 30} |
| S0 | strategy | 0/30 = 0% | 0-11% | 0 | 0 | {'ERROR': 30} |

Paired against the naive order (layouts where exactly one of the two succeeded):

| Split | Order | Only this order tidied | Only naive tidied | Both | Neither | Exact p |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | far_first | 0 | 0 | 0 | 30 | 1.00 |
| S0 | strategy | 0 | 0 | 0 | 30 | 1.00 |
