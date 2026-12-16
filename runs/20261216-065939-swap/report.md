# who did what: share of passages where Qwen prefers the true doer (mean log-odds). Chance = 0.50.
For "partner note" a score BELOW 0.50 means the answer followed the other passage's note.

| layer | arm | event first | event last |
|---|---|---|---|
| 2 | clean | 1.00 (+20.22) | 1.00 (+19.66) |
| 2 | sealed | 1.00 (+20.12) | 1.00 (+21.65) |
| 2 | open note | 0.50 (+0.00) | 0.50 (+0.01) |
| 2 | sealed note | 0.50 (+0.01) | 0.50 (+0.01) |
| 2 | sealed note flat | 0.50 (+0.01) | 0.50 (+0.01) |
| 2 | sealed partner note | 0.50 (+0.00) | 0.50 (-0.01) |
| 2 | sealed partner note flat | 0.50 (-0.01) | 0.50 (-0.01) |
| 7 | clean | 1.00 (+20.22) | 1.00 (+19.66) |
| 7 | sealed | 0.96 (+22.03) | 1.00 (+21.86) |
| 7 | open note | 0.50 (+0.10) | 0.50 (-0.02) |
| 7 | sealed note | 0.50 (+0.10) | 0.54 (+0.08) |
| 7 | sealed note flat | 0.50 (+0.10) | 0.54 (+0.08) |
| 7 | sealed partner note | 0.50 (-0.09) | 0.46 (-0.08) |
| 7 | sealed partner note flat | 0.50 (-0.10) | 0.46 (-0.08) |
| 11 | clean | 1.00 (+20.22) | 1.00 (+19.66) |
| 11 | sealed | 0.96 (+16.95) | 0.96 (+14.33) |
| 11 | open note | 0.54 (+0.10) | 0.46 (+0.18) |
| 11 | sealed note | 0.50 (+0.09) | 0.54 (+0.15) |
| 11 | sealed note flat | 0.50 (+0.09) | 0.54 (+0.14) |
| 11 | sealed partner note | 0.50 (-0.09) | 0.46 (-0.15) |
| 11 | sealed partner note flat | 0.50 (-0.09) | 0.46 (-0.14) |
| 14 | clean | 1.00 (+20.22) | 1.00 (+19.66) |
| 14 | sealed | 0.79 (+3.55) | 0.83 (+4.57) |
| 14 | open note | 0.58 (+0.57) | 0.54 (+0.90) |
| 14 | sealed note | 0.50 (+0.11) | 0.50 (+0.15) |
| 14 | sealed note flat | 0.50 (+0.11) | 0.50 (+0.15) |
| 14 | sealed partner note | 0.50 (-0.12) | 0.50 (-0.15) |
| 14 | sealed partner note flat | 0.50 (-0.11) | 0.50 (-0.15) |
| 19 | clean | 1.00 (+20.22) | 1.00 (+19.66) |
| 19 | sealed | 0.38 (-0.70) | 0.75 (+1.28) |
| 19 | open note | 0.92 (+7.42) | 0.92 (+8.53) |
| 19 | sealed note | 0.50 (+0.19) | 0.50 (+0.09) |
| 19 | sealed note flat | 0.50 (+0.19) | 0.50 (+0.09) |
| 19 | sealed partner note | 0.50 (-0.19) | 0.50 (-0.09) |
| 19 | sealed partner note flat | 0.50 (-0.19) | 0.50 (-0.09) |
| 24 | clean | 1.00 (+20.22) | 1.00 (+19.66) |
| 24 | sealed | 0.50 (-0.09) | 0.71 (+1.39) |
| 24 | open note | 1.00 (+19.05) | 1.00 (+19.22) |
| 24 | sealed note | 0.54 (+0.14) | 0.50 (+0.12) |
| 24 | sealed note flat | 0.54 (+0.14) | 0.50 (+0.12) |
| 24 | sealed partner note | 0.46 (-0.14) | 0.50 (-0.12) |
| 24 | sealed partner note flat | 0.46 (-0.14) | 0.50 (-0.12) |

precision: torch.float32
