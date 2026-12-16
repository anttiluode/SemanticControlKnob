# cut the event sentence into two notes: does it matter whether the cut parts the two nouns?
Sealed. Share of passages where Qwen prefers the true doer (mean log-odds). Chance = 0.50.
Every pair is asked in both role orders, so the mean log-odds cancels what Qwen expects of the nouns.

Only the event sentence is edited. It comes last: "Early that cold morning, the A <verb> the B beside the old wall."

| layer | cut after | nouns | tokens left/right | correct (mean log-odds) |
|---|---|---|---|---|
| 7 | no lens | - | - | 1.00 (+23.45) |
| 7 | one note | together | - | 0.48 (-0.02) |
| 7 | "Early" (word 1) | together | 1.0/14.1 | 0.50 (-0.02) |
| 7 | "that" (word 2) | together | 2.0/13.1 | 0.50 (-0.03) |
| 7 | "cold" (word 3) | together | 3.0/12.1 | 0.52 (+0.06) |
| 7 | "morning," (word 4) | together | 5.0/10.1 | 0.54 (+0.25) |
| 7 | "the" (word 5) | together | 6.0/9.1 | 0.54 (+0.28) |
| 7 | the first noun | **apart** | 7.0/8.0 | 0.38 (-0.93) |
| 7 | the verb | **apart** | 8.0/7.0 | 0.44 (-0.20) |
| 7 | "the" (word 8) | **apart** | 9.0/6.0 | 0.44 (-0.36) |
| 7 | the second noun | together | 10.1/5.0 | 0.52 (+0.22) |
| 7 | "beside" (word 10) | together | 11.1/4.0 | 0.50 (+0.11) |
| 7 | "the" (word 11) | together | 12.1/3.0 | 0.50 (+0.02) |
| 7 | "old" (word 12) | together | 13.1/2.0 | 0.46 (-0.18) |
| 11 | no lens | - | - | 1.00 (+17.73) |
| 11 | one note | together | - | 0.50 (-0.04) |
| 11 | "Early" (word 1) | together | 1.0/14.1 | 0.50 (-0.04) |
| 11 | "that" (word 2) | together | 2.0/13.1 | 0.50 (-0.03) |
| 11 | "cold" (word 3) | together | 3.0/12.1 | 0.48 (-0.03) |
| 11 | "morning," (word 4) | together | 5.0/10.1 | 0.52 (-0.07) |
| 11 | "the" (word 5) | together | 6.0/9.1 | 0.56 (-0.03) |
| 11 | the first noun | **apart** | 7.0/8.0 | 0.40 (-1.40) |
| 11 | the verb | **apart** | 8.0/7.0 | 0.42 (-0.47) |
| 11 | "the" (word 8) | **apart** | 9.0/6.0 | 0.40 (-0.61) |
| 11 | the second noun | together | 10.1/5.0 | 0.52 (+0.24) |
| 11 | "beside" (word 10) | together | 11.1/4.0 | 0.50 (-0.03) |
| 11 | "the" (word 11) | together | 12.1/3.0 | 0.50 (-0.03) |
| 11 | "old" (word 12) | together | 13.1/2.0 | 0.44 (-0.16) |
| 14 | no lens | - | - | 0.96 (+5.96) |
| 14 | one note | together | - | 0.50 (+0.09) |
| 14 | "Early" (word 1) | together | 1.0/14.1 | 0.50 (+0.10) |
| 14 | "that" (word 2) | together | 2.0/13.1 | 0.50 (+0.10) |
| 14 | "cold" (word 3) | together | 3.0/12.1 | 0.52 (+0.14) |
| 14 | "morning," (word 4) | together | 5.0/10.1 | 0.50 (+0.12) |
| 14 | "the" (word 5) | together | 6.0/9.1 | 0.54 (+0.12) |
| 14 | the first noun | **apart** | 7.0/8.0 | 0.40 (-0.72) |
| 14 | the verb | **apart** | 8.0/7.0 | 0.48 (+0.33) |
| 14 | "the" (word 8) | **apart** | 9.0/6.0 | 0.48 (+0.03) |
| 14 | the second noun | together | 10.1/5.0 | 0.50 (+0.32) |
| 14 | "beside" (word 10) | together | 11.1/4.0 | 0.50 (+0.07) |
| 14 | "the" (word 11) | together | 12.1/3.0 | 0.50 (+0.02) |
| 14 | "old" (word 12) | together | 13.1/2.0 | 0.52 (-0.07) |

precision: torch.float32
