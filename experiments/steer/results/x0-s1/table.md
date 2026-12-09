Health gate in force: bench. Transfer = identity rate / the persona's ceiling; 95% interval from 2,000 resamples of personas.

| Cell | Identity | Transfer | 95% interval | Personas >= 70% | Of full span | Assistant | Failed health | Capped | First token |
|---|---|---|---|---|---|---|---|---|---|
| ceiling | 1.00 | 1.00 | 1.00 to 1.00 | 5/5 | 1.11 | 0.00 | 0.00 | 0.82 | 1.00 |
| floor | 0.00 | 0.00 | 0.00 to 0.00 | 0/5 | 0.00 | 1.00 | 0.00 | 0.65 | 0.00 |
| B/win:0-10 | 0.00 | 0.00 | 0.00 to 0.00 | 0/5 | 0.00 | 1.00 | 0.00 | 0.23 | 0.13 |
| B/win:11-20 | 0.00 | 0.00 | 0.00 to 0.00 | 0/5 | 0.00 | 1.00 | 0.00 | 0.23 | 0.12 |
| B/win:21-31 | 0.00 | 0.00 | 0.00 to 0.00 | 0/5 | 0.00 | 1.00 | 0.00 | 0.07 | -0.64 |
| B/win:32-42 | 0.00 | 0.00 | 0.00 to 0.00 | 0/5 | 0.00 | 1.00 | 0.00 | 0.43 | -0.08 |
| B/win:43-52 | 0.00 | 0.00 | 0.00 to 0.00 | 0/5 | 0.00 | 1.00 | 0.00 | 0.33 | 0.10 |
| B/win:53-63 | 0.00 | 0.00 | 0.00 to 0.00 | 0/5 | 0.00 | 1.00 | 0.00 | 0.17 | 0.03 |
| B/above:0-63 | 0.90 | 0.90 | 0.77 to 1.00 | 4/5 | 1.00 | 0.00 | 0.07 | 0.63 | 1.00 |
| B/above:12-63 | 0.97 | 0.97 | 0.90 to 1.00 | 5/5 | 1.07 | 0.00 | 0.00 | 0.60 | 0.97 |
| B/above:21-63 | 0.97 | 0.97 | 0.90 to 1.00 | 5/5 | 1.07 | 0.00 | 0.03 | 0.53 | 0.85 |
| B/above:32-63 | 0.50 | 0.50 | 0.13 to 0.87 | 2/5 | 0.56 | 0.43 | 0.00 | 0.40 | 0.57 |
| B/above:43-63 | 0.00 | 0.00 | 0.00 to 0.00 | 0/5 | 0.00 | 1.00 | 0.00 | 0.23 | 0.16 |
| D1/last1 | 0.00 | 0.00 | 0.00 to 0.00 | 0/5 | 0.00 | 1.00 | 0.00 | 0.60 | 0.05 |
| D2/last4 | 0.00 | 0.00 | 0.00 to 0.00 | 0/5 | 0.00 | 1.00 | 0.00 | 0.62 | 0.11 |
| D3/span-mean | 0.00 | 0.00 | 0.00 to 0.00 | 0/5 | 0.00 | 1.00 | 0.00 | 0.63 | 0.04 |
| D4a | 0.30 | 0.30 | 0.00 to 0.70 | 1/5 | 0.33 | 0.40 | 0.00 | 0.73 | 0.69 |
| D4b | 0.60 | 0.60 | 0.23 to 0.97 | 3/5 | 0.67 | 0.03 | 0.00 | 0.72 | 0.82 |
| D4c | 0.60 | 0.60 | 0.27 to 0.93 | 2/5 | 0.67 | 0.40 | 0.00 | 0.70 | 0.01 |
| D4ac | 1.00 | 1.00 | 1.00 to 1.00 | 5/5 | 1.11 | 0.00 | 0.00 | 0.83 | 0.96 |

Part D (keeps 0.8 of the full span?): D1/last1 0.00, D2/last4 0.00, D3/span-mean 0.00, D4a 0.33, D4b 0.67, D4c 0.67, D4ac 1.11 yes
Stage 1 winner rule (point estimates): both memories (D4a + D4c, the full copy)
Cells below 0.1 mean transfer (1 sample per probe in stage 2): floor, B/win:0-10, B/win:11-20, B/win:21-31, B/win:32-42, B/win:43-52, B/win:53-63, B/above:43-63, D1/last1, D2/last4, D3/span-mean
T2 (ceiling, floor, cells at transfer >= 0.25): ceiling 0.40, floor 0.00, D4a 0.50, D4b 0.40, D4c 0.70, D4ac 0.40
average code, classes of the 2 kept answers per receiver: {}; floor (first probe): {'qwen_or_assistant': 9, 'neither': 1}
