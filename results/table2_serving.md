### Table 2 (serving rows): failure-free three-scenario mix at 85 tasks/min (simulation, n = 2, 10 trials of 10 min)

| scheduler | throughput_per_min | P50_ms | P95_ms | CV | P95_deployable_ms | CV_deployable | OOM_per_trial | dropped_per_trial |
|---|---|---|---|---|---|---|---|---|
| Station-Only | 85.3 +/- 3.2 | 117.00 | 293.97 | 0.59 | 207.97 | 0.55 | 0.00 | 0.00 |
| Aerial-Solo | 11.3 +/- 0.2 | 56266.99 | 59616.06 | 0.12 | 59616.06 | 0.12 | 287.30 | 452.00 |
| S-A-Even | 52.4 +/- 1.3 | 132.21 | 56969.68 | 2.13 | 57846.04 | 1.76 | 145.60 | 184.00 |
| S-A-Opt | 85.2 +/- 3.2 | 118.59 | 2476.06 | 4.33 | 13475.91 | 3.73 | 0.00 | 0.10 |
| Ours | 85.3 +/- 3.2 | 128.99 | 302.52 | 0.52 | 230.61 | 0.49 | 0.00 | 0.00 |

Latencies over completed tasks. Aerial-Solo cannot run LLaVA-1.5-7B on the edge (OOM); edge requests exceeding T_max = 60 s are dropped.
