### Table S4 / Fig. 6: planner x substrate recovery (simulation, n = 2, 30 trials)

| planner | substrate | K1_median_IQR | K1_P95 | K2_median | succ_K1 | succ_K2 |
|---|---|---|---|---|---|---|
| FOND (ours) | wasm_two_tier | 2.03 [1.97, 2.10] | 2.28 | 2.94 | 100% | 100% |
| FOND (ours) | wasm_staged | 0.85 [0.82, 0.89] | 1.40 | 1.68 | 100% | 100% |
| FOND (ours) | docker_prepulled | 0.85 [0.77, 0.89] | 1.56 | 1.71 | 100% | 100% |
| FOND (ours) | docker_cold | 171.39 [99.76, 283.33] | 312.43 | 176.34 | 0% | 0% |
| Det. PDDL | wasm_two_tier | 2.30 [2.21, 2.37] | 2.63 | 3.35 | 97% | 100% |
| Det. PDDL | wasm_staged | 1.06 [1.03, 1.11] | 1.20 | 2.13 | 100% | 100% |
| Det. PDDL | docker_prepulled | 1.04 [0.97, 1.14] | 1.17 | 2.11 | 100% | 100% |
| Det. PDDL | docker_cold | 183.68 [102.30, 270.87] | 320.96 | 165.64 | 0% | 3% |
| DRL proxy | wasm_two_tier | 2.16 [1.01, 2.24] | 2.34 | 3.06 | 100% | 100% |
| DRL proxy | wasm_staged | 0.97 [0.94, 1.01] | 1.07 | 1.96 | 100% | 100% |
| DRL proxy | docker_prepulled | 1.00 [0.91, 1.07] | 1.71 | 1.88 | 100% | 100% |
| DRL proxy | docker_cold | 95.17 [1.03, 260.91] | 316.46 | 103.99 | 37% | 40% |
| S-A-Opt | wasm_two_tier | 2.26 [2.19, 2.36] | 2.64 | 3.27 | 100% | 100% |
| S-A-Opt | wasm_staged | 1.04 [1.01, 1.07] | 1.10 | 2.07 | 100% | 100% |
| S-A-Opt | docker_prepulled | 1.03 [0.97, 1.12] | 1.70 | 2.10 | 100% | 100% |
| S-A-Opt | docker_cold | 188.01 [97.77, 298.02] | 324.10 | 128.36 | 0% | 3% |

Recovery time in seconds, first failure to a ready fallback runtime. Succ.: within the pooled K x 3 s budget. P95 is the second-largest of 30.
