### Table 6: pre-staging storage and code-update airtime (55 Mbps)

| n | staged | wasm_mb | docker_mb | ratio | wasm_update_s | docker_layer_update_s | docker_full_update_s |
|---|---|---|---|---|---|---|---|
| 2 | 2 | 2178.20 | 2559.00 | 1.17 | 2.39 | 98.68 | 744.44 |
| 5 | 3 | 2178.20 | 2559.00 | 1.17 | 3.58 | 148.01 | 1116.65 |
| 10 | 5 | 2178.20 | 2559.00 | 1.17 | 5.96 | 246.69 | 1861.09 |
| 20 | 10 | 2178.20 | 2559.00 | 1.17 | 11.93 | 493.38 | 3722.18 |

Wasm: GGUF files of both edge profiles + one shared 8.2 MB module per node. Docker: full image of each profile. Layer update: the 169.6 MB runtime layer of each image. At n = 20 the gap is 41x (layer) to 312x (full).
