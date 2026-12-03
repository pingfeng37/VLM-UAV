### Table 4: recovery-activation paths at 55 Mbps (detection excluded)

| host | path | profile | artifact_mb | transfer_s | load_s | start_s | total_s |
|---|---|---|---|---|---|---|---|
| jetson | wasm_two_tier | qwen2-vl-2b | 8.20 | 1.19 | 0.00 | 0.73 | 1.93 |
| jetson | wasm_two_tier | smolvlm-500m | 8.20 | 1.19 | 0.00 | 0.73 | 1.93 |
| jetson | docker_prepulled | qwen2-vl-2b | 0.00 | 0.00 | 0.00 | 0.80 | 0.80 |
| jetson | docker_prepulled | smolvlm-500m | 0.00 | 0.00 | 0.00 | 0.65 | 0.65 |
| jetson | docker_cold | qwen2-vl-2b | 1889.00 | 274.76 | 1.70 | 0.80 | 277.26 |
| jetson | docker_cold | smolvlm-500m | 670.00 | 97.45 | 0.60 | 0.65 | 98.70 |
| x86 | wasm_two_tier | qwen2-vl-2b | 8.20 | 1.19 | 0.00 | 3.17 | 4.36 |
| x86 | wasm_two_tier | smolvlm-500m | 8.20 | 1.19 | 0.00 | 2.90 | 4.09 |
| x86 | docker_prepulled | qwen2-vl-2b | 0.00 | 0.00 | 0.00 | 0.80 | 0.80 |
| x86 | docker_prepulled | smolvlm-500m | 0.00 | 0.00 | 0.00 | 0.65 | 0.65 |
| x86 | docker_cold | qwen2-vl-2b | 1889.00 | 274.76 | 1.70 | 0.80 | 277.26 |
| x86 | docker_cold | smolvlm-500m | 670.00 | 97.45 | 0.60 | 0.65 | 98.70 |

x86 Wasm start includes the 583 MB x86-only wasi_nn-ggml plugin; the Jetson anchor is 0.73 s (Table 3). Largest artifact that fits the 3 s budget at 55 Mbps: 14.8 MB.
