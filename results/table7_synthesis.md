### Table 7: policy synthesis and exhaustive verification

| n | K | states | table_entries | synthesis_ms | fail_seq | exec_paths | max_actions | covered | W_K_s | W_hat_K_s | resynth_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 34 | 18 | 1.0 +/- 0.2 | 2 | 4 | 3 | True | 3.00 | 2.05 | 0.6 |
| 2 | 2 | 56 | 32 | 1.6 +/- 0.1 | 4 | 8 | 5 | True | 6.00 | 2.89 | 0.2 |
| 5 | 1 | 42 | 22 | 1.2 +/- 0.1 | 2 | 4 | 3 | True | 3.00 | 2.05 | 1.2 |
| 5 | 2 | 114 | 62 | 3.2 +/- 0.2 | 4 | 8 | 5 | True | 6.00 | 4.10 | 2.0 |
| 10 | 1 | 58 | 30 | 1.7 +/- 0.1 | 2 | 4 | 3 | True | 3.00 | 2.05 | 4.1 |
| 10 | 2 | 326 | 170 | 9.6 +/- 3.4 | 4 | 8 | 5 | True | 6.00 | 4.10 | 13.8 |
| 20 | 1 | 98 | 50 | 2.8 +/- 0.1 | 2 | 4 | 3 | True | 3.00 | 2.05 | 19.2 |
| 20 | 2 | 1416 | 720 | 41.7 +/- 3.7 | 4 | 8 | 5 | True | 6.00 | 4.10 | 176.3 |

States: reachable augmented states (s, k) summed over the three profile episodes (BS queue occupied, weights staged on ceil(n/2) nodes). Fail seq / exec paths / W_hat_K: reference episode (Qwen2-VL-2B). W_K is the bound at the 3 s design value per activation, W_hat_K the worst covered branch at the measured stage means (not a bound).
