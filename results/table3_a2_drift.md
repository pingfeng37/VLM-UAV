### Table 3, A2: policy maintenance after a confidence shift at t = 150 s (30 trials per arm)

| arm | detect_s | repair_s | routed_to_BS | low_conf | disruption_s | perturbed |
|---|---|---|---|---|---|---|
| No maintenance | n/a | n/a | 0% | 97% | 0.00 | 0.00 |
| Low-traffic window | 9.01 | 16.84 | 100% | 0% | 0.56 | 1.30 |
| Immediate | 9.01 | 11.35 | 100% | 0% | 0.73 | 2.57 |

Detect: drift onset -> eta_t > theta_refresh = 0.30 (maintenance placed). Repair: onset -> re-synthesized policy loaded. Routed to BS / low-conf.: last 20 tasks of the degraded profile. Disruption: mean added latency of tasks overlapping the 1 s maintenance job (Eq. (9)); perturbed: tasks per trial overlapping it.
