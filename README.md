<div align="center">

# Reliable & Lightweight Edge–Cloud VLM Inference for Multi-UAV Systems

**Companion code for the paper**<br>
*Reliable and Lightweight Edge–Cloud Collaborative Vision-Language Model Inference for Intelligent Multi-UAV Systems*

![python](https://img.shields.io/badge/python-3.8%2B-3776AB?logo=python&logoColor=white)
![core deps](https://img.shields.io/badge/core-stdlib%20only-success)
![tests](https://img.shields.io/badge/tests-21%20passed-brightgreen)
![runtime](https://img.shields.io/badge/all%20experiments-~6%20s-blue)

[Overview](#overview) •
[Quick start](#quick-start) •
[Reproducing the paper](#reproducing-the-paper) •
[Results](#results) •
[Code map](#code-map) •
[Simplifications](#simplifications) •
[Citation](#citation)

</div>

---

## Overview

A fleet of UAVs serves vision-language requests together with a ground base station (BS). Compact 4-bit VLMs run on the UAVs, and a larger VLM runs on the BS. This repository implements the two ideas of the paper:

- **Pre-verified fallback planning.** Orchestration under node failures is a FOND planning problem with a per-episode failure budget *K*. Before the mission, the planner synthesizes a policy table that covers every sequence of up to *K* failures, checks it exhaustively, and computes the recovery time of its worst covered branch. Online, each recovery is a table lookup.
- **Two-tier Wasm deployment.** Quantized GGUF weights are pre-staged on the UAVs. Recovery moves only the 8.2 MB code module, so every fallback action has a cost bound of seconds instead of the minutes a container pull takes.

```mermaid
flowchart LR
    subgraph Offline["Phase 1 · offline on the BS"]
        A[FOND model<br/>Table 1] --> B[Counter-augmented P_K<br/>Theorem 1]
        B --> C[Strong-solution synthesis<br/>+ cost ranking]
        C --> D[Exhaustive check<br/>W_K, Ŵ_K · Prop. 1]
    end
    subgraph Online["Phase 2 · online"]
        E[State monitor<br/>s_t, k_fail] --> F{"π*(s_t, k_fail)<br/>O(1) lookup"}
        F -->|EXECUTE_LOCAL| G[UAV edge node]
        F -->|OFFLOAD_STATION| H[Base station]
        F -->|MIGRATE_CODE| I[8.2 MB code module<br/>to a staged node]
    end
    subgraph Maint["Phase 3 · between episodes"]
        J[Drift η_t > θ_refresh] --> K[Greedy placement<br/>in low-traffic windows]
        K --> L[Re-synthesis]
    end
    D --> F
    L --> F
```

> [!NOTE]
> This is a **theoretical demonstration**. The physical testbed (Jetson Nano UAVs, WasmEdge, real VLMs) is replaced by a small simulation whose stage times are sampled around the paper's measurements. The planner, the guarantees and Algorithm 1 are implemented as described in the paper and run unchanged on top of it.

## Quick start

```bash
pip install -r requirements.txt     # numpy, matplotlib, pytest
```

```bash
python -m pytest -q tests           # 21 checks of the formal claims
```

```bash
python -m experiments.run_all       # every table and figure, ~6 s
```

Outputs go to `results/*.md` and `results/*.csv` (tables) and `results/figs/*.png` (figures).

To watch Algorithm 1 handle the recovery episode of Section 3.3 step by step:

```bash
python -m experiments.algorithm1 episode
```

```text
Recovery episode of Section 3.3 (K = 2):
  k_fail=0  EXECUTE_LOCAL(tau,d1)              -> node_fail
  k_fail=1  MIGRATE_CODE(qwen2-vl-2b,bs,d2)    -> transfer_fail
  k_fail=2  OFFLOAD_STATION(tau)               -> bs_done
completed: ['t1'] | online re-syntheses: 0 | W_K = 6.00 s, W_hat_K = 2.89 s
```

Node *d1* runs out of memory, the code transfer to *d2* is cut off, and the BS completes the request. Both failures are answered by pre-computed entries, and no search runs online.

## Reproducing the paper

| Command | Paper item | What it shows |
|---|---|---|
| `python -m experiments.serving` | Table 2 (serving rows) | P95, CV and throughput of each scheduler at 85 tasks/min |
| `python -m experiments.algorithm1 a1` | Table 3, A1 | F1–F3 failures injected at K = 1, 2 are answered by their policy entry |
| `python -m experiments.algorithm1 a2` | Table 3, A2 | confidence drift is detected and repaired by re-synthesis |
| `python -m experiments.deployment` | Tables 4, 6 · Fig. 7 | activation paths, storage and code-update airtime |
| `python -m experiments.synthesis` | Table 7 | states, synthesis time, checker counts, W_K and Ŵ_K |
| `python -m experiments.recovery attribution` | Fig. 6 · Table S4 | planner × deployment substrate |
| `python -m experiments.recovery scaling` | Tables 8, 9 · Fig. 8 | recovery from 2 to 20 UAVs, staging-blind and staging-aware |
| `python -m experiments.recovery coverage partition link` | Tables S7, S8 · Fig. S3 | staging coverage, BS partition, link throughput |

Every script uses fixed seeds, so repeated runs give identical tables.

## Results

### Values that follow from the model

These are computed by the planner and the cost model, not sampled, so they match the paper exactly or to rounding.

| Quantity | Paper | This repo |
|---|---:|---:|
| Recovery-time bound W_K (K = 1 / 2) | 3.00 / 6.00 s | 3.00 / 6.00 s |
| Worst covered branch Ŵ_K, K = 1, any n | 2.05 s | 2.05 s |
| Ŵ_K, K = 2, n = 2 / n ≥ 5 | 2.89 / 4.10 s | 2.89 / 4.10 s |
| Longest execution, K = 1 / 2 | ≤ 4 / ≤ 6 actions | 3 / 5 actions |
| A1: injected failures matched, K = 1 / 2 | 10/10 · 10/10 | 10/10 · 10/10 |
| Largest artifact inside the 3 s budget at 55 Mbps | ≈ 15 MB | 14.8 MB |
| Mean activation at 31 Mbps (design point B_min), simulated over 60 trials | 2.96 s | 2.97 s |
| Fleet code-update airtime, n = 20: Wasm / Docker layer / Docker full | 12 / 499 / 3,770 s | 12 / 493 / 3,722 s |

### Simulated results

The simulation reproduces the trends of the paper. Its percentages and tails differ in detail, because it is a smaller model than the paper's simulator.

<table>
<tr>
<td width="50%"><img src="results/figs/fig_attribution.png" alt="planner x substrate"></td>
<td width="50%"><img src="results/figs/fig_activation.png" alt="activation paths"></td>
</tr>
<tr>
<td><b>Planner × substrate (n = 2).</b> The substrate sets the order of magnitude: about 2 s on Wasm two-tier, about 0.9 s with a pre-pulled image, 100–280 s on a cold pull. On one substrate the planners differ by tenths of a second.</td>
<td><b>Activation paths.</b> Activation time grows with the artifact that must cross the link. Only the code module fits the 3 s budget at 55 Mbps.</td>
</tr>
</table>

<img src="results/figs/fig_sim_scale.png" alt="fleet scaling">

**Fleet scaling.** The pre-computed policy keeps single-failure recovery inside the 3 s budget at every fleet size. The staging-blind DRL proxy and S-A-Opt lose success rate as the fleet grows, and their staging-aware variants (`-SA`) close most of that gap.

| K = 1 recovery P95 (s) | FOND (ours) | Det. PDDL | DRL proxy | DRL-SA | S-A-Opt | S-A-Opt-SA |
|---|---:|---:|---:|---:|---:|---:|
| n = 2 | **2.27** | 2.59 | 2.58 | 2.58 | 2.42 | 2.56 |
| n = 5 | **2.24** | 3.13 | 5.48 | 2.54 | 7.15 | 2.52 |
| n = 10 | 2.91 | 3.25 | 7.94 | **2.51** | 10.83 | 2.72 |
| n = 20 | **2.78** | 3.03 | 6.56 | 3.01 | 14.21 | 3.59 |

**Drift repair (A2).** The confidence of one edge profile drops at t = 150 s. The drift indicator crosses θ_refresh = 0.30 after about 9 s, and the re-synthesized policy moves the degraded profile to the BS.

| Arm | Detect (s) | Repair (s) | Low-confidence after | Tasks perturbed |
|---|---:|---:|---:|---:|
| No maintenance | n/a | n/a | 97% | 0 |
| Low-traffic window | 9.0 | 16.8 | 0% | 1.3 |
| Immediate | 9.0 | 11.4 | 0% | 2.6 |

Placing the job in a low-traffic window perturbs about half as many tasks as running it at once, and the repair arrives about 5 s later.

All tables, including the ones not shown here, are in [`results/`](results/).

## Code map

```text
reliable_vlm/
├── model.py          State (Eq. 1), predicates (Eq. 2, 4), FOND actions of Table 1
├── cost.py           Action cost (Eq. 3), migration cost (Eq. 5), per-edge time bounds
├── planner.py        P_K (Theorem 1), synthesis, exhaustive check, W_K / Ŵ_K (Prop. 1)
├── orchestrator.py   Algorithm 1, three phases
├── maintenance.py    Greedy placement in low-traffic windows, disruption (Eq. 9)
├── monitor.py        Node reports → Boolean fluents, drift indicator η_t
├── deployment.py     Wasm two-tier vs. Docker activation paths, fleet economics
├── params.py         Every paper parameter, with its source table
└── sim/
    ├── channel.py    Shared 802.11ac channel and stage-time sampling
    ├── recovery.py   Recovery episodes for the four planners and four substrates
    ├── serving.py    Failure-free serving queue (Table 2)
    ├── executor.py   Simulated execution layer behind Algorithm 1
    └── setup.py      Builds the simulated testbed and an orchestrator
experiments/          One script per group of paper tables, plus run_all.py
tests/                Checks of Theorem 1, Proposition 1, Eq. (5), (9) and Algorithm 1
pddl/domain.pddl      Table 1 in IPC-2008 FOND syntax, for reference
```

The algorithm modules (`model`, `cost`, `planner`, `monitor`, `maintenance`, `orchestrator`) use only the Python standard library. The execution layer sits behind the `Executor` interface in `orchestrator.py`. A real deployment would put WasmEdge nodes behind the same interface in place of `sim/executor.py`.

<details>
<summary><b>How Algorithm 1 works, step by step</b></summary>

1. **Model.** `Domain` implements the four actions of Table 1 with their `oneof` branches. The failure branches (`node_fail`, `bs_reject`, `transfer_fail`) realize F1–F3 and record which component failed. `Facts` holds the fluents frozen during one synthesis (capacity, weight placement, BS load). `State` holds the fluents that change inside one recovery episode.
2. **Synthesis** (`FondPlanner.synthesize`, line 3). It builds P_K and runs a backward fixpoint to get the covered set; a strong solution exists iff (s₀, 0) is in it. It then ranks the admissible actions in every covered state by outcome-weighted cost (Eq. 3). Last, it checks the table from every initial context and computes W_K at the design values and Ŵ_K at the measured stage means. A configuration without coverage raises `NoCoverageError` before deployment.
3. **Online loop** (`Orchestrator.run`, lines 4–28). Each iteration observes the state and makes one lookup `π*(s_t, k_fail)`. Completion ends the episode and resets `k_fail`, a failure increments it, and queuing or a finished code transfer leaves it unchanged. A (K+1)-th failure, or a state with no table entry, triggers re-synthesis.
4. **Maintenance** (lines 30–37). It is admitted when η_t > θ_refresh or jobs are pending, and only when `k_fail = 0`. Jobs are placed greedily in low-traffic windows. Once a job has run, the drifted (node, profile) pairs are marked degraded and the policy is re-synthesized.

</details>

## Simplifications

The method follows the paper. Where the full system would be heavy, the code uses a simple model instead:

| Component | Paper | This repo |
|---|---|---|
| Nodes and VLMs | Jetson Nano UAVs, RTX 4070 Ti BS, real models | Stage times sampled around Table 3, Table S2 and Table S3 |
| Confidence φ_τ | Model output | Scripted distribution, shifted to inject drift |
| Wireless link | 802.11ac testbed; SimPy channel model | Shared channel, 54.0 Mbps (n = 2) to 38.1 Mbps (n = 20), transfer noise CV 0.093 |
| Det. PDDL | Fast Downward `lama-first` | Staging-aware rule with the measured 0.22 s replanning cycle |
| DRL | Trained PPO; proxy in simulation | Proxy only: BS-first prior 0.3, 150 ms forward pass |
| Docker | Real images | Image sizes and start times of Table 4 |
| Serving | Testbed trials | FIFO queue per node, Poisson arrivals, no Wi-Fi round trip |

The paper does not give a few values, so they were chosen here and are marked in [`params.py`](reliable_vlm/params.py): per-profile memory demands, the outcome frequencies used to rank actions, and the drift window |T_recent| = 10.

> [!IMPORTANT]
> Known differences from the paper:
> - Serving latencies are lower than on the testbed, because the queue model omits the wireless round trip.
> - Synthesis state counts are smaller, because the state encoding is coarser.
> - On a Docker cold pull, the DRL proxy recovers within budget in about 37% of trials, against 0% in the paper. Its BS-first prior sometimes routes the recovery to the BS, which holds every artifact and needs no image pull in this model.

## Scope of the guarantees

The guarantees cover the orchestration logic, that is, whether and how fast a fallback runtime becomes ready, under assumptions A1–A3 of Section 3.3. They do not cover VLM output quality, failure types outside F1–F3, observation errors, or a BS crash.

## Citation

```bibtex
@article{feng2026reliable,
  title   = {Reliable and Lightweight Edge--Cloud Collaborative Vision-Language Model
             Inference for Intelligent Multi-UAV Systems},
  author  = {Feng, Ping and Wang, Jinguang and Guo, Qixin and Ning, Jiahong and
             Yang, Tingting and Friderikos, Vasilis},
  journal = {Computers and Electrical Engineering},
  note    = {Submitted},
  year    = {2026}
}
```
