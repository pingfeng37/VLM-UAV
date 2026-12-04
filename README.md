# Reliable and Lightweight Edge–Cloud Collaborative VLM Inference for Multi-UAV Systems

Official code for the paper **"Reliable and Lightweight Edge–Cloud Collaborative Vision-Language Model Inference for Intelligent Multi-UAV Systems"**.

> **Note.** This repository is the *local simulation implementation* of the method: the FOND planner, the orchestrator (Algorithm 1), the two-tier deployment model, and a testbed-calibrated simulator. The physical testbed of the paper (Jetson Nano UAVs, WasmEdge runtime) is not part of this code.

<p align="center">
  <img src="docs/figs/overview.png" width="92%" alt="System overview">
</p>

## Highlights

- **Pre-verified fallback policy.** Orchestration under node failures is a FOND planning problem with a per-episode failure budget *K*. The policy covering every failure sequence of up to *K* failures is synthesized and exhaustively checked before deployment; online recovery is an O(1) table lookup.
- **Bounded recovery time.** The same check returns the recovery time of the worst covered branch (Proposition 1). A fallback runtime is ready **2.05 s** after a node failure, inside the 3 s activation budget.
- **Two-tier Wasm deployment.** Quantized GGUF weights are pre-staged on the UAVs; recovery moves only the **8.2 MB** code module. A container cold pull needs about 102 s on the same nodes, and a fleet-wide code update drops from up to 3,770 s to 12 s.
- **Drift-triggered maintenance.** A drift indicator triggers re-synthesis between recovery episodes, so the policy stays valid over long missions.

<p align="center">
  <img src="docs/figs/architecture.png" width="92%" alt="Orchestration with a pre-verified fallback policy">
</p>

## Repository structure

```text
reliable_vlm/
├── model.py          State (Eq. 1), predicates (Eq. 2, 4), FOND actions of Table 1
├── cost.py           Action cost (Eq. 3), placement-aware migration cost (Eq. 5)
├── planner.py        Counter-augmented problem P_K (Theorem 1), policy synthesis,
│                     exhaustive verification, recovery-time bound (Proposition 1)
├── orchestrator.py   Algorithm 1: offline synthesis, online loop, drift-triggered maintenance
├── maintenance.py    Greedy job placement in low-traffic windows, disruption (Eq. 9)
├── monitor.py        State monitor and drift indicator
├── deployment.py     Two-tier Wasm and container activation paths, fleet staging economics
├── params.py         System parameters of the paper
└── sim/              Testbed-calibrated simulator: channel, recovery episodes,
                      serving queue, simulated execution layer
experiments/          One script per group of paper tables and figures
tests/                Checks of Theorem 1, Proposition 1, Eq. (5), Eq. (9) and Algorithm 1
pddl/domain.pddl      Table 1 in IPC-2008 FOND syntax
docs/figs/            Figures of the paper used in this README
```

The algorithm modules (`model`, `cost`, `planner`, `monitor`, `maintenance`, `orchestrator`) use only the Python standard library. The simulator and the experiments need `numpy` and `matplotlib`.

## Installation

```bash
git clone <this-repository>
cd reliable-vlm-uav
pip install -r requirements.txt
```

Python 3.8 or newer is required.

## Usage

Run the tests, then every experiment (about 6 s in total). Tables are written to `results/*.md` and `results/*.csv`, figures to `results/figs/`.

```bash
python -m pytest -q tests
python -m experiments.run_all
```

The recovery episode of Section 3.3 (*d₁* runs out of memory, the code transfer to *d₂* is cut off, the BS completes the request) can be replayed on its own:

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

### Experiments

| Command | Paper item |
|---|---|
| `python -m experiments.serving` | Table 3 (failure-free serving) |
| `python -m experiments.algorithm1 a1` | Table 4, A1 (failure injection F1–F3) |
| `python -m experiments.algorithm1 a2` | Table 4, A2 (drift repair) |
| `python -m experiments.deployment` | Tables 5 and 6, Fig. 7 (activation paths, staging economics) |
| `python -m experiments.synthesis` | Table 7 (synthesis and verification) |
| `python -m experiments.recovery attribution` | Fig. 6, Table S5 (planner × substrate) |
| `python -m experiments.recovery scaling` | Tables 8 and 9, Fig. 8 (fleets of 2–20 UAVs) |
| `python -m experiments.recovery coverage partition link` | Tables S9, S10, Fig. S3 (sensitivity) |

All scripts use fixed random seeds.

### Using the planner directly

```python
from reliable_vlm import params as pp
from reliable_vlm.model import State
from reliable_vlm.planner import FondPlanner

facts = pp.facts(n=5, bs_busy=True)          # weights pre-staged on ceil(n/2) UAVs
s0 = State("qwen2-vl-2b", code_loaded=frozenset({"d1"}))
planner = FondPlanner(pp.PROFILES, pp.cost_model(), K=2, outcome_weights=pp.OUTCOME_WEIGHTS)

policy = planner.synthesize(facts, s0)       # raises NoCoverageError if no policy exists
print(policy.report.W_K, policy.report.W_hat_K)   # 6.0 s bound, 4.10 s worst covered branch
print(policy.lookup(s0, 0))                  # pi*(s0, 0) -> EXECUTE_LOCAL(tau,d1)
```

`Orchestrator` in `reliable_vlm/orchestrator.py` runs Algorithm 1 on top of a monitor, a maintenance scheduler and an `Executor`. The simulated execution layer in `reliable_vlm/sim/executor.py` implements that interface; a deployment on real nodes would provide its own.

## Main results

Numbers below are those reported in the paper.

### Collaborative inference and recovery (Table 3)

| Metric | Det. PDDL | DRL | **Ours** |
|---|---:|---:|---:|
| E2E latency P95 (ms) | 330 | 416 | **244** |
| Latency CV | 0.36 | 0.40 | **0.28** |
| Recovery success, K = 1 | 97% | 97% | **100%** |
| Recovery time, K = 1 (s) | 2.31 | 2.16 | **2.05** |
| Recovery time, K = 2 (s) | 3.42 | 3.15 | **2.90** |
| Warm-start dispatch (ms) | 118 | 138 | **52** |
| Memory footprint, RSS (GB) | 3.1 | 3.6 | **1.9** |

### Recovery episode, stage by stage (Table 4, A3)

| Stage | Detection | Policy lookup | Code transfer (8.2 MB) | Runtime cold start | Total |
|---|---:|---:|---:|---:|---:|
| Mean (ms) | 108.8 | < 0.1 | 1,207.2 | 733.8 | **2,049.8** |

<p align="center">
  <img src="docs/figs/deployment.png" width="88%" alt="Two-tier deployment">
</p>

### Planner × deployment substrate (Fig. 6)

On the same substrate the four planners recover within 0.26 s of each other. The substrate decides whether recovery takes seconds.

| Substrate | K = 1 recovery time |
|---|---:|
| Wasm two-tier | 2.05 – 2.31 s |
| Docker, image pre-pulled | 0.79 – 0.85 s |
| Docker, cold pull | ≈ 102 s |

<p align="center">
  <img src="docs/figs/attribution.png" width="88%" alt="Planner x substrate recovery analysis">
</p>

### Policy synthesis and verification (Table 7)

| n | K | Reachable states | Synthesis (ms) | Failure sequences | Execution paths | Ŵ_K (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 151 | 3 | 8 | 42 | 2.05 |
| 2 | 2 | 226 | 6 | 23 | 90 | 2.89 |
| 5 | 1 | 287 | 7 | 8 | 50 | 2.05 |
| 5 | 2 | 638 | 20 | 23 | 110 | 4.10 |
| 10 | 1 | 703 | 18 | 8 | 66 | 2.05 |
| 10 | 2 | 2,806 | 91 | 23 | 150 | 4.10 |
| 20 | 1 | 2,583 | 69 | 8 | 106 | 2.05 |
| 20 | 2 | 22,786 | 1,086 | 23 | 250 | 4.10 |

Every execution reaches the goal in every configuration. The bound is W_K = K × 3 s at the design values of assumption A3.

### Fleet-scale recovery (Table 9, K = 1)

Recovery success within the 3 s budget / recovery-time P95 (s). `-SA` marks the staging-aware variants.

| n | FOND (ours) | Det. PDDL | DRL | DRL-SA | S-A-Opt | S-A-Opt-SA |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 97% / 2.6 | 97% / 2.6 | 97% / 2.5 | 97% / 2.4 | 97% / 2.5 | 97% / 2.6 |
| 5 | 97% / 2.3 | 93% / 3.4 | 67% / 5.6 | 97% / 2.5 | 53% / 6.5 | 100% / 2.5 |
| 10 | 97% / 2.4 | 97% / 2.6 | 63% / 5.1 | 90% / 2.5 | 47% / 8.5 | 93% / 3.9 |
| 20 | **100% / 2.8** | 83% / 5.0 | 63% / 7.5 | 90% / 3.4 | 50% / 11.8 | 87% / 4.2 |

<p align="center">
  <img src="docs/figs/sim_scale.png" width="88%" alt="Simulation scalability across fleet sizes">
</p>

### Assumption tests (Table 4, A1 and A2)

| A1: failures answered by the assigned policy entry | F1 partition | F2 edge OOM | F3 BS overload | Total |
|---|---:|---:|---:|---:|
| K = 1 | 4/4 | 3/3 | 3/3 | 10/10 |
| K = 2 | 4/4 | 3/3 | 3/3 | 10/10 |

| A2: drift repair (30 trials per arm) | Detection (s) | Within SLO | Disruption (s) | Low-confidence |
|---|---:|---:|---:|---:|
| No maintenance | n/a | 5% | 0.00 | 96% |
| Low-traffic window | 4.3 | 85% | 0.07 | 7% |
| Immediate | 4.3 | 89% | 0.88 | 7% |

### Lightweight deployment (Table 6)

| n | Staged nodes | Per-node storage, Wasm / Docker (MB) | Code-update airtime: Wasm | Docker (layer-cached) | Docker (full) |
|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 2,174 / 2,559 | 2 s | 100 s | 754 s |
| 5 | 3 | 2,174 / 2,559 | 4 s | 150 s | 1,131 s |
| 10 | 5 | 2,174 / 2,559 | 6 s | 250 s | 1,885 s |
| 20 | 10 | 2,174 / 2,559 | **12 s** | 499 s | 3,770 s |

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
  year    = {2026}
}
```
