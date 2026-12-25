# Reliable and Lightweight Edge–Cloud Collaborative VLM Inference for Multi-UAV Systems

Core implementation of **Reliable and Lightweight Collaborative VLM Inference for Multi-UAV Systems**.

A ground base station (BS) and a fleet of UAVs share vision-language model (VLM) inference requests. Before a mission, the planner checks how the system can recover if a node fails. During the mission, the orchestrator looks up the next action using the observed state and the number of failures in the current episode.

<p align="center">
  <img src="docs/figs/overview.png" width="92%" alt="System overview showing the base station and UAV edge nodes">
</p>

## Highlights

- **Pre-verified fallback policy.** The fully observable non-deterministic (FOND) planner checks every modeled outcome of the chosen actions for up to *K* failures per recovery episode. The orchestrator retrieves each action in expected O(1) time.
- **Bounded recovery time.** The verifier computes the longest covered recovery path under the action-time bounds in Proposition 1. On the two-UAV testbed, the median time to a ready fallback runtime was **2.05 s** for *K* = 1.
- **Two-tier Wasm deployment.** UAVs store the quantized GGUF weights before the mission. When a standby node needs the inference code, it receives only the **8.2 MB** Wasm module.
- **Drift-triggered maintenance.** The monitor tracks low-confidence outputs. When drift exceeds a threshold, the scheduler can place policy updates in low-traffic windows between episodes.

<p align="center">
  <img src="docs/figs/architecture.png" width="92%" alt="Policy synthesis, online orchestration and drift-triggered maintenance">
</p>

## Repository structure

```text
reliable_vlm/
├── model.py          System state, predicates and action outcomes (Table 1)
├── cost.py           Action costs and placement-aware migration latency
├── planner.py        Policy synthesis, exhaustive verification and recovery bounds
├── orchestrator.py   Online dispatch and policy maintenance (Algorithm 1)
├── maintenance.py    Job scheduling in low-traffic windows
├── monitor.py        Node reports, resource availability and drift detection
└── deployment.py     Artifact selection and activation-time estimates
pddl/domain.pddl      Single-request FOND action schema
examples/quickstart.py
tests/test_core.py
docs/figs/            System and deployment diagrams
```

The Python planner builds its transition graph directly from `model.py`. The PDDL file describes the actions. Python handles the failure counter, migration pruning and policy ranking.

## Installation

Use **Python 3.10 or newer**. The algorithms, example and tests use only the Python standard library.

```bash
git clone https://github.com/pingfeng37/VLM-UAV.git
cd VLM-UAV
```

## Usage

Run the two-UAV example from the repository root.

```bash
python -m examples.quickstart
```

```text
Verified: True
Initial action: EXECUTE_LOCAL(tau,u1)
After node loss: MIGRATE_CODE(demo,bs,u2)
Standby transfer (MB): 2
```

Both UAVs have the weights. Only `u1` has the code. When `u1` fails, the policy selects a code transfer from the BS to `u2`. The example uses a 2 MB module to illustrate the calculation.

### Using the planner directly

The following example adds a second failure. If the transfer to `u2` fails, the policy sends the request to the BS.

```python
from reliable_vlm import CostModel, Domain, Facts, FondPlanner, Profile, State
from reliable_vlm.model import NODE_FAIL, TRANSFER_FAIL

profile = Profile(
    name="demo", code_mb=2, weights_mb=100, image_mb=0,
    bs_service_s=0.2, edge_service_s=1.0, edge_deployable=True,
)
profiles = {"demo": profile}
nodes = ("u1", "u2")
pairs = frozenset((node, "demo") for node in nodes)
facts = Facts(uavs=nodes, has_capacity=pairs, weights_loaded=pairs, bs_busy=True)
state = State("demo", code_loaded=frozenset({"u1"}))
domain = Domain(profiles, facts)
planner = FondPlanner(profiles, CostModel(), K=2)
policy = planner.synthesize(facts, state)

for k, outcome in enumerate((NODE_FAIL, TRANSFER_FAIL)):
    action = policy.lookup(state, k)
    print(action, "->", outcome)
    state = domain.apply(state, action, outcome)

print(policy.lookup(state, 2))
```

`synthesize` raises `NoCoverageError` if no policy covers the requested failure budget. For a verified policy, `policy.report.W_K` uses the design bounds and `policy.report.W_hat_K` uses stage-time estimates.

### Running the tests

```bash
python -m unittest discover -s tests -v
```

The tests cover two consecutive failures, BS unavailability, node capacity, artifact placement and overlapping maintenance windows.

### Connecting a runtime

The orchestrator accepts a `StateMonitor`, a `MaintenanceScheduler` and an `Executor`. Implement `execute`, `now` and `run_maintenance` on the executor to connect a runtime. Return an `Outcome` for each action and update the monitor with node reports.

## Selected results from the paper

The following measurements come from the physical testbed with two Jetson Nano UAVs and a ground BS. The repository provides the planning algorithms and deployment cost model. The hardware runtime and experiment scripts are outside this package.

### Collaborative inference and recovery (Table 3)

| Metric | Det. PDDL | DRL | FOND |
|---|---:|---:|---:|
| End-to-end latency P95 (ms) | 330 | 416 | **244** |
| Latency coefficient of variation | 0.36 | 0.40 | **0.28** |
| Recovery within 3 s, K = 1 | 97% | 97% | **100%** |
| Median recovery time, K = 1 (s) | 2.31 | 2.16 | **2.05** |
| Median cumulative recovery time, K = 2 (s) | 3.42 | 3.15 | **2.90** |
| Warm-start dispatch (ms) | 118 | 138 | **52** |

Under failure-free operation, FOND routed requests to the BS and matched the station-only P95 of 244 ms. Recovery time ends when the fallback runtime is ready. For K = 2, it sums the two recovery intervals.

### Recovery stages (Table 4)

| Stage | Mean time (ms) |
|---|---:|
| Failure detection | 108.8 |
| Policy lookup | < 0.1 |
| Code transfer (8.2 MB) | 1,207.2 |
| Runtime cold start | 733.8 |
| **Total** | **2,049.8** |

<p align="center">
  <img src="docs/figs/deployment.png" width="92%" alt="Separate preparation, placement and activation of Wasm code and GGUF weights">
</p>

### Artifact placement and recovery (Supplementary Table S5)

With the FOND planner held fixed, the median recovery time for K = 1 depends on what the standby node already stores.

| Deployment | Median time to runtime readiness |
|---|---:|
| Wasm, weights staged | 2.05 s |
| Wasm, code and weights staged | 0.84 s |
| Docker, image pre-pulled | 0.79 s |
| Docker, cold pull | 187.04 s |

### Drift-triggered maintenance (Table 4)

| Strategy | Detection (s) | Within service objective | Disruption (s) | Low-confidence outputs |
|---|---:|---:|---:|---:|
| No maintenance | — | 5% | 0.00 | 96% |
| Low-traffic window | 4.3 | 85% | 0.07 | 7% |
| Immediate update | 4.3 | 89% | 0.88 | 7% |

## Scope of the guarantees

Coverage depends on the modeled failure branches and accurate state observations (A1–A2). The recovery-time bound also requires each action to finish within its assigned time bound (A3). The 3 s budget applies to fallback runtime readiness. Completing the first inference also takes time for weight paging, queueing and model execution.

The guarantees exclude a BS crash, unmodeled failures, observation errors and the quality of the generated answers.
