"""Failure-free collaborative serving (Section 5.2, Table 2).

A small queueing model of the testbed: one BS GPU server and n UAV edge nodes,
each a FIFO single server. Requests of the three scenarios (LLaVA-1.5-7B,
SmolVLM-500M, Qwen2-VL-2B, equal shares) arrive as a Poisson process at
85 tasks/min. Service times are log-normal (CV 0.30) around the per-profile
measurements of Table S3: BS end-to-end latency 190 / 107 / 67 ms, edge warm
inference 27.4 / 12.6 s on the Nano CPU. Edge requests that would exceed the
60 s timeout T_max are dropped, and LLaVA-1.5-7B on a UAV runs out of memory.

Schedulers
  station_only  every task on the BS
  aerial_solo   every task on a UAV (round robin)
  sa_even       50/50 split between the tiers [b2]
  sa_opt        greedy by free capacity: an idle UAV when the BS is busy [b2]
  ours          the synthesized policy: lookup pi*(s, 0) with bs_busy set when
                the BS queue is saturated; +14-16 ms routing overhead on the
                deployable profiles (state report and policy lookup)
"""
import math
from typing import Dict

import numpy as np

from .. import params as pp
from ..model import EXECUTE_LOCAL, State
from ..planner import FondPlanner

SCHEDULERS = ("station_only", "aerial_solo", "sa_even", "sa_opt", "ours")
MIX = ("llava-1.5-7b", "smolvlm-500m", "qwen2-vl-2b")
BS_E2E_S = {"llava-1.5-7b": 0.190, "qwen2-vl-2b": 0.107, "smolvlm-500m": 0.067}
ROUTING_OVERHEAD_S = {"qwen2-vl-2b": 0.014, "smolvlm-500m": 0.016, "llava-1.5-7b": 0.0}
SERVICE_CV = 0.30
BS_SATURATION_WAIT_S = 1.0     # BS queue wait at which the monitor sets bs_busy


def _ln(rng, mean, cv=SERVICE_CV):
    s = math.sqrt(math.log(1 + cv * cv))
    return mean * rng.lognormal(-0.5 * s * s, s)


def _policies():
    """pi*(s0, 0) of every profile with the BS idle and with the BS saturated."""
    out = {}
    for busy in (False, True):
        facts = pp.facts(2, bs_busy=busy)
        planner = FondPlanner(pp.PROFILES, pp.cost_model(), 1, pp.OUTCOME_WEIGHTS)
        for m, p in pp.PROFILES.items():
            s0 = State(m, code_loaded=frozenset(pp.uav_names(2)) if p.edge_deployable else frozenset())
            out[(m, busy)] = planner.synthesize(facts, s0).lookup(s0, 0)
    return out


def simulate(scheduler: str, minutes: float = 10.0, rate_per_min: float = 85.0,
             n_uav: int = 2, seed: int = 0) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    policy = _policies() if scheduler == "ours" else None
    free = {"bs": 0.0, **{d: 0.0 for d in pp.uav_names(n_uav)}}
    t, horizon, rr, done, lat_ok, lat_deploy, oom, dropped = 0.0, minutes * 60, 0, 0, [], [], 0, 0
    while True:
        t += rng.exponential(60.0 / rate_per_min)
        if t > horizon:
            break
        m = MIX[rng.integers(3)]
        p = pp.PROFILES[m]
        bs_wait = max(0.0, free["bs"] - t)
        uavs = [d for d in free if d != "bs"]
        if scheduler == "station_only":
            node = "bs"
        elif scheduler == "aerial_solo":
            node, rr = uavs[rr % len(uavs)], rr + 1
        elif scheduler == "sa_even":
            node = "bs" if rng.random() < 0.5 else uavs[rng.integers(len(uavs))]
        elif scheduler == "sa_opt":
            idle = [d for d in uavs if free[d] <= t]
            node = idle[0] if (bs_wait > 0 and idle and p.edge_deployable) else "bs"
        else:
            a = policy[(m, bs_wait > BS_SATURATION_WAIT_S)]
            node = a.node if a.kind == EXECUTE_LOCAL else "bs"
        if node == "bs":
            svc = _ln(rng, BS_E2E_S[m])
            if scheduler == "ours":
                svc += ROUTING_OVERHEAD_S[m]
        else:
            if not p.edge_deployable:
                oom += 1                       # LLaVA-1.5-7B exceeds the Nano memory
                continue
            svc = _ln(rng, p.edge_service_s)
        start = max(t, free[node])
        if node != "bs" and start - t + svc > p.timeout_s:
            dropped += 1                       # exceeds T_max: dropped
            free[node] = max(free[node], t)   # the node stays busy with its queue
            continue
        free[node] = start + svc
        lat = start - t + svc
        done += 1
        lat_ok.append(lat)
        if p.edge_deployable:
            lat_deploy.append(lat)
    lat = np.array(lat_ok)
    dep = np.array(lat_deploy)
    return {
        "throughput": done / minutes,
        "p50_ms": 1e3 * float(np.percentile(lat, 50)) if len(lat) else float("nan"),
        "p95_ms": 1e3 * float(np.percentile(lat, 95)) if len(lat) else float("nan"),
        "cv": float(lat.std() / lat.mean()) if len(lat) else float("nan"),
        "p95_deployable_ms": 1e3 * float(np.percentile(dep, 95)) if len(dep) else float("nan"),
        "cv_deployable": float(dep.std() / dep.mean()) if len(dep) else float("nan"),
        "oom": oom, "dropped": dropped,
    }


def run(trials: int = 10, **kw) -> Dict[str, Dict[str, float]]:
    out = {}
    for s in SCHEDULERS:
        runs = [simulate(s, seed=1000 * i + 7, **kw) for i in range(trials)]
        out[s] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        out[s]["throughput_sd"] = float(np.std([r["throughput"] for r in runs]))
    return out
