"""One recovery episode under the failure protocol of Section 5.1.

Protocol (Sec. 5.1, Supplementary S2). A UAV node d1 that holds the profile is
serving an inference while the BS is in a GPU burst, so the edge tier carries
service. d1 fails (F1/F2). For K = 2, the node targeted by the method's own
recovery action fails again after its fallback runtime is ready and before its
first post-failure task completes; the gap Delta between the two is not part of
the recovery time. Recovery requests enter the BS queue first (recovery-
admission contract), and the BS is never removed. Recovery time runs from the
first failure to a ready fallback runtime; for K = 2 it is the sum of the two
activation intervals.

Planners
  fond      the synthesized K-bounded-recovery policy, walked by O(1) lookups;
  det_pddl  staging-aware deterministic replanning, 0.22 s cycle before every activation;
  drl       DRL proxy: BS-first prior 0.3, otherwise a uniform edge node, 150 ms forward pass;
  sa_opt    greedy by free capacity (BS busy -> an idle UAV), 200 ms capacity poll.
``staging_aware=True`` filters the candidates of drl / sa_opt to staged-alive
nodes (the -SA variants of Table 9). A staging-blind choice of an unstaged node
pays the code transfer and a failed runtime start before the planner notices
the missing weights and decides again.

Substrates change only the cost of a fallback activation (the policy is the same):
  wasm_two_tier   code transfer + WasmEdge cold start (Case 2 of Eq. (5)),
  wasm_staged     cold start only (Case 1),
  docker_prepulled  docker run of a pre-pulled image,
  docker_cold     image pull + docker load + docker run.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

from .. import params as pp
from ..deployment import DOCKER_LOAD, DOCKER_START
from ..model import (BS, CODE_READY, EXECUTE_LOCAL, MIGRATE_CODE, NODE_FAIL,
                     OFFLOAD_STATION, TRANSFER_FAIL, Domain, State)
from ..planner import FondPlanner, NoCoverageError, Policy
from .channel import (COLD_START_FAIL_P, TRANSFER_FAIL_P, channel_mbps, sample_cold_start,
                      sample_code_transfer, sample_detection, sample_transfer)

PLANNERS = ("fond", "det_pddl", "drl", "sa_opt")
ABORT_S = 180.0
EDGE_PROFILES = tuple(m for m, p in pp.PROFILES.items() if p.edge_deployable)

# decision latency before each activation (Table S1, Table S2)
DET_PDDL_REPLAN_S = {2: 0.219, 5: 0.221, 10: 0.220, 20: 0.226}
DRL_FORWARD_S = 0.150
DRL_BS_PRIOR = 0.30
SA_OPT_POLL_S = 0.200
FOND_LOOKUP_S = 0.0001


@dataclass
class Episode:
    recovery_s: float                     # first failure -> ready runtime (sum of intervals)
    route: List[str] = field(default_factory=list)   # recovery targets in order
    failures: int = 1
    resyntheses: int = 0                  # (K+1)-th failures handled outside the guarantee
    activations: List[float] = field(default_factory=list)

    @property
    def aborted(self) -> bool:
        return self.recovery_s > ABORT_S


def success(ep: Episode, K: int, budget_s: float = pp.ACTIVATION_BUDGET_S) -> bool:
    """Runtime ready within K x 3 s (pooled budget, Sec. 5.1)."""
    return ep.recovery_s <= K * budget_s


# --------------------------------------------------------------------------
# activation cost of one fallback on a substrate
# --------------------------------------------------------------------------
def activation_s(rng: np.random.Generator, substrate: str, profile: str, mbps: float) -> float:
    if substrate == "wasm_two_tier":
        t = sample_code_transfer(rng, mbps) + sample_cold_start(rng)
    elif substrate == "wasm_staged":
        t = sample_cold_start(rng)
    elif substrate == "docker_prepulled":
        t = DOCKER_START[profile] * rng.lognormal(0.0, 0.05)
    elif substrate == "docker_cold":
        t = (sample_transfer(rng, pp.PROFILES[profile].image_mb, mbps)
             + DOCKER_LOAD[profile] + DOCKER_START[profile])
    else:
        raise ValueError(substrate)
    if rng.random() < COLD_START_FAIL_P:            # runtime start fails once, retried
        t += sample_cold_start(rng)
    return t


def bs_activation_s(rng: np.random.Generator) -> float:
    """The BS holds the code module and maps the resident weights (no transfer)."""
    return sample_cold_start(rng)


# --------------------------------------------------------------------------
# FOND: walk the synthesized policy table
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def fond_policy(profile: str, n: int, K: int, staged: Tuple[str, ...],
                partition: bool = False) -> Policy:
    facts = pp.facts(n, staged=staged, bs_busy=True)
    s0 = State(profile, code_loaded=frozenset({"d1"}),
               congested=frozenset({BS}) if partition else frozenset())
    return FondPlanner(pp.PROFILES, pp.cost_model(), K, pp.OUTCOME_WEIGHTS).synthesize(facts, s0)


def fond_episode(rng, n: int, K: int, staged, substrate: str, profile: str,
                 partition: bool = False, mbps: Optional[float] = None) -> Episode:
    mbps = channel_mbps(n) if mbps is None else mbps
    pol = fond_policy(profile, n, K, tuple(staged), partition)
    dom = Domain(pp.PROFILES, pol.facts)
    planner = FondPlanner(pp.PROFILES, pp.cost_model(), K, pp.OUTCOME_WEIGHTS)

    s, k = pol.s0, 0
    a = pol.lookup(s, k)
    assert a is not None and a.kind == EXECUTE_LOCAL and a.node == "d1", a
    s, k = dom.apply(s, a, NODE_FAIL), 1               # first failure, on d1
    ep = Episode(sample_detection(rng))
    interval = 0.0
    while True:
        a = pol.lookup(s, k)
        ep.recovery_s += FOND_LOOKUP_S
        if a is None:
            raise RuntimeError("state outside the policy table")
        if a.kind == MIGRATE_CODE:
            if rng.random() < TRANSFER_FAIL_P:         # link drops during the transfer
                ep.recovery_s += rng.uniform(0, 1) * sample_code_transfer(rng, mbps) \
                    + sample_detection(rng)
                s = dom.apply(s, a, TRANSFER_FAIL)
                k, ep.failures = k + 1, ep.failures + 1
                if k > K:                              # (K+1)-th failure: re-synthesize online
                    ep.resyntheses += 1
                    try:
                        new = planner.synthesize(pol.facts, s)
                        ep.recovery_s += new.synthesis_s
                        pol, k = new, 0
                        dom = Domain(pp.PROFILES, pol.facts)
                    except NoCoverageError:
                        # outside every guarantee: serve on the BS (Sec. 4.3)
                        if partition:
                            ep.recovery_s = float("inf")
                            return ep
                        interval = bs_activation_s(rng)
                        ep.recovery_s += interval
                        ep.activations.append(interval)
                        ep.route.append(BS)
                        return ep
                continue
            interval = activation_s(rng, substrate, profile, mbps)
            ep.recovery_s += interval
            ep.activations.append(interval)
            ep.route.append(a.node)
            s = dom.apply(s, a, CODE_READY)
        elif a.kind == EXECUTE_LOCAL:
            # the fallback runtime on a.node is ready; for K = 2 it fails again
            if ep.failures < K:
                s = dom.apply(s, a, NODE_FAIL)
                k, ep.failures = k + 1, ep.failures + 1
                ep.recovery_s += sample_detection(rng)
                continue
            return ep
        elif a.kind == OFFLOAD_STATION:
            # recovery-admission contract: queued ahead of normal traffic, served
            interval = bs_activation_s(rng)
            ep.recovery_s += interval
            ep.activations.append(interval)
            ep.route.append(BS)
            return ep          # the BS does not fail, so a second failure is vacuous
        else:
            return ep


# --------------------------------------------------------------------------
# reactive baselines
# --------------------------------------------------------------------------
def decision_s(planner: str, n: int) -> float:
    if planner == "det_pddl":
        return DET_PDDL_REPLAN_S.get(n, 0.226)
    if planner == "drl":
        return DRL_FORWARD_S
    if planner == "sa_opt":
        return SA_OPT_POLL_S
    raise ValueError(planner)


def reactive_episode(rng, planner: str, n: int, K: int, staged, substrate: str,
                     profile: str, staging_aware: bool = False, partition: bool = False,
                     mbps: Optional[float] = None) -> Episode:
    mbps = channel_mbps(n) if mbps is None else mbps
    staged = set(staged)
    aware = staging_aware or planner == "det_pddl"
    uavs = pp.uav_names(n)
    dead, excluded = {"d1"}, set()
    ep = Episode(sample_detection(rng))
    while True:
        ep.recovery_s += decision_s(planner, n)
        cand = [d for d in uavs if d not in dead and d not in excluded]
        if aware:
            cand = [d for d in cand if d in staged]
        bs_ok = not partition
        if planner == "drl" and bs_ok and rng.random() < DRL_BS_PRIOR:
            target = BS
        elif cand:
            target = cand[0] if planner == "det_pddl" else cand[rng.integers(len(cand))]
        elif bs_ok:
            target = BS
        else:
            ep.recovery_s = float("inf")                # nowhere to go: mission abort
            return ep
        if target == BS:
            interval = bs_activation_s(rng)
            ep.recovery_s += interval
            ep.activations.append(interval)
            ep.route.append(BS)
            return ep
        if target not in staged:
            # staging-blind: code is sent, the runtime finds no weights, decide again
            ep.recovery_s += sample_code_transfer(rng, mbps) + sample_cold_start(rng) \
                + sample_detection(rng)
            excluded.add(target)
            continue
        if rng.random() < TRANSFER_FAIL_P:
            ep.recovery_s += rng.uniform(0, 1) * sample_code_transfer(rng, mbps) \
                + sample_detection(rng)
            excluded.add(target)
            ep.failures += 1
            continue
        interval = activation_s(rng, substrate, profile, mbps)
        ep.recovery_s += interval
        ep.activations.append(interval)
        ep.route.append(target)
        if ep.failures < K:                              # second failure hits the recovery node
            dead.add(target)
            ep.failures += 1
            ep.recovery_s += sample_detection(rng)
            continue
        return ep


# --------------------------------------------------------------------------
# batch runner
# --------------------------------------------------------------------------
def run_cell(planner: str, n: int, K: int, trials: int = 30, seed: int = 0,
             substrate: str = "wasm_two_tier", staging_aware: bool = False,
             staged_fraction: Optional[float] = None, partition: bool = False,
             mbps: Optional[float] = None) -> List[Episode]:
    """``trials`` episodes of one (planner, n, K, substrate) cell with a fixed seed.
    The interrupted profile alternates between the two edge profiles."""
    rng = np.random.default_rng(seed)
    staged = pp.staged_nodes(n, staged_fraction)
    out = []
    for i in range(trials):
        profile = EDGE_PROFILES[i % len(EDGE_PROFILES)]
        if planner == "fond":
            ep = fond_episode(rng, n, K, staged, substrate, profile, partition, mbps)
        else:
            ep = reactive_episode(rng, planner, n, K, staged, substrate, profile,
                                  staging_aware, partition, mbps)
        out.append(ep)
    return out


def summarize(eps: List[Episode], K: int) -> Dict[str, float]:
    t = np.array([e.recovery_s for e in eps])
    srt = np.sort(t)
    fin = t[np.isfinite(t)]           # an abort (nowhere to recover) has no recovery time
    return {
        "mean": float(fin.mean()) if len(fin) else float("inf"),
        "sd": float(fin.std(ddof=1)) if len(fin) > 1 else 0.0,
        "median": float(np.median(t)),
        "q1": float(np.percentile(t, 25)), "q3": float(np.percentile(t, 75)),
        "p95": float(srt[-2]) if len(srt) >= 2 else float(srt[-1]),  # 2nd-largest of 30
        "success": float(np.mean([success(e, K) for e in eps])),
        "abort": float(np.mean([e.aborted for e in eps])),
        "resyntheses": int(sum(e.resyntheses for e in eps)),
    }


__all__ = ["PLANNERS", "Episode", "run_cell", "summarize", "success", "fond_policy",
           "NoCoverageError"]
