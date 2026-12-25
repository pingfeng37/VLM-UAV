"""System, state and FOND action model (Sections 3.1 and 3.2).

Implements
  * the observable state of Eq. (1), discretized into Boolean fluents,
  * the quality predicate of Eq. (2) and the congestion predicate N_d,
  * profile_ready of Eq. (4),
  * the four non-deterministic actions of Table 1 with their ``oneof`` effects.

A planning state of the paper is split in two parts:

* :class:`Facts` holds the fluents that the monitor refreshes between
  syntheses and that are frozen during one synthesis (capacity, weight
  placement, BS load, degraded node/profile pairs).
* :class:`State` holds the fluents that change inside one recovery episode
  (node death, congestion, BS exhaustion, code placement, task status). Each
  episode is anchored on one pending task of one profile.
"""
from dataclasses import dataclass, replace
from typing import Dict, FrozenSet, List, NamedTuple, Optional, Tuple

BS = "bs"  # identifier of the ground base station d_bs

# --------------------------------------------------------------------------
# Actions (Table 1)
# --------------------------------------------------------------------------
EXECUTE_LOCAL = "EXECUTE_LOCAL"      # EXECUTE_LOCAL(tau, d)
OFFLOAD_STATION = "OFFLOAD_STATION"  # OFFLOAD_STATION(tau)
BS_PROCESS = "BS_PROCESS"            # BS_PROCESS(tau)
MIGRATE_CODE = "MIGRATE_CODE"        # MIGRATE_CODE(m, d_s, d_t)

# Outcome labels of the oneof effects. Failure branches (F) realize F1-F3.
DONE_HIGH = "done_high"          # <task_completed, not perception_low>
DONE_LOW = "done_low"            # <task_completed, perception_low>
NODE_FAIL = "node_fail"          # <dead(d)>                       F (F1 / F2)
BS_DONE = "bs_done"              # <task_completed>
BS_QUEUED = "bs_queued"          # <task_queued(tau, d_bs)>
BS_REJECT = "bs_reject"          # <bs_exhausted>                  F (F3)
BS_PROCESSED = "bs_processed"    # BS_PROCESS, deterministic
CODE_READY = "code_ready"        # <code_loaded(d_t), profile_ready(d_t)>
TRANSFER_FAIL = "transfer_fail"  # <network_congested(d_t)>        F (F1 during transfer)

FAILURE_LABELS = frozenset({NODE_FAIL, BS_REJECT, TRANSFER_FAIL})


class Action(NamedTuple):
    kind: str
    profile: str
    node: Optional[str] = None    # d for EXECUTE_LOCAL, d_t for MIGRATE_CODE
    source: Optional[str] = None  # d_s for MIGRATE_CODE

    def __str__(self) -> str:
        if self.kind == EXECUTE_LOCAL:
            return "EXECUTE_LOCAL(tau,%s)" % self.node
        if self.kind == MIGRATE_CODE:
            return "MIGRATE_CODE(%s,%s,%s)" % (self.profile, self.source, self.node)
        return "%s(tau)" % self.kind


# --------------------------------------------------------------------------
# Profiles, facts and episode state
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Profile:
    """A VLM profile m = (m_code, m_w) (Section 4.2)."""
    name: str
    code_mb: float                      # size(m_code): AOT-compiled Wasm module
    weights_mb: float                   # size(m_w): GGUF LM + vision projector
    image_mb: float                     # container image of the same profile (Docker baseline)
    bs_service_s: float                 # BS service time (GPU)
    edge_service_s: Optional[float]     # warm edge service time (None if BS-only)
    edge_deployable: bool               # fits a UAV node (decided at preparation)
    timeout_s: float = 60.0             # per-profile inference timeout T_max
    demand: Tuple[Tuple[str, float], ...] = ()  # omega_{m,r}, r in {cpu, mem_mb, kv_mb}


@dataclass(frozen=True)
class Facts:
    """Fluents frozen during one synthesis (Section 3.1, state discretization)."""
    uavs: Tuple[str, ...]
    has_capacity: FrozenSet[Tuple[str, str]]     # (d, m): AND_r alpha_{d,r} >= omega_{m,r}
    weights_loaded: FrozenSet[Tuple[str, str]]   # (d, m): weight tier resident on d
    degraded: FrozenSet[Tuple[str, str]] = frozenset()  # (d, m) flagged by the drift monitor
    bs_busy: bool = False                        # BS queue occupied
    bs_resident: FrozenSet[str] = frozenset()    # profiles with a running instance on the BS


@dataclass(frozen=True)
class State:
    """Episode-level fluents of the planning state, anchored on one pending task."""
    profile: str
    dead: FrozenSet[str] = frozenset()
    congested: FrozenSet[str] = frozenset()      # may contain BS
    bs_exhausted: bool = False
    code_loaded: FrozenSet[str] = frozenset()    # UAV nodes holding m_code (the BS always does)
    queued: bool = False
    completed: bool = False
    low: bool = False                            # perception_low(tau)

    def is_goal(self) -> bool:
        return self.completed


class Branch(NamedTuple):
    label: str
    state: State
    failure: bool


# --------------------------------------------------------------------------
# Predicates
# --------------------------------------------------------------------------
def quality_low(phi: float, theta_conf: float) -> bool:
    """Eq. (2): Q_tau = 1[phi_tau < theta_conf]."""
    return phi < theta_conf


def network_congested(rtt_ms: float, theta_net_ms: float) -> bool:
    """N_d = 1[l_d > theta_net]."""
    return rtt_ms > theta_net_ms


def residual_capacity(capacity: Dict[str, float],
                      active_demands: List[Dict[str, float]]) -> Dict[str, float]:
    """alpha_{d,r} = C_{d,r} - sum_{tau in T_act(d)} omega_{tau,r}."""
    alpha = dict(capacity)
    for dem in active_demands:
        for r, w in dem.items():
            alpha[r] = alpha.get(r, 0.0) - w
    return alpha


def has_capacity(alpha: Dict[str, float], demand: Dict[str, float]) -> bool:
    """has_capacity(d, m) = AND_r alpha_{d,r} >= omega_{m,r}."""
    return all(alpha.get(r, 0.0) >= w for r, w in demand.items())


def profile_ready(facts: Facts, s: State, d: str) -> bool:
    """Eq. (4): code_loaded(d, m) AND weights_loaded(d, m)."""
    code = d == BS or d in s.code_loaded
    return code and (d, s.profile) in facts.weights_loaded


# --------------------------------------------------------------------------
# Domain: preconditions and oneof effects of Table 1
# --------------------------------------------------------------------------
class Domain:
    def __init__(self, profiles: Dict[str, Profile], facts: Facts):
        self.profiles = profiles
        self.facts = facts

    def applicable(self, s: State) -> List[Action]:
        if s.completed or (s.queued and (BS in s.dead or BS in s.congested)):
            return []
        m, f = s.profile, self.facts
        if s.queued:
            # the queuing branch of OFFLOAD_STATION is completed by BS_PROCESS
            return [Action(BS_PROCESS, m)]
        acts: List[Action] = []
        for d in f.uavs:
            if ((d, m) in f.has_capacity and profile_ready(f, s, d)
                    and d not in s.dead and d not in s.congested):
                acts.append(Action(EXECUTE_LOCAL, m, d))
        # MIGRATE_CODE(m, d_s, d_t): code_loaded(d_s, m), weights_loaded(d_t, m),
        # not network_congested(d_t), not dead(d_t). The source is grounded to the
        # BS (Algorithm 1, line 10), which always holds the code module.
        # Grounding restriction (Supplementary S1, dominance pruning): the module
        # is sent only when no live node can execute the task locally, and only
        # to targets that do not hold it yet.
        bs_online = BS not in s.dead and BS not in s.congested
        if not acts and bs_online:
            for d in f.uavs:
                if ((d, m) in f.has_capacity and (d, m) in f.weights_loaded
                        and d not in s.code_loaded
                        and d not in s.congested and d not in s.dead):
                    acts.append(Action(MIGRATE_CODE, m, d, BS))
        if bs_online and not (s.bs_exhausted and self.profiles[m].edge_deployable):
            acts.append(Action(OFFLOAD_STATION, m))
        return acts

    def branches(self, s: State, a: Action) -> List[Branch]:
        if a.kind == EXECUTE_LOCAL:
            d = a.node
            return [
                Branch(DONE_HIGH, replace(s, completed=True, low=False), False),
                Branch(DONE_LOW, replace(s, completed=True, low=True), False),
                Branch(NODE_FAIL, replace(s, dead=s.dead | {d}), True),
            ]
        if a.kind == OFFLOAD_STATION:
            # Refusing inference does not disconnect the artifact server.
            rej = replace(s, bs_exhausted=True)
            return [
                Branch(BS_DONE, replace(s, completed=True, low=False), False),
                Branch(BS_QUEUED, replace(s, queued=True), False),
                Branch(BS_REJECT, rej, True),
            ]
        if a.kind == BS_PROCESS:
            return [Branch(BS_PROCESSED, replace(s, queued=False, completed=True), False)]
        if a.kind == MIGRATE_CODE:
            d = a.node
            return [
                Branch(CODE_READY, replace(s, code_loaded=s.code_loaded | {d}), False),
                Branch(TRANSFER_FAIL, replace(s, congested=s.congested | {d}), True),
            ]
        raise ValueError("unknown action %r" % (a,))

    def apply(self, s: State, a: Action, label: str) -> State:
        for b in self.branches(s, a):
            if b.label == label:
                return b.state
        raise ValueError("outcome %s is not a branch of %s" % (label, a))
