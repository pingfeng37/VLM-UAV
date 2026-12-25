"""System monitor: aggregates node reports into the observable state (Eq. (1)).

The monitor keeps, per node, liveness, round-trip latency, residual capacity
and which artifacts are resident, and turns them into the Boolean fluents the
planner works on (Section 3.1, state discretization). It also keeps the window
of recent quality predicates Q_tau from which the drift indicator eta_t of
Algorithm 1 (line 31) is computed.
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, Set

from .model import BS, Facts, Profile, has_capacity, network_congested, quality_low


@dataclass
class NodeReport:
    node: str
    alpha: Dict[str, float]                       # residual capacity alpha_{d,r}
    weights: Set[str] = field(default_factory=set)  # profiles whose m_w is resident
    code: Set[str] = field(default_factory=set)     # profiles whose m_code is resident
    rtt_ms: float = 5.0
    alive: bool = True


class StateMonitor:
    def __init__(self, profiles: Dict[str, Profile], theta_conf: float,
                 theta_net_ms: float, window: int = 20):
        self.profiles = profiles
        self.theta_conf, self.theta_net_ms = theta_conf, theta_net_ms
        self.nodes: Dict[str, NodeReport] = {}
        self.bs_busy = False
        self.degraded: Set[tuple] = set()
        self.quality: Deque[int] = deque(maxlen=window)  # recent Q_tau (T_recent)
        self.edge_quality: Dict[str, Deque[int]] = {}    # recent Q_tau of edge tasks per profile

    # ------------------------------------------------------------ node reports
    def report(self, r: NodeReport) -> None:
        self.nodes[r.node] = r

    def mark_dead(self, node: str) -> None:
        self.nodes[node].alive = False

    def mark_congested(self, node: str) -> None:
        self.nodes[node].rtt_ms = float("inf")

    def place_code(self, node: str, profile: str) -> None:
        self.nodes[node].code.add(profile)

    # ------------------------------------------------------------ fluents
    def uavs(self):
        return tuple(sorted(d for d in self.nodes if d != BS))

    def dead(self) -> Set[str]:
        return {d for d, r in self.nodes.items() if not r.alive}

    def congested(self) -> Set[str]:
        return {d for d, r in self.nodes.items()
                if r.alive and network_congested(r.rtt_ms, self.theta_net_ms)}

    def code_resident(self, profile: str) -> Set[str]:
        return {d for d, r in self.nodes.items() if d != BS and profile in r.code}

    def facts(self) -> Facts:
        cap, weights = set(), set()
        for d, r in self.nodes.items():
            for m in r.weights:
                weights.add((d, m))
            if d == BS:
                continue
            for m, p in self.profiles.items():
                if p.edge_deployable and m in r.weights and has_capacity(r.alpha, dict(p.demand)):
                    cap.add((d, m))
        resident = frozenset() if self.bs_busy else frozenset(self.profiles)
        return Facts(uavs=self.uavs(), has_capacity=frozenset(cap),
                     weights_loaded=frozenset(weights), degraded=frozenset(self.degraded),
                     bs_busy=self.bs_busy, bs_resident=resident)

    # ------------------------------------------------------------ drift
    def record_quality(self, node: str, profile: str, phi: float) -> None:
        """Record Q_tau of a completed task (Eq. (2)) for eta_t and per profile."""
        q = int(quality_low(phi, self.theta_conf))
        self.quality.append(q)
        if node != BS:
            win = self.edge_quality.setdefault(profile, deque(maxlen=self.quality.maxlen))
            win.append(q)

    def drift_indicator(self) -> float:
        """eta_t = |T_recent|^-1 sum Q_tau (Algorithm 1, line 31)."""
        return sum(self.quality) / len(self.quality) if self.quality else 0.0

    def drifted_pairs(self, theta_refresh: float) -> Set[tuple]:
        """(d, m) pairs to flag as degraded: a compact profile whose edge tasks are
        flagged low-confidence above theta_refresh is the same model on every UAV
        node, so it is flagged on all of them."""
        out = set()
        for m, win in self.edge_quality.items():
            if win and sum(win) / len(win) > theta_refresh:
                out |= {(d, m) for d in self.uavs()}
        return out

    def reset_quality_window(self) -> None:
        self.quality.clear()
        self.edge_quality.clear()

    def degrade(self, pairs: Iterable[tuple]) -> None:
        self.degraded |= set(pairs)
