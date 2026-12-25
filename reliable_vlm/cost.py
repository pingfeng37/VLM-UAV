"""Failure-aware action cost and operator time bounds (Section 3.2, Proposition 1).

* :func:`migrate_latency` is the placement-aware migration latency of Eq. (5).
* :meth:`CostModel.action_cost` is C(s, a) = lambda_L * L(s, a) + lambda_C * C_station(s, a)
  of Eq. (3), evaluated per outcome branch so that the planner can weight it by
  the observed outcome frequency (Section 4.1).
* :meth:`CostModel.recovery_time` is the per-edge time c_bar used by the
  recovery-time bound of Eq. (8). It is priced either at the design values of
  assumption A3 (the 3 s activation budget per fallback activation, giving W_K)
  or at the measured stage means (giving W_hat_K).
"""
from dataclasses import dataclass, field
from typing import Dict, Optional

from .model import (BS, BS_DONE, BS_PROCESS, BS_REJECT, EXECUTE_LOCAL, MIGRATE_CODE,
                    NODE_FAIL, OFFLOAD_STATION, TRANSFER_FAIL, Action, Facts,
                    Profile, State)

PROHIBITIVE = 1.0e6  # local-execution cost of non-placed / oversized / degraded profiles


def transfer_time(size_mb: float, link_mbps: float) -> float:
    """size / B_net(d) in seconds (sizes in MB, rates in Mbit/s)."""
    return size_mb * 8.0 / link_mbps


def migrate_latency(p: Profile, code_loaded: bool, weights_loaded: bool,
                    link_mbps: float) -> float:
    """Eq. (5): migration latency depending on what is resident on node d."""
    if code_loaded and weights_loaded:
        return 0.0                                                   # Case 1
    if weights_loaded:
        return transfer_time(p.code_mb, link_mbps)                   # Case 2
    return transfer_time(p.code_mb + p.weights_mb, link_mbps)        # Case 3


@dataclass
class StageTimes:
    """Stage means of one recovery operator, in seconds (Table 4, A3 stages)."""
    detection_s: float = 0.1088          # failure detection by the health probe
    cold_start_s: float = 0.7338         # WasmEdge init + mmap of the resident m_w
    transfer_s: Optional[float] = None   # measured m_code transfer; None -> size / B_net(d)


@dataclass
class CostModel:
    stages: StageTimes = field(default_factory=StageTimes)
    default_link_mbps: float = 55.0                            # B_net(d) of nodes not in link_mbps
    link_mbps: Dict[str, float] = field(default_factory=dict)  # per-node B_net(d) from the monitor
    lambda_l: float = 1.0
    lambda_c: float = 0.3
    uplink_mb: float = 0.2               # D_ul(tau): one camera frame
    downlink_mb: float = 0.01            # D_dl(tau): generated text
    bs_queue_wait_s: float = 30.0        # expected wait of a request while the BS queue is occupied
    station_cost: float = 1.0            # C_station of one offloaded task (idle BS)
    station_cost_exhausted: float = 10.0  # C_station while the BS is exhausted
    activation_budget_s: float = 3.0     # design value c_bar of one fallback activation (A3)

    # ------------------------------------------------------------------ helpers
    def link(self, d: str) -> float:
        return self.link_mbps.get(d, self.default_link_mbps)

    def code_transfer(self, p: Profile, d: str) -> float:
        if self.stages.transfer_s is not None:
            return self.stages.transfer_s
        return transfer_time(p.code_mb, self.link(d))

    def migrate_time(self, facts: Facts, p: Profile, s: State, d: str) -> float:
        """Applicable case of Eq. (5) for target d plus runtime cold start."""
        code = d in s.code_loaded
        weights = (d, p.name) in facts.weights_loaded
        if code and weights:
            return 0.0
        move = (self.code_transfer(p, d) if weights
                else migrate_latency(p, False, False, self.link(d)))
        return move + self.stages.cold_start_s

    def comm(self, d: str) -> float:
        """(D_ul + D_dl) / R_d."""
        return transfer_time(self.uplink_mb + self.downlink_mb, self.link(d))

    def bs_activation(self, facts: Facts, p: Profile) -> float:
        """Starting a BS instance maps resident weights; nothing is transferred."""
        return 0.0 if p.name in facts.bs_resident else self.stages.cold_start_s

    # ---------------------------------------------------------- Eq. (3) per branch
    def action_cost(self, facts: Facts, p: Profile, s: State, k: int,
                    a: Action, label: str) -> float:
        """C(s, a) restricted to outcome ``label``.

        Within a recovery episode (k >= 1) the latency term counts the time to
        restore service and excludes the service time of the restored inference.
        """
        recovering = k >= 1
        det = self.stages.detection_s
        if a.kind == EXECUTE_LOCAL:
            d = a.node
            if (p.edge_service_s is None or not p.edge_deployable
                    or (d, p.name) not in facts.weights_loaded
                    or (d, p.name) in facts.degraded):
                return PROHIBITIVE
            if label == NODE_FAIL:
                lat = det
            else:
                lat = 0.0 if recovering else p.edge_service_s
            return self.lambda_l * lat
        if a.kind == MIGRATE_CODE:
            lat = self.migrate_time(facts, p, s, a.node)
            if label == TRANSFER_FAIL:
                lat += det
            if (a.node, p.name) in facts.degraded:
                lat += PROHIBITIVE
            return self.lambda_l * lat
        if a.kind == OFFLOAD_STATION:
            exhausted = s.bs_exhausted or facts.bs_busy
            station = self.station_cost_exhausted if exhausted else self.station_cost
            if label == BS_REJECT:
                return self.lambda_l * det + self.lambda_c * station
            lat = self.comm(BS) + self.bs_activation(facts, p)
            if exhausted and not recovering:
                # recovery requests enter the BS queue first (recovery-admission
                # contract, Sec. 5.1); normal traffic waits behind the queue
                lat += self.bs_queue_wait_s
            if (BS, p.name) in facts.degraded:
                lat += PROHIBITIVE
            if not recovering and label == BS_DONE:
                lat += p.bs_service_s
            return self.lambda_l * lat + self.lambda_c * station
        if a.kind == BS_PROCESS:
            return 0.0 if recovering else self.lambda_l * p.bs_service_s
        raise ValueError(a)

    # ------------------------------------------------ c_bar for Eq. (8) (Prop. 1)
    def recovery_time(self, facts: Facts, p: Profile, s: State, a: Action,
                      label: str, design: bool) -> float:
        """Time charged to one edge of G_pi after the first failure of an episode.

        ``design=True`` prices every fallback activation (MIGRATE_CODE or
        OFFLOAD_STATION, success or failure) at the activation budget, which
        already includes failure detection (A3), so that W_K = K x 3 s.
        ``design=False`` uses the measured stage means: detection, Case 2 of
        Eq. (5) and runtime cold start. The service time of the restored
        inference is excluded in both modes.
        """
        det = self.stages.detection_s
        if a.kind in (MIGRATE_CODE, OFFLOAD_STATION):
            if design:
                return self.activation_budget_s
            if a.kind == MIGRATE_CODE:
                t = self.migrate_time(facts, p, s, a.node)
                return t + det if label == TRANSFER_FAIL else t
            if label == BS_REJECT:
                return det
            return self.bs_activation(facts, p)
        if a.kind == EXECUTE_LOCAL:
            if label == NODE_FAIL and not design:
                return det
            return 0.0
        return 0.0  # BS_PROCESS

    def detection_time(self, design: bool) -> float:
        """Contribution of the first failing action (its detection only)."""
        return 0.0 if design else self.stages.detection_s
