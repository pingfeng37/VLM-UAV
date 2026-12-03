"""Simulated execution layer for Algorithm 1.

:class:`SimExecutor` stands in for the UAV nodes and the BS behind the
:class:`~reliable_vlm.orchestrator.Executor` interface. It runs each action of
Table 1, samples which ``oneof`` branch materializes, keeps a simulated clock,
and writes the effect back into the :class:`StateMonitor` (node lost, link
congested, code module placed), as the real node reports would.

Two kinds of non-determinism can be configured:

* ``inject``  scripted failures, ``{(action kind, node): [label, ...]}``; the
              next matching action takes the listed branch (fault injection, A1);
* ``phi``     a function ``phi(node, profile, t) -> confidence`` of the served
              inference, used to inject confidence drift (A2).

Without injections every action succeeds. Arrivals advance the clock by a
fixed or Poisson inter-arrival time; serving capacity is not modelled here
(see ``sim/serving.py`` for the queueing model).
"""
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .. import params as pp
from ..maintenance import Schedule
from ..model import (BS, BS_DONE, BS_PROCESSED, BS_QUEUED, BS_REJECT, BS_PROCESS, CODE_READY,
                     DONE_HIGH, DONE_LOW, EXECUTE_LOCAL, MIGRATE_CODE, NODE_FAIL,
                     OFFLOAD_STATION, TRANSFER_FAIL, Action)
from ..monitor import StateMonitor
from ..orchestrator import Outcome, Task
from .channel import sample_code_transfer, sample_cold_start, sample_detection

PhiFn = Callable[[str, str, float], float]


class SimExecutor:
    def __init__(self, monitor: StateMonitor, rng: np.random.Generator,
                 inject: Optional[Dict[Tuple[str, Optional[str]], List[str]]] = None,
                 phi: Optional[PhiFn] = None, arrival_s: float = 60.0 / 85.0,
                 interarrival: Optional[Callable[[np.random.Generator, float], float]] = None,
                 link_mbps: float = pp.LINK_MBPS):
        """``interarrival(rng, t)`` returns the gap to the next request; by default
        requests arrive every ``arrival_s`` seconds (85 tasks/min)."""
        self.monitor, self.rng = monitor, rng
        self.inject = {k: list(v) for k, v in (inject or {}).items()}
        self.phi = phi or (lambda node, profile, t: 0.9)
        self.interarrival = interarrival or (lambda rng, t: arrival_s)
        self.link_mbps = link_mbps
        self.t = 0.0
        self.log: List[dict] = []           # one entry per executed action
        self.maintenance: List[Schedule] = []
        self.jobs: List[Tuple[float, float]] = []   # (start, end) of placed maintenance jobs

    def now(self) -> float:
        return self.t

    # ------------------------------------------------------------------ actions
    def _forced(self, a: Action) -> Optional[str]:
        for key in ((a.kind, a.node), (a.kind, None)):
            q = self.inject.get(key)
            if q:
                return q.pop(0)
        return None

    def _confidence(self, node: str, profile: str) -> Tuple[str, float]:
        phi = float(np.clip(self.phi(node, profile, self.t), 0.0, 1.0))
        return (DONE_LOW if phi < self.monitor.theta_conf else DONE_HIGH), phi

    def execute(self, a: Action, task: Task) -> Outcome:
        label = self._forced(a)
        elapsed, phi, node = 0.0, None, BS
        if a.kind == EXECUTE_LOCAL:
            node = a.node
            if label == NODE_FAIL:
                elapsed = sample_detection(self.rng)
                self.monitor.mark_dead(node)
            else:
                label, phi = self._confidence(node, task.profile)
                elapsed = pp.PROFILES[task.profile].edge_service_s or 0.0
        elif a.kind == MIGRATE_CODE:
            node = a.node
            transfer = sample_code_transfer(self.rng, self.link_mbps)
            if label == TRANSFER_FAIL:
                elapsed = self.rng.uniform(0, 1) * transfer + sample_detection(self.rng)
                self.monitor.mark_congested(node)
            else:
                label = CODE_READY
                elapsed = transfer + sample_cold_start(self.rng)
                self.monitor.place_code(node, task.profile)
        elif a.kind == OFFLOAD_STATION:
            if label == BS_REJECT:
                elapsed = sample_detection(self.rng)
            elif label == BS_QUEUED:
                elapsed = 0.0
            else:
                label = BS_DONE
                phi = float(np.clip(self.phi(BS, task.profile, self.t), 0.0, 1.0))
                elapsed = pp.PROFILES[task.profile].bs_service_s
        elif a.kind == BS_PROCESS:
            label = BS_PROCESSED
            phi = float(np.clip(self.phi(BS, task.profile, self.t), 0.0, 1.0))
            elapsed = pp.PROFILES[task.profile].bs_service_s
        else:
            raise ValueError(a)
        # a task arriving while a maintenance job runs waits for it (Eq. (9))
        wait = 0.0
        if a.kind in (EXECUTE_LOCAL, OFFLOAD_STATION):
            wait = max([e - self.t for s0, e in self.jobs if s0 <= self.t < e] or [0.0])
        self.log.append({"t": self.t, "task": task.task_id, "profile": task.profile,
                         "action": str(a), "kind": a.kind, "node": node, "label": label,
                         "phi": phi, "elapsed_s": elapsed, "maint_wait_s": wait})
        if label in (DONE_HIGH, DONE_LOW, BS_DONE, BS_PROCESSED):
            self.t += self.interarrival(self.rng, self.t)   # next request arrives
        return Outcome(label=label, phi=phi, node=node, elapsed_s=elapsed)

    # --------------------------------------------------------------- maintenance
    def run_maintenance(self, schedule: Schedule) -> None:
        self.maintenance.append(schedule)
        for j in schedule.domain():
            self.jobs.append((schedule.start[j], schedule.end(j)))
