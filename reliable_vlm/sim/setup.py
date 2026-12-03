"""Build a simulated two-UAV testbed and an Algorithm 1 orchestrator on it."""
from typing import Optional

import numpy as np

from .. import params as pp
from ..maintenance import MaintenanceScheduler
from ..model import BS
from ..monitor import NodeReport, StateMonitor
from ..orchestrator import Orchestrator
from ..planner import FondPlanner
from .executor import SimExecutor


def testbed_monitor(n: int = 2, bs_busy: bool = False, code_on=("d1",)) -> StateMonitor:
    """Monitor of a fleet with the edge weights pre-staged (Sec. 4.2, placement)
    and the code module resident on ``code_on``."""
    mon = StateMonitor(pp.PROFILES, pp.THETA_CONF, pp.THETA_NET_MS, pp.RECENT_WINDOW)
    edge = {m for m, p in pp.PROFILES.items() if p.edge_deployable}
    staged = set(pp.staged_nodes(n))
    for d in pp.uav_names(n):
        mon.report(NodeReport(d, dict(pp.UAV_CAPACITY),
                              weights=set(edge) if d in staged else set(),
                              code=set(edge) if d in code_on else set()))
    mon.report(NodeReport(BS, {"mem_mb": 1e9, "kv_mb": 1e9}, weights=set(pp.PROFILES)))
    mon.bs_busy = bs_busy
    return mon


def build(K: int = 1, n: int = 2, bs_busy: bool = False, seed: int = 0,
          inject=None, phi=None, window_provider=None,
          job_duration_s: float = 0.0, executor: Optional[SimExecutor] = None):
    mon = testbed_monitor(n, bs_busy)
    ex = executor or SimExecutor(mon, np.random.default_rng(seed), inject=inject, phi=phi)
    planner = FondPlanner(pp.PROFILES, pp.cost_model(), K, pp.OUTCOME_WEIGHTS)
    sched = MaintenanceScheduler(pp.THETA_REFRESH, window_provider, job_duration_s)
    return Orchestrator(planner, mon, sched, ex), mon, ex
