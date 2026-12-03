"""Reliable and lightweight edge-cloud collaborative VLM inference for multi-UAV systems.

Companion code of the paper. Module map (paper section -> module):

  3.1 state model, Eq. (1)(2)(4), Table 1 ........ model.py, monitor.py
  3.2 cost model, Eq. (3)(5), activation budget .. cost.py
  3.3 Theorem 1, Proposition 1, Eq. (6)-(8) ...... planner.py
  4.1 pre-verified fallback synthesis ............ planner.py
  4.2 two-tier Wasm deployment .................. deployment.py
  4.3 Algorithm 1, Eq. (9) ....................... orchestrator.py, maintenance.py
  5.x testbed-calibrated simulation .............. sim/
  paper parameters ............................... params.py
"""
from .cost import CostModel, StageTimes, migrate_latency
from .maintenance import Job, MaintenanceScheduler, Window, disruption, greedy_placement
from .model import BS, Action, Domain, Facts, Profile, State
from .monitor import NodeReport, StateMonitor
from .orchestrator import Orchestrator, Outcome, Task
from .planner import AugmentedProblem, FondPlanner, NoCoverageError, Policy, Verification

__all__ = [
    "BS", "Action", "Domain", "Facts", "Profile", "State",
    "CostModel", "StageTimes", "migrate_latency",
    "AugmentedProblem", "FondPlanner", "NoCoverageError", "Policy", "Verification",
    "NodeReport", "StateMonitor",
    "Job", "MaintenanceScheduler", "Window", "disruption", "greedy_placement",
    "Orchestrator", "Outcome", "Task",
]
