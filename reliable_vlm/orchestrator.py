"""Algorithm 1: Reliable and Lightweight Collaborative Inference Orchestration.

Phase 1 (lines 1-3)   offline synthesis of pi* per profile episode
Phase 2 (lines 4-28)  online loop: one O(1) policy lookup and one action per iteration
Phase 3 (lines 30-37) drift-triggered maintenance, admitted only when k_fail = 0

The execution layer is abstracted by :class:`Executor`: an implementation runs
the action and returns the label of the Table 1 branch that materialized. The
repository ships a simulated executor (``reliable_vlm.sim.executor``) and a
scripted one for unit tests; a real deployment would put the WasmEdge nodes
behind the same interface.
"""
import logging
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Protocol, Tuple

from .maintenance import RESYNTHESIS, STATE_UPDATE, Job, MaintenanceScheduler, Schedule
from .model import BS, FAILURE_LABELS, OFFLOAD_STATION, Action, Domain, Facts, State
from .monitor import StateMonitor
from .planner import FondPlanner, NoCoverageError, Policy

log = logging.getLogger("reliable_vlm")


@dataclass
class Task:
    task_id: str
    profile: str


@dataclass
class Outcome:
    label: str                       # branch label of Table 1
    phi: Optional[float] = None      # confidence of a completed inference
    node: str = BS                   # node that served the task
    elapsed_s: float = 0.0


class Executor(Protocol):
    def execute(self, action: Action, task: Task) -> Outcome: ...
    def run_maintenance(self, schedule: Schedule) -> None: ...
    def now(self) -> float: ...


@dataclass
class Record:
    task_id: str
    action: str
    label: str
    k_fail: int
    elapsed_s: float


class Orchestrator:
    def __init__(self, planner: FondPlanner, monitor: StateMonitor,
                 scheduler: MaintenanceScheduler, executor: Executor):
        self.planner, self.monitor = planner, monitor
        self.scheduler, self.executor = scheduler, executor
        self.K = planner.K
        self.policies: Dict[str, Policy] = {}
        self.facts: Optional[Facts] = None
        self.k_fail = 0
        self.done: List[str] = []
        self.trace: List[Record] = []
        self.syntheses = 0            # all syntheses (Phase 1, line 28, A2 miss, Phase 3)
        self.online_resyntheses = 0   # line 28 and A2 misses only: outside the guarantee
        self.drift_detected_at: List[float] = []      # clock when maintenance was placed
        self.maintenance_applied_at: List[float] = []  # clock when the new policy was loaded
        self._apply_at: Optional[float] = None
        self._drifted: set = set()

    # ------------------------------------------------------------ SYNTHESIZEPOLICY
    def initial_state(self, profile: str) -> State:
        return State(profile=profile,
                     code_loaded=frozenset(self.monitor.code_resident(profile)),
                     dead=frozenset(self.monitor.dead()),
                     congested=frozenset(self.monitor.congested()))

    def synthesize(self, current: Optional[State] = None) -> None:
        """Construct P_K, synthesize and exhaustively check pi* for every profile."""
        self.facts = self.monitor.facts()
        self.policies = {}
        for m in self.planner.profiles:
            try:
                start = current if current is not None and current.profile == m else self.initial_state(m)
                self.policies[m] = self.planner.synthesize(self.facts, start)
            except NoCoverageError as e:
                # a configuration without coverage is identified at synthesis time;
                # requests of this profile are then served by the BS without a guarantee
                log.warning("%s; serving it on the BS", e)
        self.syntheses += 1

    def observe(self, task: Task, episode: Optional[State]) -> State:
        """Line 6: s_t <- <R_t, Q_t, N_t, M_t> for the episode of the head task.

        Effects already recorded by failure branches of the current episode
        (dead node, congested link, BS exhausted, task queued) persist for the
        rest of the episode (Table 1) and are kept from ``episode``.
        """
        s = self.initial_state(task.profile)
        if episode is None or episode.profile != task.profile:
            return s
        return State(profile=task.profile,
                     code_loaded=s.code_loaded | episode.code_loaded,
                     dead=s.dead | episode.dead,
                     congested=s.congested | episode.congested,
                     bs_exhausted=episode.bs_exhausted,
                     queued=episode.queued)

    # ------------------------------------------------------------ Algorithm 1
    def run(self, queue: List[Task], max_iters: int = 100000) -> Tuple[List[str], List[Schedule]]:
        Q: Deque[Task] = deque(queue)
        # Phase 1
        self.done, self.k_fail = [], 0
        self.synthesize()
        self.initial_policies = dict(self.policies)      # pi* of Phase 1, kept for inspection
        s_t: Optional[State] = None
        it = 0
        # Phase 2
        while (Q or self.scheduler.pending) and it < max_iters:
            it += 1
            if Q:
                tau = Q[0]                                        # line 8: peek
                s_t = self.observe(tau, s_t)                      # line 6
                pol = self.policies.get(tau.profile)
                a_t = pol.lookup(s_t, self.k_fail) if pol else None   # line 9
                if pol is None:
                    a_t = Action(OFFLOAD_STATION, tau.profile)    # no coverage: BS, no guarantee
                elif a_t is None:
                    # A2: observed state has no entry -> re-synthesize from the current
                    # state and route the request to the BS meanwhile
                    self.synthesize(s_t)
                    self.online_resyntheses += 1
                    pol = self.policies.get(tau.profile)
                    a_t = (pol.lookup(s_t, self.k_fail) if pol else None) \
                        or Action(OFFLOAD_STATION, tau.profile)
                domain = Domain(self.planner.profiles, self.facts)
                if a_t.kind == OFFLOAD_STATION and a_t not in domain.applicable(s_t):
                    raise NoCoverageError("Station fallback is not applicable")
                out = self.executor.execute(a_t, tau)             # lines 10-17
                self.trace.append(Record(tau.task_id, str(a_t), out.label, self.k_fail, out.elapsed_s))
                s_next = domain.apply(s_t, a_t, out.label)
                if s_next.completed:                              # line 18
                    Q.popleft()
                    self.done.append(tau.task_id)
                    if self.k_fail > 0:
                        # failures whose episode has ended become explicit jobs (Phase 3)
                        self.scheduler.add(Job("state@%s" % tau.task_id, STATE_UPDATE,
                                               self.scheduler.job_duration_s))
                    self.k_fail = 0                               # episode ends
                    if out.phi is not None:
                        self.monitor.record_quality(out.node, tau.profile, out.phi)
                    s_t = None
                elif out.label in FAILURE_LABELS:                 # line 20
                    self.k_fail += 1
                    s_t = s_next
                else:                                             # line 23
                    s_t = s_next                                  # queued / code transferred
                if self.k_fail > self.K:                          # lines 27-28
                    self.synthesize(s_t)
                    self.online_resyntheses += 1
                    self.k_fail = 0
            # Phase 3: between episodes only
            if s_t is not None:
                continue
            now = self.executor.now()
            if self._apply_at is not None and now >= self._apply_at and self.k_fail == 0:
                self._finish_maintenance()                        # line 35
                s_t = None
            eta_t = self.monitor.drift_indicator()                # line 31
            if self._apply_at is None and self.scheduler.admit(eta_t, self.k_fail):  # line 32
                if eta_t > self.scheduler.theta_refresh and not self.scheduler.pending:
                    self.scheduler.add(Job("resynth@%d" % it, RESYNTHESIS, self.scheduler.job_duration_s))
                sched = self.scheduler.plan(now)                  # line 33
                if sched.domain():
                    self.executor.run_maintenance(sched)          # line 34
                    self.scheduler.commit(sched)
                    self.drift_detected_at.append(now)
                    # the drifted pairs are fixed when the job is placed; its effect
                    # (state update + new policy) applies once the job has run
                    self._drifted = self.monitor.drifted_pairs(self.scheduler.theta_refresh)
                    self._apply_at = max(sched.end(j) for j in sched.domain())
                    if now >= self._apply_at:
                        self._finish_maintenance()
                        s_t = None
        if Q:
            raise RuntimeError("Iteration limit reached with unfinished requests")
        return self.done, self.scheduler.history

    def _finish_maintenance(self) -> None:
        """State update: drifted (node, profile) pairs become degraded, so the
        re-synthesized policy prices them out (Eq. (3)); then load the new policy."""
        self.monitor.degrade(self._drifted)
        self.synthesize()
        self.monitor.reset_quality_window()
        self.maintenance_applied_at.append(self.executor.now())
        self._apply_at, self._drifted = None, set()
