"""Drift-triggered maintenance scheduler (Algorithm 1, Phase 3, Eq. (9)).

Each job j in J has a duration dur(j), a deadline t_e(j) and precedence
constraints. The scheduler assigns start times t_s(j) greedily inside the
predicted low-traffic windows W_low, respecting deadlines and precedence, at
cost O(|J| * |W_low|) per invocation. Eq. (9) measures the disruption of a
schedule as the added latency of the tasks that overlap a job.
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

RESYNTHESIS = "resynthesis"
WEIGHT_PLACEMENT = "weight_placement"   # copies m_w to a node: dur = size(m_w) / B_net(d)
STATE_UPDATE = "state_update"


@dataclass
class Job:
    job_id: str
    kind: str
    duration_s: float
    deadline_s: float = float("inf")
    after: Tuple[str, ...] = ()          # precedence: jobs that must finish first
    payload: Dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Window:
    start_s: float
    end_s: float


@dataclass
class Schedule:
    start: Dict[str, float] = field(default_factory=dict)   # Xi: job_id -> t_s(j)
    jobs: Dict[str, Job] = field(default_factory=dict)

    def domain(self) -> List[str]:
        return list(self.start)

    def end(self, job_id: str) -> float:
        return self.start[job_id] + self.jobs[job_id].duration_s


def greedy_placement(jobs: Sequence[Job], windows: Sequence[Window], now_s: float = 0.0) -> Schedule:
    """Xi* <- greedy placement of J in W_low (Algorithm 1, line 33).

    Jobs are taken in earliest-deadline order among those whose predecessors
    are placed, and each is put at the earliest feasible slot of a low-traffic
    window that ends before its deadline. Jobs that fit nowhere stay pending.
    """
    windows = sorted((w for w in windows if w.end_s > now_s), key=lambda w: w.start_s)
    merged = []
    for w in windows:
        if merged and w.start_s < merged[-1].end_s:
            prev = merged[-1]
            merged[-1] = Window(prev.start_s, max(prev.end_s, w.end_s))
        else:
            merged.append(w)
    windows = merged
    cursor = {w: max(w.start_s, now_s) for w in windows}
    sched = Schedule()
    pending = {j.job_id: j for j in jobs}
    progress = True
    while pending and progress:
        progress = False
        ready = [j for j in pending.values() if all(p in sched.start for p in j.after)]
        for j in sorted(ready, key=lambda j: (j.deadline_s, j.job_id)):
            earliest = max([now_s] + [sched.end(p) for p in j.after])
            for w in windows:
                t = max(cursor[w], earliest)
                if t + j.duration_s <= w.end_s and t + j.duration_s <= j.deadline_s:
                    sched.start[j.job_id], sched.jobs[j.job_id] = t, j
                    cursor[w] = t + j.duration_s
                    del pending[j.job_id]
                    progress = True
                    break
    return sched


def disruption(sched: Schedule, tasks: Iterable[Tuple[float, float, float]]) -> float:
    """Eq. (9): sum_j sum_{tau overlapping j} (L_actual(tau) - L_baseline(tau))^+.

    ``tasks`` yields (arrival_s, L_actual_s, L_baseline_s) per task.
    """
    tasks = list(tasks)
    total = 0.0
    for jid in sched.domain():
        a, b = sched.start[jid], sched.end(jid)
        for t_arr, l_act, l_base in tasks:
            if a < t_arr + l_act and t_arr < b:     # task interval overlaps the job
                total += max(0.0, l_act - l_base)
    return total


def low_traffic_windows(forecast: Sequence[Tuple[float, float]], threshold: float,
                        step_s: float) -> List[Window]:
    """W_low from a load forecast [(t_s, predicted_load), ...] sampled every ``step_s``."""
    out, start = [], None
    for t, load in forecast:
        if load < threshold and start is None:
            start = t
        elif load >= threshold and start is not None:
            out.append(Window(start, t))
            start = None
    if start is not None and forecast:
        out.append(Window(start, forecast[-1][0] + step_s))
    return out


class MaintenanceScheduler:
    """Pending job set J and the history Xi_hist of executed schedules."""

    def __init__(self, theta_refresh: float,
                 window_provider: Optional[Callable[[float], List[Window]]] = None,
                 job_duration_s: float = 0.0):
        """``window_provider(now)`` returns the predicted low-traffic windows W_low;
        by default the whole future is one window (immediate placement)."""
        self.theta_refresh = theta_refresh
        self.pending: List[Job] = []
        self.history: List[Schedule] = []
        self.window_provider = window_provider or (lambda now: [Window(now, float("inf"))])
        self.job_duration_s = job_duration_s

    def add(self, job: Job) -> None:
        self.pending.append(job)

    def admit(self, eta_t: float, k_fail: int) -> bool:
        """Line 32: (eta_t > theta_refresh or J non-empty) and k_fail = 0."""
        return (eta_t > self.theta_refresh or bool(self.pending)) and k_fail == 0

    def plan(self, now_s: float) -> Schedule:
        jobs = list(self.pending) or [Job("resynth@%.1f" % now_s, RESYNTHESIS, self.job_duration_s)]
        return greedy_placement(jobs, self.window_provider(now_s), now_s)

    def commit(self, sched: Schedule) -> None:
        """Line 34: J <- J \\ dom(Xi*); Xi_hist <- Xi_hist U {Xi*}."""
        done = set(sched.domain())
        self.pending = [j for j in self.pending if j.job_id not in done]
        self.history.append(sched)
