"""Checks of the formal claims on the planning model (Sections 3 and 4)."""
import itertools

import pytest

from reliable_vlm import params as pp
from reliable_vlm.cost import migrate_latency
from reliable_vlm.maintenance import Job, Window, disruption, greedy_placement
from reliable_vlm.model import (BS, EXECUTE_LOCAL, FAILURE_LABELS, MIGRATE_CODE, NODE_FAIL,
                                OFFLOAD_STATION, TRANSFER_FAIL, Domain, State)
from reliable_vlm.orchestrator import Task
from reliable_vlm.planner import AugmentedProblem, FondPlanner, NoCoverageError
from reliable_vlm.sim.setup import build

EDGE = "qwen2-vl-2b"


def synth(n=2, K=1, busy=True, profile=EDGE, **kw):
    facts = pp.facts(n, bs_busy=busy, **kw)
    s0 = State(profile, code_loaded=frozenset({"d1"}) if pp.PROFILES[profile].edge_deployable else frozenset())
    return FondPlanner(pp.PROFILES, pp.cost_model(), K, pp.OUTCOME_WEIGHTS).synthesize(facts, s0)


def executions(pol):
    """All executions of pi from (s0, 0) in P_K, as lists of (state, k, action, label)."""
    dom = Domain(pp.PROFILES, pol.facts)
    P = AugmentedProblem(dom, pol.K)
    out, stack = [], [((pol.s0, 0), [])]
    while stack:
        (s, k), path = stack.pop()
        if s.is_goal():
            out.append(path)
            continue
        a = pol.lookup(s, k)
        for b, y in P.successors(s, k, a):
            stack.append((y, path + [(s, k, a, b.label)]))
    return out


# --------------------------------------------------------------- Eq. (5)
def test_migration_cases():
    p = pp.PROFILES[EDGE]
    assert migrate_latency(p, True, True, 55) == 0.0
    assert migrate_latency(p, False, True, 55) == pytest.approx(8.2 * 8 / 55)
    assert migrate_latency(p, False, False, 55) == pytest.approx((8.2 + 1700) * 8 / 55)


# --------------------------------------------------------------- Theorem 1
@pytest.mark.parametrize("n,K", list(itertools.product((2, 5, 10), (1, 2))))
def test_strong_solution_reaches_goal(n, K):
    pol = synth(n, K)
    assert pol.report.covered
    for path in executions(pol):
        fails = sum(lab in FAILURE_LABELS for *_, lab in path)
        assert fails <= K                              # (K+1)-th failures are not in P_K
        assert len(path) <= 2 * K + 1                  # finite: at most 3 / 5 actions


def test_counter_resets_only_at_goal():
    pol = synth(2, 2)
    for path in executions(pol):
        ks = [k for _, k, _, _ in path]
        assert ks == sorted(ks)                        # k never decreases inside an episode


def test_no_coverage_is_reported_before_deployment():
    # no staged node and the BS unreachable: no K-bounded-recovery policy exists
    facts = pp.facts(2, staged=(), bs_busy=True)
    s0 = State(EDGE, congested=frozenset({BS}))
    with pytest.raises(NoCoverageError):
        FondPlanner(pp.PROFILES, pp.cost_model(), 1).synthesize(facts, s0)


def test_migrate_needs_staged_weights():
    """pi* never invokes Case 3 of Eq. (5): MIGRATE_CODE only targets staged nodes."""
    pol = synth(10, 2)
    staged = set(pp.staged_nodes(10))
    for a in pol.table.values():
        if a is not None and a.kind == MIGRATE_CODE:
            assert a.node in staged


# --------------------------------------------------------------- Proposition 1
@pytest.mark.parametrize("n", (2, 5, 10, 20))
def test_bound_is_K_times_budget(n):
    for K in (1, 2):
        r = synth(n, K).report
        assert r.W_K == pytest.approx(K * pp.ACTIVATION_BUDGET_S)
        assert r.W_hat_K <= r.W_K


def test_w_hat_matches_paper():
    """Table 7: W_hat_K = 2.05 s (K = 1) at every n; 2.89 s at n = 2 and 4.10 s at n >= 5 (K = 2)."""
    assert synth(2, 1).report.W_hat_K == pytest.approx(2.05, abs=0.01)
    assert synth(20, 1).report.W_hat_K == pytest.approx(2.05, abs=0.01)
    assert synth(2, 2).report.W_hat_K == pytest.approx(2.89, abs=0.01)
    assert synth(5, 2).report.W_hat_K == pytest.approx(4.10, abs=0.01)


# --------------------------------------------------------------- routing rule
def test_idle_bs_is_preferred_and_busy_bs_uses_edge():
    s0 = State(EDGE, code_loaded=frozenset({"d1"}))
    assert synth(2, 1, busy=False).lookup(s0, 0).kind == OFFLOAD_STATION
    assert synth(2, 1, busy=True).lookup(s0, 0) == (EXECUTE_LOCAL, EDGE, "d1", None)


def test_bs_only_profile_never_runs_on_edge():
    pol = synth(5, 2, profile="llava-1.5-7b")
    assert all(a is None or a.kind not in (EXECUTE_LOCAL, MIGRATE_CODE) for a in pol.table.values())


# --------------------------------------------------------------- Algorithm 1
def test_paper_episode():
    """Sec. 3.3: d1 OOM, transfer to d2 cut off, BS completes; K = 2 covers it."""
    orch, mon, ex = build(K=2, bs_busy=True,
                          inject={(EXECUTE_LOCAL, "d1"): [NODE_FAIL], (MIGRATE_CODE, "d2"): [TRANSFER_FAIL]})
    done, _ = orch.run([Task("t1", EDGE)])
    assert done == ["t1"] and orch.online_resyntheses == 0
    assert [r.k_fail for r in orch.trace] == [0, 1, 2]
    assert orch.trace[-1].action.startswith("OFFLOAD_STATION")


def test_k_plus_one_failure_triggers_resynthesis():
    orch, mon, ex = build(K=1, bs_busy=True,
                          inject={(EXECUTE_LOCAL, "d1"): [NODE_FAIL], (MIGRATE_CODE, "d2"): [TRANSFER_FAIL]})
    done, _ = orch.run([Task("t1", EDGE)])
    assert done == ["t1"] and orch.online_resyntheses == 1


def test_maintenance_waits_for_episode_end():
    orch, mon, ex = build(K=2, bs_busy=True)
    assert not orch.scheduler.admit(eta_t=0.9, k_fail=1)
    assert orch.scheduler.admit(eta_t=0.9, k_fail=0)


# --------------------------------------------------------------- Eq. (9)
def test_greedy_placement_and_disruption():
    jobs = [Job("a", "resynthesis", 2.0), Job("b", "state_update", 1.0, after=("a",))]
    sched = greedy_placement(jobs, [Window(0, 1), Window(5, 9)], now_s=0.0)
    assert sched.start == {"a": 5.0, "b": 7.0}
    assert disruption(sched, [(5.5, 1.0, 0.2), (20.0, 1.0, 0.2)]) == pytest.approx(0.8)
