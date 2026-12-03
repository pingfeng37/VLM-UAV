"""Algorithm 1 end to end on the simulated testbed (Section 5.3, Table 3 A1/A2).

* ``a1``  fault injection: 10 trials per budget K in {1, 2}, failure types F1, F2,
          F3 in rotation. A trial is matched if every action executed after a
          failure equals the entry the synthesis assigned to that augmented
          state, and the task completes without online re-synthesis.
* ``a2``  drift injection: the confidence of one edge profile drops at t = 150 s;
          once eta_t > theta_refresh the scheduler re-synthesizes and the profile
          is re-routed to the BS. Three arms differ only in where the maintenance
          job is placed (none / low-traffic window / immediate).
* ``episode`` the K = 2 recovery episode of Section 3.3, printed step by step.

    python -m experiments.algorithm1 [a1|a2|episode|all]
"""
import sys

import numpy as np

from reliable_vlm import params as pp
from reliable_vlm.maintenance import Window
from reliable_vlm.model import (BS_REJECT, Domain, EXECUTE_LOCAL, FAILURE_LABELS, MIGRATE_CODE,
                                NODE_FAIL, OFFLOAD_STATION, TRANSFER_FAIL)
from reliable_vlm.orchestrator import Task
from reliable_vlm.sim.setup import build

from .common import pct, write_table

EDGE = "qwen2-vl-2b"


# --------------------------------------------------------------------------- A1
def a1_trial(K: int, ftype: str, seed: int):
    """One fault-injection trial; returns (matched, aborted, trace)."""
    if ftype == "F3":
        # BS resource exhaustion: the BS rejects the offloaded request
        inject = {(OFFLOAD_STATION, None): [BS_REJECT]}
        if K == 2:
            inject[(EXECUTE_LOCAL, "d1")] = [NODE_FAIL]          # fallback node then fails
        bs_busy = False
    else:
        # F1 network partition / F2 OOM on d1 while it serves (BS queue occupied)
        inject = {(EXECUTE_LOCAL, "d1"): [NODE_FAIL]}
        if K == 2:
            inject[(EXECUTE_LOCAL, "d2")] = [NODE_FAIL]          # recovery node fails too
        bs_busy = True
    orch, mon, ex = build(K=K, bs_busy=bs_busy, seed=seed, inject=inject)
    done, _ = orch.run([Task("t%d" % seed, EDGE)])
    # replay the trace against the policy synthesized before the mission
    pol0 = orch.initial_policies[EDGE]
    matched = True
    dom = Domain(pp.PROFILES, pol0.facts)
    s = pol0.s0
    for r in orch.trace:
        a = pol0.lookup(s, r.k_fail)
        if a is None or str(a) != r.action:
            matched = False
            break
        s = dom.apply(s, a, r.label)
    failures = sum(r.label in FAILURE_LABELS for r in orch.trace)
    ok = matched and done == ["t%d" % seed] and orch.online_resyntheses == 0 and failures == K
    return ok, len(done) == 0, orch.trace


def a1():
    rows = []
    for K in (1, 2):
        counts = {f: [0, 0] for f in ("F1", "F2", "F3")}
        aborts = 0
        for i in range(10):
            f = ("F1", "F2", "F3")[i % 3]                      # rotation: 4 / 3 / 3
            ok, ab, _ = a1_trial(K, f, seed=100 * K + i)
            counts[f][0] += ok
            counts[f][1] += 1
            aborts += ab
        tot = sum(c[0] for c in counts.values()), sum(c[1] for c in counts.values())
        rows.append({"K": K, **{f: "%d/%d" % tuple(c) for f, c in counts.items()},
                     "total": "%d/%d" % tot, "aborts": aborts})
    write_table("table3_a1_coverage", rows, ["K", "F1", "F2", "F3", "total", "aborts"],
                title="Table 3, A1: injected failures answered by the assigned policy entry",
                note="F1 partition / F2 OOM hit d1 while the BS queue is occupied; F3 is a BS "
                     "rejection. For K = 2 the recovery node fails as well.")


# --------------------------------------------------------------------------- A2
DRIFT_T = 150.0
HORIZON_T = 420.0
SERVED = ("done_high", "done_low", "bs_done", "bs_processed")


PERIOD_S, LULL_S = 12.0, 3.0      # traffic has a 3 s lull every 12 s
RATE_BUSY, RATE_LULL = 105.0, 25.0  # tasks/min; mean ~85 tasks/min


def interarrival(rng, t):
    """Poisson arrivals whose rate drops during the periodic lulls (the
    low-traffic windows that the maintenance scheduler is given as W_low)."""
    rate = RATE_LULL if (t % PERIOD_S) < LULL_S else RATE_BUSY
    return rng.exponential(60.0 / rate)


def phi_drift(rng):
    """Confidence of served inferences: the edge inferences of EDGE drop from
    ~0.85 to ~0.35 at t = 150 s; the BS copy of the same profile is unaffected."""
    def phi(node, profile, t):
        if profile == EDGE and node != "bs" and t >= DRIFT_T:
            return rng.normal(0.35, 0.08)
        return rng.normal(0.85, 0.05)
    return phi


def a2_trial(arm: str, seed: int):
    """BS saturated, so the policy serves the compact profiles on the UAVs (warm
    standby); after re-synthesis the degraded profile is routed to the BS."""
    rng = np.random.default_rng(seed)
    windows, job_s = None, 1.0                        # re-synthesis + state-update job
    if arm == "low_traffic":
        # predicted low-traffic windows W_low: the lulls of the arrival process below
        windows = lambda now: [Window(w, w + LULL_S) for w in np.arange(0.0, 2000.0, PERIOD_S)
                               if w + LULL_S > now]
    orch, mon, ex = build(K=1, bs_busy=True, seed=seed, phi=phi_drift(rng),
                          window_provider=windows, job_duration_s=job_s)
    if arm == "none":
        orch.scheduler.theta_refresh = float("inf")    # stale policy kept
    ex.interarrival = interarrival                     # same traffic in every arm
    mix = (EDGE, "smolvlm-500m", "llava-1.5-7b")
    tasks = [Task("t%d" % i, mix[i % 3]) for i in range(int(HORIZON_T * 85 / 60))]
    orch.run(tasks)
    post = [e for e in ex.log if e["profile"] == EDGE and e["t"] >= DRIFT_T and e["label"] in SERVED]
    tail = post[-20:]
    waits = [e["maint_wait_s"] for e in ex.log if e["maint_wait_s"] > 0]
    return {
        "detect_s": (orch.drift_detected_at[0] - DRIFT_T) if orch.drift_detected_at else float("nan"),
        "repair_s": (orch.maintenance_applied_at[0] - DRIFT_T) if orch.maintenance_applied_at else float("nan"),
        "on_bs": float(np.mean([e["node"] == "bs" for e in tail])) if tail else 0.0,
        "low_conf": float(np.mean([e["phi"] < pp.THETA_CONF for e in tail])) if tail else 0.0,
        "disruption_s": float(np.mean(waits)) if waits else 0.0,
        "perturbed": float(len(waits)),
    }


def a2(trials: int = 30):
    rows = []
    for arm, name in (("none", "No maintenance"), ("low_traffic", "Low-traffic window"),
                      ("immediate", "Immediate")):
        rs = [a2_trial(arm, seed=500 + i) for i in range(trials)]
        agg = {k: float(np.nanmean([r[k] for r in rs])) if arm != "none" or k not in ("detect_s", "repair_s")
               else float("nan") for k in rs[0]}
        rows.append({"arm": name, "detect_s": agg["detect_s"], "repair_s": agg["repair_s"],
                     "routed_to_BS": pct(agg["on_bs"]), "low_conf": pct(agg["low_conf"]),
                     "disruption_s": agg["disruption_s"], "perturbed": agg["perturbed"]})
    write_table("table3_a2_drift", rows,
                ["arm", "detect_s", "repair_s", "routed_to_BS", "low_conf", "disruption_s", "perturbed"],
                title="Table 3, A2: policy maintenance after a confidence shift at t = 150 s "
                      "(%d trials per arm)" % trials,
                note="Detect: drift onset -> eta_t > theta_refresh = 0.30 (maintenance placed). Repair: "
                     "onset -> re-synthesized policy loaded. Routed to BS / low-conf.: last 20 tasks of "
                     "the degraded profile. Disruption: mean added latency of tasks overlapping the 1 s "
                     "maintenance job (Eq. (9)); perturbed: tasks per trial overlapping it.")


# --------------------------------------------------------------------------- example
def episode():
    orch, mon, ex = build(K=2, bs_busy=True,
                          inject={(EXECUTE_LOCAL, "d1"): [NODE_FAIL],
                                  (MIGRATE_CODE, "d2"): [TRANSFER_FAIL]})
    done, _ = orch.run([Task("t1", EDGE)])
    print("Recovery episode of Section 3.3 (K = 2):")
    for r in orch.trace:
        print("  k_fail=%d  %-34s -> %s" % (r.k_fail, r.action, r.label))
    pol = orch.initial_policies[EDGE]
    print("completed:", done, "| online re-syntheses:", orch.online_resyntheses,
          "| W_K = %.2f s, W_hat_K = %.2f s" % (pol.report.W_K, pol.report.W_hat_K))


ALL = {"episode": episode, "a1": a1, "a2": a2}

if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    for w in (ALL if "all" in which else which):
        ALL[w]()
