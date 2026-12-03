"""Policy synthesis and exhaustive verification versus fleet size (Table 7).

For every (n, K) the policy of each profile episode is synthesized on the
counter-augmented problem P_K and checked from every initial context. The
table reports the reachable augmented states summed over the profile
episodes, the synthesis time (mean +/- s.d. over repeated runs), the failure
sequences and execution paths expanded by the checker for the reference
episode (Qwen2-VL-2B), the bound W_K at the design values of A3, and the
worst covered branch W_hat_K at the measured stage means. It also times one
online re-synthesis after a (K+1)-th failure.

    python -m experiments.synthesis [--reps 30]
"""
import argparse
import time

import numpy as np

from reliable_vlm import params as pp
from reliable_vlm.model import State
from reliable_vlm.planner import FondPlanner, NoCoverageError

from .common import write_table

REF = "qwen2-vl-2b"


def s0_of(m: str) -> State:
    return State(m, code_loaded=frozenset({"d1"}) if pp.PROFILES[m].edge_deployable else frozenset())


def main(reps: int = 30):
    rows = []
    for n in (2, 5, 10, 20):
        facts = pp.facts(n, bs_busy=True)
        for K in (1, 2):
            planner = FondPlanner(pp.PROFILES, pp.cost_model(), K, pp.OUTCOME_WEIGHTS)
            times = []
            for _ in range(reps):
                t0 = time.perf_counter()
                pols = {m: planner.synthesize(facts, s0_of(m)) for m in pp.PROFILES}
                times.append((time.perf_counter() - t0) * 1e3)
            ref = pols[REF].report
            # online re-synthesis after a (K+1)-th failure: d1 lost, counter reset
            s_after = State(REF, dead=frozenset({"d1"}), code_loaded=frozenset({"d1"}))
            t0 = time.perf_counter()
            try:
                planner.synthesize(facts, s_after)
            except NoCoverageError:
                pass
            resynth_ms = (time.perf_counter() - t0) * 1e3
            rows.append({
                "n": n, "K": K,
                "states": sum(p.n_states for p in pols.values()),
                "table_entries": sum(sum(1 for a in p.table.values() if a) for p in pols.values()),
                "synthesis_ms": "%.1f +/- %.1f" % (np.mean(times), np.std(times)),
                "fail_seq": ref.fail_sequences, "exec_paths": ref.exec_paths,
                "max_actions": ref.max_actions,
                "covered": all(p.report.covered for p in pols.values()),
                "W_K_s": ref.W_K, "W_hat_K_s": ref.W_hat_K,
                "resynth_ms": "%.1f" % resynth_ms,
            })
    write_table("table7_synthesis", rows,
                ["n", "K", "states", "table_entries", "synthesis_ms", "fail_seq", "exec_paths",
                 "max_actions", "covered", "W_K_s", "W_hat_K_s", "resynth_ms"],
                title="Table 7: policy synthesis and exhaustive verification",
                note="States: reachable augmented states (s, k) summed over the three profile "
                     "episodes (BS queue occupied, weights staged on ceil(n/2) nodes). Fail seq / "
                     "exec paths / W_hat_K: reference episode (Qwen2-VL-2B). W_K is the bound at "
                     "the 3 s design value per activation, W_hat_K the worst covered branch at the "
                     "measured stage means (not a bound).")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    main(ap.parse_args().reps)
