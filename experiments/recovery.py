"""Recovery experiments (Sections 5.3 and 5.5, Supplementary S4).

* ``attribution``  planner x substrate matrix at the testbed scale n = 2 (Fig. 6, Table S5)
* ``scaling``      fleet-size scaling of recovery on the Wasm substrate (Tables 8 and 9, Fig. 8)
* ``coverage``     staging-coverage sensitivity (Table S9)
* ``partition``    BS-partition regime, every recovery edge-to-edge (Table S10)
* ``link``         link-throughput sweep for FOND/Wasm at n = 2 (Fig. S3)

    python -m experiments.recovery [attribution|scaling|coverage|partition|link|all]
"""
import sys

import numpy as np

from reliable_vlm.sim.recovery import PLANNERS, run_cell, summarize

from .common import pct, write_table
from .plots import plot_attribution, plot_link_cdf, plot_sim_scale

TRIALS = 30
NAMES = {"fond": "FOND (ours)", "det_pddl": "Det. PDDL", "drl": "DRL proxy", "sa_opt": "S-A-Opt"}
SUBSTRATES = ("wasm_two_tier", "wasm_staged", "docker_prepulled", "docker_cold")


def _seed(*key) -> int:
    # stable across runs (Python's str hash is salted)
    s = "|".join(str(k) for k in key)
    return sum((i + 1) * ord(c) for i, c in enumerate(s)) % (2 ** 31)


def attribution():
    rows, cells = [], {}
    for pl in PLANNERS:
        for sub in SUBSTRATES:
            r1 = summarize(run_cell(pl, 2, 1, TRIALS, _seed("attr", pl, sub, 1), sub), 1)
            r2 = summarize(run_cell(pl, 2, 2, TRIALS, _seed("attr", pl, sub, 2), sub), 2)
            cells[(pl, sub)] = r1
            rows.append({"planner": NAMES[pl], "substrate": sub,
                         "K1_median_IQR": "%.2f [%.2f, %.2f]" % (r1["median"], r1["q1"], r1["q3"]),
                         "K1_P95": r1["p95"], "K2_median": r2["median"],
                         "succ_K1": pct(r1["success"]), "succ_K2": pct(r2["success"])})
    write_table("table_s5_attribution", rows,
                ["planner", "substrate", "K1_median_IQR", "K1_P95", "K2_median", "succ_K1", "succ_K2"],
                title="Table S5 / Fig. 6: planner x substrate recovery (simulation, n = 2, 30 trials)",
                note="Recovery time in seconds, first failure to a ready fallback runtime. "
                     "Succ.: within the pooled K x 3 s budget. P95 is the second-largest of 30.")
    plot_attribution(cells, NAMES)


def scaling():
    rows8, rows9, data = [], [], {}
    variants = [("fond", False), ("det_pddl", False), ("drl", False), ("drl", True),
                ("sa_opt", False), ("sa_opt", True)]
    for n in (2, 5, 10, 20):
        r8 = {"n": n}
        r9 = {"n": n}
        for pl, sa in variants:
            col = NAMES[pl] + ("-SA" if sa else "")
            for K in (1, 2):
                s = summarize(run_cell(pl, n, K, TRIALS, _seed("scale", pl, sa, n, K),
                                       staging_aware=sa), K)
                data[(pl, sa, n, K)] = s
                if not sa:
                    r8["%s K=%d" % (NAMES[pl], K)] = "%.2f +/- %.2f" % (s["mean"], s["sd"])
                r9["%s succ K=%d" % (col, K)] = pct(s["success"])
                if K == 1:
                    r9["%s P95 K=1" % col] = s["p95"]
        rows8.append(r8)
        rows9.append(r9)
    cols8 = ["n"] + ["%s K=%d" % (NAMES[p], K) for K in (1, 2) for p in PLANNERS]
    write_table("table8_sim_recovery", rows8, cols8,
                title="Table 8: fleet-size scaling of recovery (simulation, Wasm two-tier, 30 trials)",
                note="Failure -> runtime-ready time (s), mean +/- s.d.; reactive baselines staging-blind.")
    cols_sa = [NAMES[p] + s for p, s in [("fond", ""), ("det_pddl", ""), ("drl", ""), ("drl", "-SA"),
                                         ("sa_opt", ""), ("sa_opt", "-SA")]]
    for metric in ("succ K=1", "P95 K=1", "succ K=2"):
        tag = metric.replace(" ", "_").replace("=", "")
        write_table("table9_%s" % tag, rows9, ["n"] + ["%s %s" % (c, metric) for c in cols_sa],
                    title="Table 9 (%s): staging-blind vs staging-aware baselines" % metric)
    plot_sim_scale(data, NAMES)


def coverage():
    rows = []
    variants = [("fond", False), ("det_pddl", False), ("drl", False), ("drl", True),
                ("sa_opt", False), ("sa_opt", True)]
    for n in (10, 20):
        for frac in (0.25, 0.5, 0.75, 1.0):
            r = {"n": n, "coverage": pct(frac)}
            for pl, sa in variants:
                s = summarize(run_cell(pl, n, 1, TRIALS, _seed("cov", pl, sa, n, frac),
                                       staging_aware=sa, staged_fraction=frac), 1)
                r[NAMES[pl] + ("-SA" if sa else "")] = pct(s["success"])
            rows.append(r)
    write_table("table_s9_staging_coverage", rows,
                ["n", "coverage"] + [NAMES[p] + s for p, s in [("fond", ""), ("det_pddl", ""), ("drl", ""),
                                                             ("drl", "-SA"), ("sa_opt", ""), ("sa_opt", "-SA")]],
                title="Table S9: K = 1 recovery success vs fraction of pre-staged nodes")


def partition():
    rows = []
    variants = [("fond", False), ("det_pddl", False), ("drl", False), ("drl", True),
                ("sa_opt", False), ("sa_opt", True)]
    for K in (1, 2):
        for n in (10, 20):
            r = {"K": K, "n": n}
            for pl, sa in variants:
                s = summarize(run_cell(pl, n, K, TRIALS, _seed("part", pl, sa, n, K),
                                       staging_aware=sa, partition=True), K)
                r[NAMES[pl] + ("-SA" if sa else "")] = "%s / %.1f" % (pct(s["success"]), s["p95"])
            rows.append(r)
    write_table("table_s10_partition", rows,
                ["K", "n"] + [NAMES[p] + s for p, s in [("fond", ""), ("det_pddl", ""), ("drl", ""),
                                                      ("drl", "-SA"), ("sa_opt", ""), ("sa_opt", "-SA")]],
                title="Table S10: BS-partition regime (success / P95 s)")


def link():
    rows, dist = [], {}
    for mbps in (55, 40, 31, 20, 10):
        eps = run_cell("fond", 2, 1, 60, _seed("link", mbps), mbps=float(mbps))
        t = np.array([e.recovery_s for e in eps])
        dist[mbps] = t
        rows.append({"link_mbps": mbps, "mean_s": t.mean(), "over_budget": pct(np.mean(t > 3.0))})
    write_table("fig_s3_link", rows, ["link_mbps", "mean_s", "over_budget"],
                title="Fig. S3: FOND/Wasm K = 1 recovery vs effective link throughput (n = 2, 60 trials)")
    plot_link_cdf(dist)


ALL = {"attribution": attribution, "scaling": scaling, "coverage": coverage,
       "partition": partition, "link": link}

if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    for w in (ALL if "all" in which else which):
        ALL[w]()
