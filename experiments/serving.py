"""Failure-free collaborative serving (Section 5.2, Table 2 serving rows).

    python -m experiments.serving
"""
from reliable_vlm.sim.serving import run

from .common import write_table

NAMES = {"station_only": "Station-Only", "aerial_solo": "Aerial-Solo", "sa_even": "S-A-Even",
         "sa_opt": "S-A-Opt", "ours": "Ours"}


def main(trials: int = 10):
    res = run(trials)
    rows = []
    for k, r in res.items():
        rows.append({"scheduler": NAMES[k],
                     "throughput_per_min": "%.1f +/- %.1f" % (r["throughput"], r["throughput_sd"]),
                     "P50_ms": r["p50_ms"], "P95_ms": r["p95_ms"], "CV": r["cv"],
                     "P95_deployable_ms": r["p95_deployable_ms"], "CV_deployable": r["cv_deployable"],
                     "OOM_per_trial": r["oom"], "dropped_per_trial": r["dropped"]})
    write_table("table2_serving", rows,
                ["scheduler", "throughput_per_min", "P50_ms", "P95_ms", "CV", "P95_deployable_ms",
                 "CV_deployable", "OOM_per_trial", "dropped_per_trial"],
                title="Table 2 (serving rows): failure-free three-scenario mix at 85 tasks/min "
                      "(simulation, n = 2, %d trials of 10 min)" % trials,
                note="Latencies over completed tasks. Aerial-Solo cannot run LLaVA-1.5-7B on the "
                     "edge (OOM); edge requests exceeding T_max = 60 s are dropped.")
    return res


if __name__ == "__main__":
    main()
