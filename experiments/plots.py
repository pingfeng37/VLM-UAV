"""Figures of the experiment scripts (written to results/figs/)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .common import FIGS  # noqa: E402

COLORS = {"fond": "#2b6cb0", "det_pddl": "#718096", "drl": "#dd6b20", "sa_opt": "#38a169"}


def _save(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    path = os.path.join(FIGS, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def plot_attribution(cells, names):
    subs = ["wasm_two_tier", "docker_prepulled", "docker_cold"]
    planners = list(names)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    w = 0.2
    for i, pl in enumerate(planners):
        x = np.arange(len(subs)) + (i - 1.5) * w
        med = [cells[(pl, s)]["median"] for s in subs]
        lo = [cells[(pl, s)]["median"] - cells[(pl, s)]["q1"] for s in subs]
        hi = [cells[(pl, s)]["q3"] - cells[(pl, s)]["median"] for s in subs]
        ax[0].bar(x, med, w, yerr=[lo, hi], color=COLORS[pl], label=names[pl], capsize=2)
        ax[0].scatter(x, [cells[(pl, s)]["p95"] for s in subs], marker="^", color="k", s=10, zorder=3)
        ax[1].bar(x, [100 * cells[(pl, s)]["success"] for s in subs], w, color=COLORS[pl])
    ax[0].axhline(3.0, ls="--", c="r", lw=1)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("K=1 recovery time (s)")
    ax[1].set_ylabel("within 3 s budget (%)")
    for a in ax:
        a.set_xticks(range(len(subs)))
        a.set_xticklabels(["Wasm two-tier", "Docker pre-pulled", "Docker cold pull"])
    ax[0].legend(fontsize=7)
    _save(fig, "fig_attribution.png")


def plot_sim_scale(data, names):
    ns = [2, 5, 10, 20]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for pl in names:
        for j, K in enumerate((1, 2)):
            m = [data[(pl, False, n, K)]["mean"] for n in ns]
            s = [data[(pl, False, n, K)]["sd"] for n in ns]
            ax[j].errorbar(ns, m, yerr=s, marker="o", color=COLORS[pl], label=names[pl], capsize=2)
        ax[2].plot(ns, [100 * data[(pl, False, n, 1)]["success"] for n in ns],
                   marker="o", color=COLORS[pl], label=names[pl])
        if pl in ("drl", "sa_opt"):
            ax[2].plot(ns, [100 * data[(pl, True, n, 1)]["success"] for n in ns],
                       marker="s", ls="--", color=COLORS[pl], label=names[pl] + "-SA")
    ax[0].axhline(3, ls="--", c="r", lw=1)
    ax[1].axhline(6, ls="--", c="r", lw=1)
    ax[0].set_title("(a) K=1 recovery (s)")
    ax[1].set_title("(b) K=2 recovery (s)")
    ax[2].set_title("(c) K=1 success within 3 s (%)")
    for a in ax:
        a.set_xlabel("UAVs n")
        a.set_xticks(ns)
    ax[2].legend(fontsize=7)
    _save(fig, "fig_sim_scale.png")


def plot_link_cdf(dist):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for mbps, t in dist.items():
        x = np.sort(t)
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), label="%d Mbps" % mbps)
    ax.axvline(3.0, ls="--", c="r", lw=1)
    ax.set_xlabel("K=1 recovery time (s)")
    ax.set_ylabel("CDF")
    ax.legend(fontsize=8)
    _save(fig, "fig_link_cdf.png")


def plot_activation(rows, max_mb):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for r in rows:
        ax.scatter(max(r["artifact_mb"], 1.0), r["total_s"], label="%s / %s" % (r["path"], r["profile"]))
    ax.axhline(3.0, ls="--", c="r", lw=1)
    ax.axvspan(1.0, max_mb, color="g", alpha=0.1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("artifact moved at recovery (MB; 0 shown at 1)")
    ax.set_ylabel("activation time (s)")
    ax.legend(fontsize=6)
    _save(fig, "fig_activation.png")
