"""Testbed-calibrated simulation (Section 5.5, Supplementary S2).

The simulator replaces the physical testbed with stochastic stage times sampled
around the measurements of the paper. It is intentionally small:

* :mod:`.channel`   shared 802.11ac channel and probe-based failure detection,
* :mod:`.planners`  the four planners (FOND, Det. PDDL, DRL proxy, S-A-Opt) as
                    decision rules with their own decision latency,
* :mod:`.recovery`  one recovery episode (K = 1 or 2) on a chosen substrate,
* :mod:`.executor`  a simulated execution layer for Algorithm 1 (serving, drift).
"""
