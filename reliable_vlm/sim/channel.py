"""Shared wireless channel and stage-time sampling (Supplementary S2, Table S2).

All nodes share one 802.11ac channel whose effective rate falls with the
number of contenders, from 54.0 Mbps at n = 2 to 38.1 Mbps at n = 20; the
figure already includes the health-probe load. Code-module transfers are
sampled on this channel with a noise CV of 0.093 instead of being injected as
constants. Detection and runtime cold start are sampled around the Table 4
stage means.
"""
import math

import numpy as np

from ..params import CODE_MB, STAGE_MEAN, STAGE_SD

RATE_N2_MBPS = 54.0     # Supplementary S2
RATE_N20_MBPS = 38.1
TRANSFER_CV = 0.093
TRANSFER_FAIL_P = 0.02      # per transfer attempt (Table S2)
COLD_START_FAIL_P = 0.02    # per activation (Table S2)
PROBE_MISS_P = 0.01         # one extra probe round (Table S2)
PROBE_PERIOD_S = 0.050


def channel_mbps(n: int) -> float:
    """Effective rate of one transfer in a fleet of n UAVs (linear between anchors)."""
    slope = (RATE_N2_MBPS - RATE_N20_MBPS) / 18.0
    return max(1.0, RATE_N2_MBPS - slope * (n - 2))


def _lognormal(rng: np.random.Generator, mean: float, cv: float) -> float:
    sigma = math.sqrt(math.log(1.0 + cv ** 2))
    return mean * rng.lognormal(-0.5 * sigma ** 2, sigma)


def sample_detection(rng: np.random.Generator) -> float:
    t = max(0.05, rng.normal(STAGE_MEAN["detection"], STAGE_SD["detection"]))
    if rng.random() < PROBE_MISS_P:
        t += PROBE_PERIOD_S
    return t


def sample_transfer(rng: np.random.Generator, size_mb: float, mbps: float) -> float:
    """Transfer of ``size_mb`` at ``mbps`` with log-normal noise (CV 0.093)."""
    return _lognormal(rng, size_mb * 8.0 / mbps, TRANSFER_CV)


def sample_code_transfer(rng: np.random.Generator, mbps: float) -> float:
    return sample_transfer(rng, CODE_MB, mbps)


def sample_cold_start(rng: np.random.Generator) -> float:
    return max(0.3, rng.normal(STAGE_MEAN["cold_start"], STAGE_SD["cold_start"]))
