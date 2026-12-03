"""Paper parameters: profiles, cost model, thresholds and the testbed layout.

Every number below is taken from the manuscript or the supplementary material;
the table or section it comes from is given next to it. They are inputs of the
algorithms, not outputs, and can be replaced by values for other hardware.
"""
import math
from typing import Dict, Iterable, Optional, Tuple

from .cost import CostModel, StageTimes
from .model import BS, Facts, Profile

CODE_MB = 8.2  # one AOT-compiled Wasm code module shared by all profiles (Sec. 4.2)

# Table 5 / Sec. 5.1: m_w includes the vision projector; image_mb is the Docker image
PROFILES: Dict[str, Profile] = {
    "llava-1.5-7b": Profile("llava-1.5-7b", CODE_MB, 4700.0, 0.0,
                            bs_service_s=0.190, edge_service_s=None, edge_deployable=False,
                            demand=(("mem_mb", 5200.0), ("kv_mb", 1000.0))),
    "qwen2-vl-2b": Profile("qwen2-vl-2b", CODE_MB, 1700.0, 1889.0,
                           bs_service_s=0.121, edge_service_s=27.4, edge_deployable=True,
                           demand=(("mem_mb", 2100.0), ("kv_mb", 400.0))),
    "smolvlm-500m": Profile("smolvlm-500m", CODE_MB, 470.0, 670.0,
                            bs_service_s=0.083, edge_service_s=12.6, edge_deployable=True,
                            demand=(("mem_mb", 700.0), ("kv_mb", 200.0))),
}

# Jetson Nano 4 GB shared memory minus OS; KV cache tracked separately (Sec. 3.1)
UAV_CAPACITY = {"mem_mb": 3000.0, "kv_mb": 600.0}

# Table 3, A3 stages (Qwen2-VL-2B, edge-to-edge, 5 trials): mean and s.d. in seconds
STAGE_MEAN = {"detection": 0.1088, "lookup": 0.0001, "transfer": 1.2072, "cold_start": 0.7338}
STAGE_SD = {"detection": 0.0120, "lookup": 0.0, "transfer": 0.1124, "cold_start": 0.0487}

LINK_MBPS = 55.0        # effective 802.11ac application-layer throughput (Sec. 5.1)
B_MIN_MBPS = 31.0       # design point of the 3 s activation budget (Sec. 3.2)
ACTIVATION_BUDGET_S = 3.0
T_MAX_S = 60.0          # per-profile edge inference timeout (Sec. 3.2)

THETA_CONF = 0.5        # quality threshold of Eq. (2)
THETA_NET_MS = 200.0    # congestion threshold of N_d
THETA_REFRESH = 0.30    # drift threshold of Algorithm 1 (Sec. 5.3, A2 test)
RECENT_WINDOW = 10      # |T_recent|: tasks in the drift indicator eta_t (not given in the paper)

# Observed outcome frequencies used only to rank admissible actions (Sec. 4.1).
OUTCOME_WEIGHTS = {"done_high": 0.9, "done_low": 0.1, "node_fail": 0.01,
                   "bs_done": 0.9, "bs_queued": 0.1, "bs_reject": 0.01,
                   "bs_processed": 1.0, "code_ready": 0.98, "transfer_fail": 0.02}


def cost_model(link_mbps: float = LINK_MBPS, measured_transfer: bool = True) -> CostModel:
    """Eq. (3) with lambda_L = 1.0, lambda_C = 0.3 and the A3 stage means.

    ``measured_transfer=True`` prices the code transfer at its measured testbed
    mean (1.207 s); otherwise it is size(m_code) / B_net(d) at ``link_mbps``.
    """
    stages = StageTimes(detection_s=STAGE_MEAN["detection"],
                        cold_start_s=STAGE_MEAN["cold_start"],
                        transfer_s=STAGE_MEAN["transfer"] if measured_transfer else None)
    return CostModel(stages=stages, default_link_mbps=link_mbps,
                     activation_budget_s=ACTIVATION_BUDGET_S)


def uav_names(n: int) -> Tuple[str, ...]:
    return tuple("d%d" % i for i in range(1, n + 1))


def staged_nodes(n: int, fraction: Optional[float] = None) -> Tuple[str, ...]:
    """Staged UAV nodes: all at n <= 2, ceil(n/2) otherwise (Table 6 caption)."""
    uavs = uav_names(n)
    if fraction is not None:
        return uavs[:max(1, math.ceil(n * fraction))]
    return uavs if n <= 2 else uavs[:math.ceil(n / 2)]


def facts(n: int, staged: Optional[Iterable[str]] = None, bs_busy: bool = False,
          degraded: Iterable[Tuple[str, str]] = (),
          profiles: Dict[str, Profile] = PROFILES) -> Facts:
    """Facts of a fleet of n UAVs: weights of the edge-deployable profiles are
    pre-staged on ``staged`` nodes (default ``staged_nodes(n)``); the BS holds
    every profile. While the BS queue is occupied no BS instance is resident."""
    uavs = uav_names(n)
    staged = tuple(staged_nodes(n) if staged is None else staged)
    weights = {(BS, m) for m in profiles}
    cap = set()
    for m, p in profiles.items():
        if not p.edge_deployable:
            continue
        for d in staged:
            weights.add((d, m))
            cap.add((d, m))
    return Facts(uavs=uavs, has_capacity=frozenset(cap), weights_loaded=frozenset(weights),
                 degraded=frozenset(degraded), bs_busy=bs_busy,
                 bs_resident=frozenset() if bs_busy else frozenset(profiles))
