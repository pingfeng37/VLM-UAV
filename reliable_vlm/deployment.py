"""Two-tier Wasm deployment and the container baseline (Sections 4.2 and 5.4).

The deployment substrate is modelled by the artifacts each activation path
has to move and start, not by running WasmEdge or Docker:

* ``wasm_two_tier``  weights pre-staged, only the 8.2 MB code module is moved
                     (Case 2 of Eq. (5)), then the runtime maps the weights;
* ``wasm_staged``    weights and code module both resident (Case 1);
* ``docker_prepulled`` the container image is already on the node;
* ``docker_cold``    the full image is pulled, loaded and started.

Stage times are the testbed measurements of Tables 4 and 5; this module turns
them into activation times and into the fleet storage / update-airtime figures
of Table 6.
"""
import math
from dataclasses import dataclass
from typing import Dict, List

from .cost import transfer_time
from .model import Profile
from .params import CODE_MB, LINK_MBPS, PROFILES, STAGE_MEAN, staged_nodes

SUBSTRATES = ("wasm_two_tier", "wasm_staged", "docker_prepulled", "docker_cold")

# Table 5 (x86 host, 55 Mbps throttled, cold page cache, n = 10)
X86_WASM_COLD_START = {"smolvlm-500m": 2.90, "qwen2-vl-2b": 3.17}   # incl. 583 MB x86 plugin
DOCKER_START = {"smolvlm-500m": 0.65, "qwen2-vl-2b": 0.80}          # docker run -> ready
DOCKER_LOAD = {"smolvlm-500m": 0.6, "qwen2-vl-2b": 1.7}             # docker load
DOCKER_RUNTIME_LAYER_MB = 169.6   # runtime layer invalidated by a code update (Sec. 5.4)
JETSON_WASM_COLD_START = STAGE_MEAN["cold_start"]                  # Table 4 anchor


@dataclass
class ActivationPath:
    substrate: str
    profile: str
    transfer_s: float     # artifact moved over the air-ground link
    load_s: float         # docker load (0 for Wasm)
    start_s: float        # runtime start to a ready server

    @property
    def total_s(self) -> float:
        return self.transfer_s + self.load_s + self.start_s


def activation_path(substrate: str, p: Profile, link_mbps: float = LINK_MBPS,
                    host: str = "jetson") -> ActivationPath:
    """Activation path of one recovery, from failure detection to a ready runtime
    (detection excluded)."""
    wasm_start = (JETSON_WASM_COLD_START if host == "jetson" else X86_WASM_COLD_START[p.name])
    if substrate == "wasm_two_tier":
        return ActivationPath(substrate, p.name, transfer_time(p.code_mb, link_mbps), 0.0, wasm_start)
    if substrate == "wasm_staged":
        return ActivationPath(substrate, p.name, 0.0, 0.0, wasm_start)
    if substrate == "docker_prepulled":
        return ActivationPath(substrate, p.name, 0.0, 0.0, DOCKER_START[p.name])
    if substrate == "docker_cold":
        return ActivationPath(substrate, p.name, transfer_time(p.image_mb, link_mbps),
                              DOCKER_LOAD[p.name], DOCKER_START[p.name])
    raise ValueError(substrate)


def max_artifact_mb(link_mbps: float = LINK_MBPS, budget_s: float = 3.0) -> float:
    """Largest artifact whose cold path stays inside the activation budget."""
    slack = budget_s - STAGE_MEAN["detection"] - JETSON_WASM_COLD_START
    return slack * link_mbps / 8.0


def edge_profiles() -> List[Profile]:
    return [p for p in PROFILES.values() if p.edge_deployable]


def staging_economics(n: int, link_mbps: float = LINK_MBPS) -> Dict[str, float]:
    """One row of Table 6: per-node storage and the airtime of a code update that
    reaches every staged node."""
    staged = len(staged_nodes(n))
    profs = edge_profiles()
    wasm_node = sum(p.weights_mb for p in profs) + CODE_MB       # GGUF files + one shared module
    docker_node = sum(p.image_mb for p in profs)                 # one full image per profile
    layer_node = DOCKER_RUNTIME_LAYER_MB * len(profs)
    return {
        "n": n, "staged": staged,
        "wasm_mb": wasm_node, "docker_mb": docker_node, "ratio": docker_node / wasm_node,
        "wasm_update_s": staged * transfer_time(CODE_MB, link_mbps),
        "docker_layer_update_s": staged * transfer_time(layer_node, link_mbps),
        "docker_full_update_s": staged * transfer_time(docker_node, link_mbps),
    }


def nodes_reachable_in_window(window_s: float, per_node_mb: float,
                              link_mbps: float = LINK_MBPS) -> int:
    """How many nodes one maintenance window of ``window_s`` can update."""
    return int(math.floor(window_s / transfer_time(per_node_mb, link_mbps)))
