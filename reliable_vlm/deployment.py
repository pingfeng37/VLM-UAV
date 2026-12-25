"""Plan pre-mission placement and runtime activation of a Wasm profile."""
from dataclasses import dataclass
from math import isfinite

from .cost import migrate_latency
from .model import Profile


@dataclass(frozen=True)
class Activation:
    artifacts: tuple[str, ...]
    transfer_mb: float
    transfer_s: float
    startup_s: float

    @property
    def ready_s(self) -> float:
        return self.transfer_s + self.startup_s


def plan_activation(profile: Profile, *, weights_loaded: bool, code_loaded: bool,
                    link_mbps: float, startup_s: float, preparation: bool = False) -> Activation:
    """A loaded code module with resident weights denotes a ready runtime."""
    if not profile.edge_deployable:
        raise ValueError("Profile requires the base station")
    if not all(isfinite(x) and x >= 0 for x in
               (profile.code_mb, profile.weights_mb, startup_s)):
        raise ValueError("Sizes and times must be finite and nonnegative")
    if not weights_loaded and not preparation:
        raise ValueError("Stage weights before recovery")
    if weights_loaded and code_loaded:
        return Activation((), 0, 0, 0)
    if not isfinite(link_mbps) or link_mbps <= 0:
        raise ValueError("Transfer requires a positive finite link rate")
    # Preparation installs the complete pair when weights are missing (Eq. 5).
    artifacts = ("code",) if weights_loaded else ("weights", "code")
    size = profile.code_mb + (0 if weights_loaded else profile.weights_mb)
    return Activation(artifacts, size,
                      migrate_latency(profile, code_loaded, weights_loaded, link_mbps),
                      startup_s)
