"""Lightweight deployment overhead (Section 5.4, Tables 4 and 6, Fig. 7).

Activation paths are computed from the artifact sizes and the measured stage
times; the fleet economics follow from the per-node artifacts and the link.

    python -m experiments.deployment
"""
from reliable_vlm import params as pp
from reliable_vlm.deployment import (activation_path, edge_profiles,
                                     max_artifact_mb, staging_economics)

from .common import write_table
from .plots import plot_activation


def main():
    rows = []
    for host in ("jetson", "x86"):
        for sub in ("wasm_two_tier", "docker_prepulled", "docker_cold"):
            for p in edge_profiles():
                a = activation_path(sub, p, pp.LINK_MBPS, host)
                moved = {"wasm_two_tier": p.code_mb, "docker_cold": p.image_mb}.get(sub, 0.0)
                rows.append({"host": host, "path": sub, "profile": p.name, "artifact_mb": moved,
                             "transfer_s": a.transfer_s, "load_s": a.load_s, "start_s": a.start_s,
                             "total_s": a.total_s})
    write_table("table4_activation", rows,
                ["host", "path", "profile", "artifact_mb", "transfer_s", "load_s", "start_s", "total_s"],
                title="Table 4: recovery-activation paths at 55 Mbps (detection excluded)",
                note="x86 Wasm start includes the 583 MB x86-only wasi_nn-ggml plugin; the Jetson "
                     "anchor is 0.73 s (Table 3). Largest artifact that fits the 3 s budget at 55 Mbps: "
                     "%.1f MB." % max_artifact_mb())
    plot_activation([r for r in rows if r["host"] == "jetson"], max_artifact_mb())

    econ = [staging_economics(n) for n in (2, 5, 10, 20)]
    write_table("table6_storage", econ,
                ["n", "staged", "wasm_mb", "docker_mb", "ratio", "wasm_update_s",
                 "docker_layer_update_s", "docker_full_update_s"],
                title="Table 6: pre-staging storage and code-update airtime (55 Mbps)",
                note="Wasm: GGUF files of both edge profiles + one shared 8.2 MB module per node. "
                     "Docker: full image of each profile. Layer update: the 169.6 MB runtime layer of "
                     "each image. At n = 20 the gap is %.0fx (layer) to %.0fx (full)."
                     % (econ[-1]["docker_layer_update_s"] / econ[-1]["wasm_update_s"],
                        econ[-1]["docker_full_update_s"] / econ[-1]["wasm_update_s"]))
    return rows, econ


if __name__ == "__main__":
    main()
