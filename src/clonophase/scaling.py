"""One-sweep timing and resident-set readings. SPEC.md §10.3.

The reference path is a chunked NumPy sweep. No cell × block × clone × state
array is allocated. CUDA is not on the acceptance path and is not called.
"""

from __future__ import annotations

import time

import numpy as np

from clonophase.simulate import gen_v3_fixed_theta
from clonophase.v3 import fit_v3


def resident_set_kibibytes() -> dict:
    """Current and peak resident set from ``/proc/self/status``."""
    values = {}
    with open("/proc/self/status", encoding="ascii") as handle:
        for line in handle:
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, rest = line.split(":", 1)
                values[key] = int(rest.strip().split()[0])
    return {"rss_kib": values.get("VmRSS", -1), "hwm_kib": values.get("VmHWM", -1)}


def default_catalogue():
    """Sixteen states, each allele in ``{0, 1, 2, 3}``, including ``(0, 0)``."""
    return [(maternal, paternal) for maternal in range(4) for paternal in range(4)]


def time_v3_sweep(n_cells: int, n_blocks: int, seed: int = 0, n_clones: int = 7) -> dict:
    """Draw one ``gen_v3_fixed_theta`` dataset and time a single coordinate sweep."""
    simulation = gen_v3_fixed_theta(
        seed,
        n_blocks=n_blocks,
        n_cells=n_cells,
        n_clones=n_clones,
        states=default_catalogue(),
        allele_depth=8,
        mu0=10.0,
        dispersion=0.1,
    )
    before = resident_set_kibibytes()
    started = time.perf_counter()
    result = fit_v3(
        simulation.allele_count,
        simulation.allele_depth,
        simulation.read_depth,
        simulation.states,
        n_clones=n_clones,
        library_size=simulation.library_size,
        mu0=simulation.mu0,
        dispersion=simulation.dispersion,
        scale_anchor="simulator_truth",
        seed=seed,
        max_iterations=1,
        tolerance=0.0,
    )
    elapsed = time.perf_counter() - started
    after = resident_set_kibibytes()
    if after["hwm_kib"] > 6 * 1024 * 1024:
        raise RuntimeError("resident set approached 6 GiB; aborting the sweep")
    return _timing_row(
        "v3", n_cells, n_blocks, n_clones, 16, elapsed, before, after, result.objective_trace[-1]
    )


def time_v2_plugin_sweep(n_cells: int, n_blocks: int, seed: int = 0, n_clones: int = 7) -> dict:
    """One plugin sweep at a chosen size. Does not enumerate ``T**N``."""
    from clonophase.v2 import fit_v2_plugin

    from clonophase.simulate import gen_v2_fixed_theta

    simulation = gen_v2_fixed_theta(
        seed,
        n_blocks=n_blocks,
        n_cells=n_cells,
        n_clones=n_clones,
        states=default_catalogue(),
        allele_depth=8,
        total_depth=max(int(n_blocks), 1),
    )
    before = resident_set_kibibytes()
    started = time.perf_counter()
    result = fit_v2_plugin(
        simulation.allele_count,
        simulation.allele_depth,
        simulation.read_depth,
        simulation.states,
        simulation.block_lengths,
        n_clones=n_clones,
        seed=seed,
        max_iterations=1,
        tolerance=0.0,
    )
    elapsed = time.perf_counter() - started
    after = resident_set_kibibytes()
    if after["hwm_kib"] > 6 * 1024 * 1024:
        raise RuntimeError("resident set approached 6 GiB; aborting the sweep")
    return _timing_row(
        "v2_plugin", n_cells, n_blocks, n_clones, 16, elapsed, before, after, result.objective_trace[-1]
    )


def _timing_row(model, n_cells, n_blocks, n_clones, n_states, elapsed, before, after, objective) -> dict:
    return {
        "model": model,
        "n_cells": n_cells,
        "n_blocks": n_blocks,
        "n_clones": n_clones,
        "n_states": n_states,
        "seconds": elapsed,
        "rss_mib": after["rss_kib"] / 1024.0,
        "hwm_mib": after["hwm_kib"] / 1024.0,
        "rss_before_mib": before["rss_kib"] / 1024.0,
        "hwm_before_mib": before["hwm_kib"] / 1024.0,
        "delta_hwm_mib": max(0.0, (after["hwm_kib"] - before["hwm_kib"]) / 1024.0),
        "objective": objective,
        "work": int(n_cells) * int(n_blocks),
        "seconds_per_million_cell_blocks": elapsed / max(int(n_cells) * int(n_blocks), 1) * 1e6,
        "theoretical_cost": "O(NMKT) per sweep",
        "theoretical_standard_rss": "well under 100 MB at M=200, N=200, K=7, T=16, chunk 32",
        "label": "measured",
    }


def scaling_curve(seed: int = 0, cells=(50, 100, 200), blocks=(20, 100, 500)) -> list:
    """Grid of SPEC §10.3. Stops at 500 blocks. In-process high-water mark accumulates."""
    rows = []
    for n_cells in cells:
        for n_blocks in blocks:
            rows.append(time_v3_sweep(n_cells, n_blocks, seed=seed))
    return rows


def run_isolated(kind: str, n_cells: int, n_blocks: int, seed: int = 0, n_clones: int = 7) -> dict:
    """Time one sweep in a fresh process so ``VmHWM`` is not a previous point's peak."""
    import json
    import subprocess
    import sys

    if kind not in ("v3", "v2_plugin"):
        raise ValueError("kind must be v3 or v2_plugin")
    code = "\n".join([
        "import json",
        "from clonophase.scaling import time_v2_plugin_sweep, time_v3_sweep",
        f"fn = time_v3_sweep if {kind!r} == 'v3' else time_v2_plugin_sweep",
        f"print(json.dumps(fn({int(n_cells)}, {int(n_blocks)}, seed={int(seed)}, n_clones={int(n_clones)})))",
    ])
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def scaling_curve_isolated(seed: int = 0, cells=(50, 100, 200), blocks=(20, 100, 500)) -> list:
    """SPEC §10.3 curve, one fresh process per grid point. Stops at 500 blocks."""
    rows = []
    for n_cells in cells:
        for n_blocks in blocks:
            rows.append(run_isolated("v3", n_cells, n_blocks, seed=seed))
    return rows
