"""Call the frozen regional estimator on a few synthetic rows.

The script does not download data, does not read a patient matrix, and does
not change ``MIN_CELLS``, ``MAX_FRAC``, ``MIN_SNPS``, ``MIN_BLOCKS``, or
``FLOOR``. Window and block indices follow the manuscript rule
``floor((position - 1) / width)``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from clonophase_revision import FLOOR, MAX_FRAC, MIN_BLOCKS, MIN_CELLS, MIN_SNPS
from clonophase_revision.aggregate import window_table
from clonophase_revision.allele import allele_fraction, dna_gate, squared_change


def _windows(positions: np.ndarray, width: int) -> np.ndarray:
    return (positions.astype(np.int64) - 1) // width


def demo() -> dict:
    """Return the synthetic DNA-gate and window-table result."""
    early = np.array(
        [
            [0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80],
            [0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70],
        ],
        dtype=np.float64,
    )
    late = np.array(
        [
            [0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50],
            [0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50],
        ],
        dtype=np.float64,
    )
    copy_number = np.ones_like(early)
    # The second site has no copy-number weight in one cell, so it has 7 cells.
    copy_number[1, 7] = 0.0

    p_early, n_early, share_early, _ = allele_fraction(early, copy_number, drop01=False)
    p_late, n_late, share_late, _ = allele_fraction(late, copy_number, drop01=False)
    delta = squared_change(p_early, p_late)
    gate = dna_gate(
        n_early,
        n_late,
        share_early,
        share_late,
        hit=np.array([True, True]),
        estimate=delta,
    )

    # Eight SNPs, four 1 Mb blocks, one 10 Mb window, equal shift 0.02.
    positions = np.array(
        [
            1_000_001, 1_500_000,
            2_000_001, 2_500_000,
            3_000_001, 3_500_000,
            4_000_001, 4_500_000,
            11_000_001,
        ],
        dtype=np.int64,
    )
    chromosomes = np.array([1, 1, 1, 1, 1, 1, 1, 1, 2], dtype=np.int64)
    values = np.array([0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
    frame = pd.DataFrame(
        {
            "chr": chromosomes,
            "pos": positions,
            "window": _windows(positions, 10_000_000),
            "block": _windows(positions, 1_000_000),
            "w": np.ones(len(positions), dtype=np.float64),
            "delta": values,
        }
    )
    table = window_table(frame, value_col="delta")
    records = json.loads(table.to_json(orient="records"))
    return {
        "thresholds": {
            "MIN_CELLS": MIN_CELLS,
            "MAX_FRAC": MAX_FRAC,
            "MIN_SNPS": MIN_SNPS,
            "MIN_BLOCKS": MIN_BLOCKS,
            "FLOOR": FLOOR,
        },
        "p_early": p_early.tolist(),
        "p_late": p_late.tolist(),
        "n_early": n_early.tolist(),
        "n_late": n_late.tolist(),
        "share_early": share_early.tolist(),
        "squared_change": delta.tolist(),
        "dna_gate": [bool(item) for item in gate],
        "windows": records,
    }


def main() -> int:
    print(json.dumps(demo(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
