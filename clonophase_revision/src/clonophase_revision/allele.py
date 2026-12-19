"""Allele-fraction summaries and the pre-specified DNA gates."""

from __future__ import annotations

import numpy as np

from . import MAX_FRAC, MIN_CELLS


def allele_fraction(baf, cn, drop01=False):
    """Copy-number-weighted allele fraction across cells.

    `drop01` removes calls within 1e-8 of 0 or 1. A row with no remaining
    coverage is NaN, not zero. `n` counts cells that contribute. `share` is
    the largest copy-number weight among those cells.
    """
    baf = np.asarray(baf, dtype=np.float64)
    cn = np.asarray(cn, dtype=np.float64)
    ok = np.isfinite(baf) & np.isfinite(cn) & (cn > 0)
    if drop01:
        ok = ok & (baf > 1e-8) & (np.abs(baf - 1.0) > 1e-8)
    weighted = np.where(ok, cn, 0.0)
    den = weighted.sum(axis=1)
    num = np.where(ok, cn * baf, 0.0).sum(axis=1)
    p = np.full(baf.shape[0], np.nan)
    good = den > 0
    p[good] = num[good] / den[good]
    n = ok.sum(axis=1).astype(np.int64)
    share = np.full(baf.shape[0], np.nan)
    if ok.any():
        share[good] = weighted.max(axis=1)[good] / den[good]
    return p, n, share, den


def squared_change(p_early, p_late):
    """Earlier minus later squared deviation from one half."""
    return (p_early - 0.5) ** 2 - (p_late - 0.5) ** 2


def dna_gate(cells_early, cells_late, share_early, share_late, hit, estimate):
    return (
        np.asarray(hit, dtype=bool)
        & np.isfinite(estimate)
        & (np.asarray(cells_early) >= MIN_CELLS)
        & (np.asarray(cells_late) >= MIN_CELLS)
        & (np.asarray(share_early) <= MAX_FRAC)
        & (np.asarray(share_late) <= MAX_FRAC)
    )
