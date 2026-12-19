"""Block jackknife and 10 Mb window summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import FLOOR, FLOOR15, MIN_BLOCKS, MIN_SNPS


def jackknife(values, weights, blocks):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    blocks = np.asarray(blocks)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(ok):
        return {"estimate": None, "lo": None, "hi": None, "p": None, "blocks": 0, "se": None}
    est = float(np.average(values[ok], weights=weights[ok]))
    uniq = np.unique(blocks[ok])
    if len(uniq) < MIN_BLOCKS:
        return {"estimate": est, "lo": None, "hi": None, "p": None, "blocks": int(len(uniq)), "se": None}
    loo = []
    for block in uniq:
        mask = ok & (blocks != block)
        if not np.any(mask) or weights[mask].sum() <= 0:
            continue
        loo.append(float(np.average(values[mask], weights=weights[mask])))
    loo = np.asarray(loo, dtype=float)
    g = len(loo)
    if g < MIN_BLOCKS:
        return {"estimate": est, "lo": None, "hi": None, "p": None, "blocks": int(g), "se": None}
    se = float(np.sqrt((g - 1) / g * np.sum((loo - loo.mean()) ** 2)))
    tcrit = float(stats.t.ppf(0.975, g - 1))
    if se > 0:
        p = float(2 * stats.t.sf(abs(est / se), g - 1))
        lo = est - tcrit * se
        hi = est + tcrit * se
    else:
        p = 0.0 if est != 0 else 1.0
        lo = hi = est
    return {"estimate": est, "lo": lo, "hi": hi, "p": p, "blocks": int(g), "se": se}


def is_large(summary, floor=FLOOR):
    est, lo, hi = summary["estimate"], summary["lo"], summary["hi"]
    return bool(est is not None and abs(est) >= floor and lo is not None and (lo > 0 or hi < 0))


def window_table(frame, value_col="delta"):
    """Eligible windows only. A window that loses coverage is simply absent here."""
    rows = []
    if frame.empty:
        return pd.DataFrame(rows)
    for (chrom, window), group in frame.groupby(["chr", "window"], sort=True):
        usable = group[np.isfinite(group[value_col]) & np.isfinite(group["w"]) & (group["w"] > 0)]
        if len(usable) < MIN_SNPS or usable["block"].nunique() < MIN_BLOCKS:
            continue
        summary = jackknife(usable[value_col].to_numpy(), usable["w"].to_numpy(), usable["block"].to_numpy())
        rows.append({
            "chr": int(chrom),
            "start": int(window) * 10,
            "end": int(window) * 10 + 10,
            "n": int(len(usable)),
            "blocks": int(summary["blocks"]),
            "estimate": summary["estimate"],
            "lo": summary["lo"],
            "hi": summary["hi"],
            "p": summary["p"],
            "large": is_large(summary, FLOOR),
            "large15": is_large(summary, FLOOR15),
        })
    return pd.DataFrame(rows)


def region_summary(frame, value_col="delta"):
    if frame.empty:
        return {"n": 0, "blocks": 0, "estimate": None, "lo": None, "hi": None, "p": None, "large": False}
    usable = frame[np.isfinite(frame[value_col]) & np.isfinite(frame["w"]) & (frame["w"] > 0)]
    blocks = ((usable["pos"].to_numpy() - 1) // 1_000_000) if len(usable) else np.array([])
    summary = jackknife(
        usable[value_col].to_numpy() if len(usable) else np.array([]),
        usable["w"].to_numpy() if len(usable) else np.array([]),
        blocks,
    )
    summary["n"] = int(len(usable))
    summary["large"] = is_large(summary)
    return summary
