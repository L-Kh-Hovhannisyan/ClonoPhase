"""Closed-interval joins for copy-number bins.

`unique_bins` is the corrected rule: a position is assigned only when exactly
one closed interval covers it. Nested bins and shared endpoints are rejected.

`legacy_index` reproduces the original searchsorted assignment. On a start-sorted
table the rightmost start at or before the position is kept when that one
interval also contains the position. The original overlap counter tested
`starts[k + 1] <= position`, which cannot happen for that `k`, so the counter
stayed at zero while ambiguous positions were still assigned.
"""

from __future__ import annotations

import numpy as np


def _check(starts, ends):
    starts = np.asarray(starts)
    ends = np.asarray(ends)
    if starts.shape != ends.shape:
        raise ValueError("invalid interval table")
    if len(starts) and (np.any(starts > ends) or np.any(np.diff(starts) < 0)):
        raise ValueError("invalid interval table")
    return starts, ends


def unique_bins(starts, ends, positions):
    """Closed intervals sorted by start. Reject ambiguous joins, including nested bins."""
    starts, ends = _check(starts, ends)
    positions = np.asarray(positions)
    right = np.searchsorted(starts, positions, side="right")
    count = right - np.searchsorted(np.sort(ends), positions, side="left")
    idx = np.where(count == 1, right - 1, -1)
    if len(ends):
        for j in np.flatnonzero((idx >= 0) & (ends[idx] < positions)):
            idx[j] = np.flatnonzero(ends[: right[j]] >= positions[j])[0]
    return idx.astype(np.int64), count.astype(np.int64)


def legacy_index(starts, ends, positions):
    """Original assignment. Returns -1 when the rightmost candidate does not cover the point."""
    starts, ends = _check(starts, ends)
    positions = np.asarray(positions)
    idx = np.full(np.shape(positions), -1, dtype=np.int64)
    if len(starts) == 0 or len(positions) == 0:
        return idx
    at = np.searchsorted(starts, positions, side="right") - 1
    valid = at >= 0
    held = np.where(valid, at, 0)
    inside = valid & (positions >= starts[held]) & (positions <= ends[held])
    idx[inside] = at[inside]
    return idx


def legacy_double_flag(starts, ends, positions):
    """Original doubles test. It is structurally zero on a sorted start array."""
    starts, ends = _check(starts, ends)
    positions = np.asarray(positions)
    if len(starts) == 0 or len(positions) == 0:
        return np.zeros(len(positions), dtype=bool)
    at = np.searchsorted(starts, positions, side="right") - 1
    flag = np.zeros(len(positions), dtype=bool)
    valid = (at >= 0) & (at + 1 < len(starts))
    if np.any(valid):
        k = at[valid]
        pos = positions[valid]
        inside = (pos >= starts[k]) & (pos <= ends[k]) & (starts[k + 1] <= pos) & (pos <= ends[k])
        flag[np.flatnonzero(valid)] = inside
    return flag


def brute_cover(starts, ends, positions):
    starts = np.asarray(starts)
    ends = np.asarray(ends)
    positions = np.asarray(positions)
    cover = (starts <= positions[:, None]) & (ends >= positions[:, None])
    count = cover.sum(axis=1).astype(np.int64)
    idx = np.where(count == 1, cover.argmax(axis=1), -1).astype(np.int64)
    return idx, count
