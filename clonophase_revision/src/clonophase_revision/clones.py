"""Clone tables. A specimen with two disagreeing columns is not assigned a partition."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import SKIP


def _clean(series: pd.Series) -> pd.Series:
    # Missing entries become empty strings. A float column of missing values
    # must not be filled with a string: pandas 3 warns that this will raise.
    masked = series.astype("object").where(series.notna(), "")
    return masked.astype(str).str.strip()


def load_clone_table(path: Path):
    frame = pd.read_csv(path)
    cell_col = "cell_id" if "cell_id" in frame.columns else frame.columns[0]
    has_id = "clone_id" in frame.columns
    has_label = "clone_label" in frame.columns
    info = {
        "file": str(path),
        "n_rows": int(len(frame)),
        "has_clone_id": has_id,
        "has_clone_label": has_label,
        "status": "unavailable",
        "reason": "",
    }
    if not has_id and not has_label:
        info["reason"] = "no clone_id or clone_label column"
        return info, {}
    if has_id and has_label:
        ident = _clean(frame["clone_id"])
        label = _clean(frame["clone_label"])
        ident_ok = ~ident.isin(SKIP)
        label_ok = ~label.isin(SKIP)
        comparable = frame.loc[ident_ok & label_ok, [cell_col]].copy()
        comparable["clone_id"] = ident[ident_ok & label_ok].to_numpy()
        comparable["clone_label"] = label[ident_ok & label_ok].to_numpy()
        same_partition = False
        if len(comparable):
            id_to_label = comparable.groupby("clone_id")["clone_label"].nunique()
            label_to_id = comparable.groupby("clone_label")["clone_id"].nunique()
            same_partition = bool((id_to_label == 1).all() and (label_to_id == 1).all())
        info["n_id_labelled"] = int(ident_ok.sum())
        info["n_label_labelled"] = int(label_ok.sum())
        info["n_both_labelled"] = int((ident_ok & label_ok).sum())
        info["same_partition_where_both_present"] = same_partition
        # The manuscript states that SA604 does not have a unique published partition.
        # Any table that carries both columns is left unresolved, including the case
        # where one column is empty and the other is not.
        info["status"] = "ambiguous"
        info["reason"] = (
            "clone_id and clone_label are both present; no partition was selected"
        )
        return info, {}
    column = "clone_id" if has_id else "clone_label"
    values = _clean(frame[column])
    keep = ~values.isin(SKIP)
    info["status"] = column
    info["n_labelled"] = int(keep.sum())
    info["reason"] = f"single column {column}"
    mapping = dict(zip(frame.loc[keep, cell_col].astype(str), values[keep]))
    return info, mapping
