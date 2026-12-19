"""Library quality and the pre-specified cell-composition groups.

Marker groups are operational. They are not clone labels. The code definition
used for the stored table includes DCN and CD3D. The methods text does not.
Both are reported. High-depth cells are those at or above the within-library
99th percentile of total counts.
"""

from __future__ import annotations

import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

ISGS = [
    "IFI27", "IFIT2", "IFIT1", "IFIT3", "ISG15", "MX1", "MX2", "OAS1", "OAS2",
    "OAS3", "STAT1", "STAT2", "IRF7", "IRF9", "RSAD2", "BST2", "IFI44", "IFI44L",
    "IFI6", "OASL", "IFITM1", "IFITM3", "IRF1", "CXCL10", "USP18", "MYC", "PVT1",
    "ETS1", "ST14", "CDON",
]
MARKERS_CODE = {
    "epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "WFDC2", "MUC1"],
    "stromal": ["COL1A1", "COL1A2", "DCN", "LUM", "TAGLN"],
    "immune": ["PTPRC", "CD3D", "CD68", "LST1"],
}
MARKERS_METHODS = {
    "epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "WFDC2", "MUC1"],
    "stromal": ["COL1A1", "COL1A2", "LUM", "TAGLN"],
    "immune": ["PTPRC", "CD68", "LST1"],
}
SCORE_SETS = [
    "Myc Targets V1", "Myc Targets V2", "Interferon Alpha Response",
    "Interferon Gamma Response", "E2F Targets", "G2-M Checkpoint", "Apoptosis", "Hypoxia",
]
FOCUS = ["IFI27", "IFIT2", "MYC", "ETS1", "ST14", "CDON"]


def load_hallmark(path: Path):
    sets = {}
    for line in Path(path).read_text().splitlines():
        parts = [item for item in line.split("\t") if item]
        if parts:
            sets[parts[0]] = parts[1:]
    return sets


def _parse_row(line: str):
    comma = line.find(",")
    if comma < 0:
        return None, None
    gene = line[:comma].strip().strip('"')
    values = np.fromstring(line[comma + 1:], sep=",", dtype=np.int32)
    return gene, values


def _masks(genes, markers, n_cells):
    def total(names):
        present = [genes[name] for name in names if name in genes]
        if not present:
            return np.zeros(n_cells, dtype=np.float64)
        return np.sum(present, axis=0).astype(np.float64)
    epithelial = total(markers["epithelial"])
    stromal = total(markers["stromal"])
    immune = total(markers["immune"])
    return {
        "epithelial_only": (epithelial > 0) & (stromal == 0) & (immune == 0),
        "stromal_or_immune": (stromal > 0) | (immune > 0),
        "no_epithelial": epithelial == 0,
    }


def _stats(counts, mask):
    values = counts[mask]
    n = int(values.size)
    if n == 0:
        return {"n_cells": 0, "n_positive": 0, "fraction_positive": np.nan, "positive_median": np.nan, "total_counts": 0.0}
    positive = values > 0
    pos_values = values[positive]
    return {
        "n_cells": n,
        "n_positive": int(positive.sum()),
        "fraction_positive": float(positive.mean()),
        "positive_median": float(np.median(pos_values)) if positive.any() else np.nan,
        "total_counts": float(values.sum()),
        "mean_count": float(values.mean()),
    }


def stream_specimen(tar_path, model, libraries, wanted):
    member = f"scrna_data_availability/{model}_expr.csv"
    with tarfile.open(tar_path, "r:gz") as archive:
        handle = archive.extractfile(member)
        header = handle.readline().decode("utf-8", "replace").rstrip("\n")
        cells = [item.strip().strip('"') for item in header.split(",")[1:]]
        labels = np.full(len(cells), -1, dtype=np.int16)
        for index, cell in enumerate(cells):
            for lib_i, library in enumerate(libraries):
                if cell.startswith(library):
                    labels[index] = lib_i
                    break
        keep = labels >= 0
        totals = np.zeros(int(keep.sum()), dtype=np.float64)
        mitochondrial = np.zeros_like(totals)
        stored = {}
        n_genes = 0
        n_mouse = 0
        kept_labels = labels[keep]
        for raw in handle:
            gene, values = _parse_row(raw.decode("utf-8", "replace"))
            if values is None or values.size != len(cells):
                continue
            n_genes += 1
            if gene[:1].islower() or gene.startswith(("mm10", "GRCm", "mmus")):
                n_mouse += 1
            kept = values[keep].astype(np.float64, copy=False)
            totals += kept
            if gene.startswith("MT-"):
                mitochondrial += kept
            if gene in wanted:
                stored[gene] = values[keep].astype(np.int32, copy=False)
    return {
        "libraries": list(libraries),
        "labels": kept_labels,
        "totals": totals,
        "mitochondrial": mitochondrial,
        "genes": stored,
        "n_genes_seen": n_genes,
        "n_mouse_like_genes": n_mouse,
        "n_cells_kept": int(keep.sum()),
    }


def summarise(model, block, passages):
    rows = []
    quality = []
    masks_code = _masks(block["genes"], MARKERS_CODE, block["n_cells_kept"])
    masks_methods = _masks(block["genes"], MARKERS_METHODS, block["n_cells_kept"])
    for lib_i, library in enumerate(block["libraries"]):
        in_lib = block["labels"] == lib_i
        depth = block["totals"][in_lib]
        high_cut = float(np.quantile(depth, 0.99)) if depth.size else np.nan
        high = np.zeros(block["n_cells_kept"], dtype=bool)
        if depth.size:
            high[in_lib] = block["totals"][in_lib] >= high_cut
        groups = {
            "all_cells": in_lib,
            "epithelial_marker_only": in_lib & masks_code["epithelial_only"],
            "stromal_or_immune_marker": in_lib & masks_code["stromal_or_immune"],
            "excluding_high_depth": in_lib & ~high,
            "epithelial_only_excluding_high_depth": in_lib & ~high & masks_code["epithelial_only"],
            "methods_text_epithelial_only": in_lib & masks_methods["epithelial_only"],
            "methods_text_stromal_or_immune": in_lib & masks_methods["stromal_or_immune"],
        }
        mito = float(block["mitochondrial"][in_lib].sum() / depth.sum()) if depth.sum() else np.nan
        quality.append({
            "model": model, "library": library, "passage": passages.get(library, ""),
            "n_cells": int(in_lib.sum()),
            "median_total_counts": float(np.median(depth)) if depth.size else np.nan,
            "mitochondrial_fraction": mito,
            "high_depth_99th_total": high_cut,
            "n_high_depth": int(high.sum()),
            "epithelial_only_cells": int(groups["epithelial_marker_only"].sum()),
            "stromal_or_immune_cells": int(groups["stromal_or_immune_marker"].sum()),
        })
        for gene in FOCUS:
            if gene not in block["genes"]:
                continue
            for group, mask in groups.items():
                stat = _stats(block["genes"][gene], mask)
                cpm_den = float(depth.sum()) if group == "all_cells" else np.nan
                rows.append({
                    "model": model, "library": library, "passage": passages.get(library, ""),
                    "gene": gene, "group": group, "definition": "methods_text" if group.startswith("methods_text") else "stored_code",
                    **stat,
                    "cpm_all_cells": float(block["genes"][gene][in_lib].sum() / depth.sum() * 1e6) if group == "all_cells" and depth.sum() else np.nan,
                })
    return rows, quality


def compare_stored(rows, summary_json):
    if not summary_json or not Path(summary_json).exists():
        return pd.DataFrame()
    import json
    stored = json.loads(Path(summary_json).read_text())
    fresh = {(r["model"], r["passage"], r["gene"], r["group"]): r for r in rows}
    out = []
    for model, payload in stored.items():
        for library in payload.get("libraries", []):
            for gene, groups in library.get("genes", {}).items():
                for group, stat in groups.items():
                    key = (model, library.get("passage"), gene, group)
                    got = fresh.get(key)
                    if got is None or "fraction_positive" not in stat:
                        continue
                    out.append({
                        "model": model, "passage": library.get("passage"), "gene": gene, "group": group,
                        "stored_fraction": stat.get("fraction_positive"),
                        "recomputed_fraction": got["fraction_positive"],
                        "fraction_delta": got["fraction_positive"] - stat.get("fraction_positive"),
                        "stored_total": stat.get("total_counts"),
                        "recomputed_total": got["total_counts"],
                        "total_delta": got["total_counts"] - (stat.get("total_counts") or 0),
                    })
    return pd.DataFrame(out)


def hallmark_membership(hallmark, genes):
    rows = []
    for gene in genes:
        hits = [name for name, members in hallmark.items() if gene in members]
        rows.append({"gene": gene, "n_hallmark_sets": len(hits), "sets": ";".join(hits)})
    return pd.DataFrame(rows)
