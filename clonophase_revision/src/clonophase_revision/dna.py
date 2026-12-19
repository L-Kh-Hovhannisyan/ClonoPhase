"""Original and corrected regional DNA scans from per-cell BAF and CNV."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from . import FLOOR, MIN_DEPTH
from .aggregate import region_summary, window_table
from .allele import allele_fraction, dna_gate, squared_change
from .clones import load_clone_table
from .intervals import legacy_index, unique_bins
from .qc import coordinate_mask, library_of, parse_snp_id, ref_exceeds_depth


def _theta(k, n):
    out = np.full(np.shape(k), np.nan)
    mask = n >= 2
    p = np.divide(k[mask], n[mask])
    out[mask] = ((p - 0.5) ** 2 - 0.25 / n[mask]) / (1.0 - 1.0 / n[mask])
    return out


def _row_stats(depth, ref):
    depth = depth.tocsr().astype(np.float64)
    ref = ref.tocsr().astype(np.float64)
    n = np.asarray(depth.sum(axis=1)).ravel()
    k = np.asarray(ref.sum(axis=1)).ravel()
    positive = depth.copy()
    positive.data = (positive.data > 0).astype(np.float64)
    cells = np.asarray(positive.sum(axis=1)).ravel()
    mx = np.zeros(depth.shape[0], dtype=np.float64)
    for i in range(depth.shape[0]):
        block = depth.data[depth.indptr[i]:depth.indptr[i + 1]]
        if block.size:
            mx[i] = block.max()
    maxfrac = np.divide(mx, n, out=np.ones(len(n)), where=n > 0)
    d2 = np.asarray(depth.multiply(depth).sum(axis=1)).ravel()
    r2 = np.asarray(ref.multiply(ref).sum(axis=1)).ravel()
    rd = np.asarray(ref.multiply(depth).sum(axis=1)).ravel()
    centre2 = r2 - rd + d2 / 4.0
    centre = k - n / 2.0
    denom = n * n - d2
    u = np.full(len(n), np.nan)
    ok = denom > 0
    u[ok] = (centre[ok] ** 2 - centre2[ok]) / denom[ok]
    return {
        "depth": n,
        "k": k,
        "cells": cells.astype(np.int64),
        "maxfrac": maxfrac,
        "u": u,
        "theta": _theta(k, n),
        "ref_above_depth": ref_exceeds_depth(ref, depth),
    }


def load_rna_npz(folder: Path, early: str, late: str):
    blob = np.load(folder / "counts.npz")
    shape = tuple(int(x) for x in blob["shape"])
    ref = sparse.csr_matrix((blob["ref_data"], blob["ref_indices"], blob["ref_indptr"]), shape=shape)
    depth = sparse.csr_matrix((blob["dp_data"], blob["dp_indices"], blob["dp_indptr"]), shape=shape)
    barcodes = (folder / "barcodes.txt").read_text().splitlines()
    snps = (folder / "snps.txt").read_text().splitlines()
    if "contig" in blob.files:
        chrom = blob["contig"].astype(int)
        pos = blob["pos"].astype(np.int64)
    else:
        parsed = [parse_snp_id(s) for s in snps]
        chrom = np.array([int(c) if c and str(c).isdigit() else -1 for c, _ in parsed])
        pos = np.array([p if p is not None else -1 for _, p in parsed], dtype=np.int64)
    libs = np.array([library_of(b) for b in barcodes])
    out = {"snps": snps, "chr": chrom, "pos": pos, "n_barcodes": len(barcodes)}
    other = int((~np.isin(libs, [early, late])).sum())
    stats = {}
    for name, lib in (("early", early), ("late", late)):
        ix = np.flatnonzero(libs == lib)
        stats[name] = _row_stats(depth[:, ix], ref[:, ix])
        stats[name]["n_cells"] = int(ix.size)
    out["other_library_cells"] = other
    out["stats"] = stats
    return out


def load_rna_csv(allele_csv, total_csv, early: str, late: str):
    total = pd.read_csv(total_csv, index_col=0)
    allele = pd.read_csv(allele_csv, index_col=0).reindex(index=total.index, columns=total.columns)
    snps = [str(s).replace('"', "") for s in total.index]
    parsed = [parse_snp_id(s) for s in snps]
    chrom = np.array([int(c) if c and str(c).isdigit() else -1 for c, _ in parsed])
    pos = np.array([p if p is not None else -1 for _, p in parsed], dtype=np.int64)
    libs = np.array([library_of(c) for c in total.columns])
    out = {"snps": snps, "chr": chrom, "pos": pos, "n_barcodes": int(total.shape[1])}
    out["other_library_cells"] = int((~np.isin(libs, [early, late])).sum())
    stats = {}
    for name, lib in (("early", early), ("late", late)):
        ix = np.flatnonzero(libs == lib)
        depth = sparse.csr_matrix(total.iloc[:, ix].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64))
        ref = sparse.csr_matrix(allele.iloc[:, ix].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64))
        stats[name] = _row_stats(depth, ref)
        stats[name]["n_cells"] = int(ix.size)
    out["stats"] = stats
    del total, allele
    return out


def _read_selected(path: Path, early: str, late: str):
    header = pd.read_csv(path, nrows=0)
    names = list(header.columns)
    keep = [names[0]]
    cells = []
    other = 0
    for name in names[1:]:
        if library_of(name) in {early, late}:
            keep.append(name)
            cells.append(str(name).replace('"', ""))
        else:
            other += 1
    frame = pd.read_csv(path, usecols=keep, low_memory=False)
    frame.columns = [str(c).replace('"', "") for c in frame.columns]
    return frame, cells, other


def _assign(starts, ends, values, positions):
    order = np.argsort(starts, kind="mergesort")
    starts = starts[order]
    ends = ends[order]
    values = values[order]
    valid = starts <= ends
    rejected = int((~valid).sum())
    starts, ends, values = starts[valid], ends[valid], values[valid]
    if len(starts) == 0:
        empty = np.full((len(positions), values.shape[1] if values.ndim == 2 else 0), np.nan)
        return empty, empty, np.zeros(len(positions), dtype=np.int64), rejected
    u_idx, count = unique_bins(starts, ends, positions)
    l_idx = legacy_index(starts, ends, positions)
    cn_u = np.full((len(positions), values.shape[1]), np.nan)
    cn_l = np.full_like(cn_u, np.nan)
    take_u = u_idx >= 0
    take_l = l_idx >= 0
    cn_u[take_u] = values[u_idx[take_u]]
    cn_l[take_l] = values[l_idx[take_l]]
    return cn_l, cn_u, count, rejected


def _read_cnv(path: Path, early: str, late: str):
    header = pd.read_csv(path, nrows=0)
    keep = []
    cells = []
    other = 0
    seen = set()
    for name in header.columns:
        plain = str(name).replace('"', "")
        if plain in {"chr", "start", "end"}:
            chosen = name
        elif library_of(name) in {early, late}:
            chosen = name
            cells.append(plain)
        else:
            other += 1
            continue
        if chosen not in seen:
            keep.append(chosen)
            seen.add(chosen)
    frame = pd.read_csv(path, usecols=keep, low_memory=False)
    frame.columns = [str(c).replace('"', "") for c in frame.columns]
    return frame, cells, other


def load_dna(dna_dir: Path, model: str, early: str, late: str, snps, clone_path, fraction_path):
    baf, cells, other_baf = _read_selected(dna_dir / f"{model}_snp_baf.csv", early, late)
    baf = baf.set_index(baf.columns[0])
    baf.index = baf.index.astype(str).str.replace('"', "", regex=False)
    duplicate_ids = int(baf.index.duplicated().sum())
    if duplicate_ids:
        baf = baf[~baf.index.duplicated(keep="first")]
    baf = baf.apply(pd.to_numeric, errors="coerce")
    baf = baf.reindex(snps)
    cnv, cnv_cells, other_cnv = _read_cnv(dna_dir / f"{model}_cnv.csv", early, late)
    shared = [c for c in cells if c in cnv.columns]
    missing_cnv = [c for c in cells if c not in cnv.columns]
    baf = baf[shared]
    matrix = baf.to_numpy(dtype=np.float64)
    chrom = cnv["chr"].astype(str).str.replace('"', "", regex=False).str.replace("^chr", "", regex=True)
    chrom = pd.to_numeric(chrom, errors="coerce")
    starts_all = pd.to_numeric(cnv["start"], errors="coerce").to_numpy()
    ends_all = pd.to_numeric(cnv["end"], errors="coerce").to_numpy()
    parsed = [parse_snp_id(s) for s in snps]
    snp_chr = np.array([int(c) if c and str(c).isdigit() else -1 for c, _ in parsed])
    snp_pos = np.array([p if p is not None else -1 for _, p in parsed], dtype=np.int64)
    cn_l = np.full(matrix.shape, np.nan)
    cn_u = np.full(matrix.shape, np.nan)
    multiplicity = np.zeros(len(snps), dtype=np.int64)
    rejected_bins = 0
    cell_values = cnv[shared].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    for chromosome in sorted(set(snp_chr[snp_chr > 0])):
        rows = np.flatnonzero(chrom.to_numpy() == chromosome)
        snp_ix = np.flatnonzero(snp_chr == chromosome)
        if rows.size == 0 or snp_ix.size == 0:
            continue
        leg, uni, count, rejected = _assign(
            starts_all[rows], ends_all[rows], cell_values[rows], snp_pos[snp_ix]
        )
        cn_l[snp_ix] = leg
        cn_u[snp_ix] = uni
        multiplicity[snp_ix] = count
        rejected_bins += rejected
    which = np.array([0 if library_of(c) == early else 1 for c in shared], dtype=np.int64)
    clone_info, mapping = load_clone_table(clone_path) if clone_path and Path(clone_path).exists() else (
        {"status": "unavailable", "reason": "clone table missing"}, {}
    )
    labels = np.array([mapping.get(c, "") for c in shared], dtype=object)
    qc = {
        "model": model,
        "dna_cells_early": int((which == 0).sum()),
        "dna_cells_late": int((which == 1).sum()),
        "baf_columns_other_libraries": other_baf,
        "cnv_columns_other_libraries": other_cnv,
        "cells_missing_from_cnv": len(missing_cnv),
        "duplicate_snp_ids_dropped_keep_first": duplicate_ids,
        "bins_with_start_after_end": rejected_bins,
        "snps_multiplicity_0": int((multiplicity == 0).sum()),
        "snps_multiplicity_1": int((multiplicity == 1).sum()),
        "snps_multiplicity_gt1": int((multiplicity > 1).sum()),
        "snps_legacy_assigned": int(np.isfinite(cn_l).any(axis=1).sum()) if cn_l.size else 0,
        "snps_unique_assigned": int(np.isfinite(cn_u).any(axis=1).sum()) if cn_u.size else 0,
        "assignment_differs": int((np.isfinite(cn_l).any(axis=1) != np.isfinite(cn_u).any(axis=1)).sum()),
        "clone_status": clone_info.get("status"),
        "clone_reason": clone_info.get("reason"),
    }
    # A cell is entirely unassigned when every CN entry is missing. Count SNP-level differences
    # where the two rules select a different finite vector.
    if cn_l.size:
        changed = ~np.isclose(cn_l, cn_u, equal_nan=True)
        qc["snp_cell_assignments_that_differ"] = int(changed.sum())
    dna = {
        "baf": matrix,
        "cn_original": cn_l,
        "cn_corrected": cn_u,
        "which": which,
        "labels": labels,
        "multiplicity": multiplicity,
        "cells": shared,
        "clone_info": clone_info,
    }
    del cnv, cell_values, baf
    gc.collect()
    return dna, qc, fraction_path


def _passage_fraction(baf, cn, which, drop01):
    out = {}
    for passage, key in ((0, "early"), (1, "late")):
        p, n, share, _ = allele_fraction(baf[:, which == passage], cn[:, which == passage], drop01)
        out[key] = {"p": p, "n": n, "share": share}
    return out


def _frame(snps, chrom, pos, weight, hit, estimate, cells_e, cells_l, share_e, share_l, rna_gate):
    gate = rna_gate & dna_gate(cells_e, cells_l, share_e, share_l, hit, estimate) & coordinate_mask(chrom, pos)
    data = pd.DataFrame({
        "snp": np.asarray(snps)[gate],
        "chr": chrom[gate],
        "pos": pos[gate],
        "block": (pos[gate] - 1) // 1_000_000,
        "window": (pos[gate] - 1) // 10_000_000,
        "w": weight[gate],
        "delta": estimate[gate],
    })
    return data, int(gate.sum())


def _rna_gate(stats, chrom, pos):
    early, late = stats["early"], stats["late"]
    return (
        (early["depth"] >= MIN_DEPTH)
        & (late["depth"] >= MIN_DEPTH)
        & (early["cells"] >= 8)
        & (late["cells"] >= 8)
        & (early["maxfrac"] <= 0.5)
        & (late["maxfrac"] <= 0.5)
        & np.isfinite(early["u"])
        & np.isfinite(late["u"])
        & np.isfinite(early["theta"])
        & np.isfinite(late["theta"])
        & coordinate_mask(chrom, pos)
    )


def scan_specimen(model, early, late, rna, dna, focuses):
    stats = rna["stats"]
    chrom = np.asarray(rna["chr"])
    pos = np.asarray(rna["pos"])
    # Prefer the RNA coordinate table. Fall back to ids if a coordinate is missing.
    if np.any(pos <= 0):
        parsed = [parse_snp_id(s) for s in rna["snps"]]
        missing = pos <= 0
        for i in np.flatnonzero(missing):
            c, p = parsed[i]
            if c and str(c).isdigit() and p:
                chrom[i] = int(c)
                pos[i] = int(p)
    weight = np.minimum(stats["early"]["depth"], stats["late"]["depth"])
    rna_delta = stats["early"]["u"] - stats["late"]["u"]
    rna_ok = _rna_gate(stats, chrom, pos)
    modes = {}
    kept = {}
    focus_rows = []
    for mode, cn, drop in (
        ("original", dna["cn_original"], False),
        ("corrected", dna["cn_corrected"], True),
    ):
        frac = _passage_fraction(dna["baf"], cn, dna["which"], drop)
        estimate = squared_change(frac["early"]["p"], frac["late"]["p"])
        hit = np.isfinite(cn).any(axis=1) if cn.size else np.zeros(len(chrom), dtype=bool)
        frame, n_kept = _frame(
            rna["snps"], chrom, pos, weight, hit, estimate,
            frac["early"]["n"], frac["late"]["n"],
            frac["early"]["share"], frac["late"]["share"], rna_ok,
        )
        windows = window_table(frame)
        windows.insert(0, "model", model)
        windows.insert(1, "mode", mode)
        for spec in focuses:
            if spec["model"] != model:
                continue
            lo = float(spec["start"]) * 1_000_000
            hi = float(spec["end"]) * 1_000_000
            region = frame[(frame["chr"] == int(spec["chr"])) & (frame["pos"] > lo) & (frame["pos"] <= hi)].copy()
            summary = region_summary(region)
            rna_region_snps = rna_ok & (chrom == int(spec["chr"])) & (pos > lo) & (pos <= hi)
            rna_by_pos = {}
            for chromosome, position, value in zip(chrom, pos, rna_delta):
                if chromosome == int(spec["chr"]) and lo < position <= hi:
                    rna_by_pos.setdefault((int(chromosome), int(position)), value)
            if not region.empty:
                region["delta"] = [rna_by_pos.get((int(c), int(p)), np.nan) for c, p in zip(region["chr"], region["pos"])]
                rna_summary = region_summary(region)
            else:
                rna_summary = {"n": 0, "blocks": 0, "estimate": None, "lo": None, "hi": None}
            focus_rows.append({
                "model": model,
                "mode": mode,
                "chr": int(spec["chr"]),
                "start": float(spec["start"]),
                "end": float(spec["end"]),
                "dna_n": summary["n"],
                "dna_blocks": summary["blocks"],
                "dna": summary["estimate"],
                "dna_lo": summary["lo"],
                "dna_hi": summary["hi"],
                "dna_large": summary["large"],
                "rna_n": rna_summary["n"],
                "rna": rna_summary["estimate"],
                "rna_lo": rna_summary["lo"],
                "rna_hi": rna_summary["hi"],
                "rna_only_snps": int(rna_region_snps.sum()),
            })
        modes[mode] = windows
        kept[mode] = n_kept
        del frac, estimate, frame
        gc.collect()
    windows = pd.concat(modes.values(), ignore_index=True)
    return windows, pd.DataFrame(focus_rows), {
        "rna_cells_early": stats["early"]["n_cells"],
        "rna_cells_late": stats["late"]["n_cells"],
        "ref_above_depth": int(stats["early"]["ref_above_depth"] + stats["late"]["ref_above_depth"]),
        "rna_gate_snps": int(rna_ok.sum()),
        "snps_original": kept["original"],
        "snps_corrected": kept["corrected"],
        "duplicate_rna_snp_ids": int(pd.Index(rna["snps"]).duplicated().sum()),
        "positions_outside_grch37_autosomes": int((~coordinate_mask(chrom, pos) & (pos > 0)).sum()),
    }
