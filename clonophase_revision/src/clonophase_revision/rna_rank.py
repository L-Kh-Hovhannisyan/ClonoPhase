"""RNA ranking, passage-label permutation, and focus-region resampling.

The numerical path follows the archived comparison and audit scripts, including
the random-number order. Thresholds and the 10 percent budget are unchanged.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score

from . import N_RESAMPLE, RANK_SEED, SUBSAMPLE_SEED
from .aggregate import jackknife


MODELS = [
    ("SA1035", "SA1035X6XB03216", "SA1035X7XB03502"),
    ("SA609", "SA609X3XB01584", "SA609X10XB02454"),
    ("SA535", "SA535X5XB02895", "SA535X6XB03099"),
    ("SA604", "SA604X6XB01979", "SA604X7XB02089"),
]
SCORE_NAMES = ["S", "T", "raw", "F2", "absolute", "equalcell"]


def _attr(text, key):
    token = f'{key} "'
    start = text.find(token)
    if start < 0:
        return ""
    start += len(token)
    end = text.find('"', start)
    return text[start:end]


def load_genes(gtf: Path):
    rows = []
    opener = gzip.open if str(gtf).endswith(".gz") else open
    with opener(gtf, "rt") as handle:
        for line in handle:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue
            if 'gene_type "protein_coding"' not in parts[8]:
                continue
            chrom = parts[0].replace("chr", "")
            if not chrom.isdigit():
                continue
            rows.append((int(chrom), int(parts[3]), int(parts[4]), _attr(parts[8], "gene_name")))
    return rows


def assign_genes(chrom, pos, genes):
    """Exact closed overlap. More than one protein-coding symbol is ambiguous."""
    labels = []
    ambiguous = []
    by_chrom = {}
    for chromosome, start, end, name in genes:
        by_chrom.setdefault(chromosome, []).append((start, end, name))
    for chromosome, position in zip(chrom, pos):
        hits = []
        for start, end, name in by_chrom.get(int(chromosome), []):
            if start <= int(position) <= end and name not in hits:
                hits.append(name)
        if len(hits) == 1:
            labels.append(hits[0])
        elif len(hits) == 0:
            labels.append("")
        else:
            labels.append("")
            ambiguous.append({"chr": int(chromosome), "pos": int(position), "genes": ";".join(hits)})
    return np.array(labels, dtype=object), ambiguous


def _moments(depth, centred):
    return sparse.vstack([depth, depth.power(2), centred, centred.power(2)]).tocsr()


def _u_statistic(stacked):
    n, n2, s, s2 = np.split(np.asarray(stacked, dtype=float), 4, axis=0)
    return np.divide(s * s - s2, n * n - n2, out=np.full_like(n, np.nan), where=n * n > n2)


def _proportion(stacked):
    n, _, s, _ = np.split(np.asarray(stacked, dtype=float), 4, axis=0)
    return np.divide(s, n, out=np.full_like(n, np.nan), where=n > 0)


def _load_model(model, early_lib, late_lib, matrix_root, allele_csv, total_csv):
    if model == "SA604":
        total = pd.read_csv(total_csv, index_col=0)
        ref = pd.read_csv(allele_csv, index_col=0).loc[total.index, total.columns]
        libraries = total.columns.str.split("_").str[0].to_numpy()
        if not np.isin(libraries, [early_lib, late_lib]).all():
            raise RuntimeError("SA604 RNA contains a library outside the two passages")
        early = libraries == early_lib
        depth_values = total.to_numpy(dtype=float)
        centred_values = ref.to_numpy(dtype=float) - 0.5 * depth_values
        depth = sparse.csr_matrix(depth_values)
        centred = sparse.csr_matrix(centred_values)
        ident = total.index.to_series().astype(str).str.split("_", expand=True)
        chrom = pd.to_numeric(ident[0], errors="coerce").to_numpy()
        pos = ident[1].to_numpy(dtype=np.int64)
        del total, ref, depth_values, centred_values
    else:
        blob = np.load(Path(matrix_root) / model / "counts.npz")
        barcodes = (Path(matrix_root) / model / "barcodes.txt").read_text().splitlines()
        libraries = np.array([item.split("_", 1)[0] for item in barcodes])
        keep = np.isin(libraries, [early_lib, late_lib])
        early = libraries[keep] == early_lib
        shape = tuple(int(x) for x in blob["shape"])

        def matrix(prefix):
            return sparse.csr_matrix(
                (blob[f"{prefix}_data"], blob[f"{prefix}_indices"], blob[f"{prefix}_indptr"]),
                shape=shape, dtype=float,
            )[:, keep]

        depth = matrix("dp")
        centred = matrix("ref") - 0.5 * depth
        chrom = np.asarray(blob["contig"])
        pos = np.asarray(blob["pos"], dtype=np.int64)
    return depth, centred, chrom, pos, early


def _logo_rows(model, chrom, pos, weight, observed, sims, genes):
    labels, ambiguous = assign_genes(chrom, pos, genes)
    blocks = (np.asarray(pos) - 1) // 1_000_000
    names = [name for name in pd.unique(labels) if name]
    rows = []

    def weighted(values, mask, gene_equal=False):
        if gene_equal:
            pieces = []
            for name in names:
                finite = mask & (labels == name) & np.isfinite(values) & np.isfinite(weight) & (weight > 0)
                if not np.any(finite):
                    continue
                pieces.append(float(np.average(values[finite], weights=weight[finite])))
            return float(np.mean(pieces)) if pieces else np.nan
        finite = mask & np.isfinite(values) & np.isfinite(weight) & (weight > 0)
        if not np.any(finite) or weight[finite].sum() <= 0:
            return np.nan
        return float(np.average(values[finite], weights=weight[finite]))

    def resample_interval(mask, gene_equal=False):
        draws = np.array([
            weighted(sims[:, column], mask, gene_equal) for column in range(sims.shape[1])
        ], dtype=float)
        finite = draws[np.isfinite(draws)]
        if finite.size < 20:
            return None, None, int(finite.size)
        low, high = np.percentile(finite, [2.5, 97.5])
        return float(low), float(high), int(finite.size)

    panels = [("(all)", np.ones(len(pos), dtype=bool), False)]
    for name in names:
        panels.append((f"drop:{name}", labels != name, False))
    panels.append(("equal_gene_weights", labels != "", True))
    archived = (np.asarray(chrom) == 11) & (np.asarray(pos) >= 130029457) & (np.asarray(pos) <= 130080271)
    if np.any(archived):
        panels.append(("ST14_archived_interval_only", archived, False))
        panels.append(("without_ST14_archived_interval", ~archived, False))
    total_weight = float(weight[np.isfinite(weight)].sum())
    for name, mask, gene_equal in panels:
        point = weighted(observed, mask, gene_equal)
        if gene_equal:
            from scipy import stats
            loo = np.asarray([weighted(observed, labels != gene, True) for gene in names], dtype=float)
            loo = loo[np.isfinite(loo)]
            lo = hi = None
            n_blocks = int(len(loo))
            if len(loo) >= 4 and np.isfinite(point):
                se = float(np.sqrt((len(loo) - 1) / len(loo) * np.sum((loo - loo.mean()) ** 2)))
                tcrit = float(stats.t.ppf(0.975, len(loo) - 1))
                lo, hi = float(point - tcrit * se), float(point + tcrit * se)
        else:
            summary = jackknife(observed[mask], weight[mask], blocks[mask]) if np.any(mask) else {
                "lo": None, "hi": None, "blocks": 0
            }
            lo, hi = summary["lo"], summary["hi"]
            n_blocks = int(summary["blocks"])
        low, high, valid = resample_interval(mask, gene_equal)
        kept_weight = float(weight[mask & np.isfinite(weight)].sum()) if np.any(mask) else 0.0
        rows.append({
            "model": model,
            "panel": name,
            "snps": int(np.sum(mask)),
            "genes": int(len({gene for gene in labels[mask] if gene})),
            "blocks": n_blocks,
            "weight_share_kept": kept_weight / total_weight if total_weight else np.nan,
            "unassigned_snps": int(np.sum(labels == "")),
            "delta": point,
            "block_or_gene_lo": lo,
            "block_or_gene_hi": hi,
            "resample_lo": low,
            "resample_hi": high,
            "resample_finite": valid,
            "interval_kind": "gene_jackknife" if gene_equal else "block_jackknife",
        })
    for item in ambiguous:
        item["model"] = model
    return rows, ambiguous


def reproduce(matrix_root, evaluation_windows, allele_csv, total_csv, gencode, outdir: Path, archived=None):
    outdir.mkdir(parents=True, exist_ok=True)
    windows = pd.read_csv(evaluation_windows).query("min_depth == 20")
    rng = np.random.default_rng(RANK_SEED)
    genes = load_genes(Path(gencode)) if gencode and Path(gencode).exists() else []
    rank_rows = []
    perm_rows = []
    focus_rows = []
    logo_rows = []
    ambiguous_rows = []
    checks = []
    for model, early_lib, late_lib in MODELS:
        depth, centred, chrom, pos, early = _load_model(
            model, early_lib, late_lib, matrix_root, allele_csv, total_csv
        )
        chrom = pd.to_numeric(pd.Series(np.asarray(chrom)), errors="coerce").to_numpy()
        pos = pd.to_numeric(pd.Series(np.asarray(pos)), errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
        window_start = (pos - 1) // 10_000_000 * 10
        ok = (chrom > 0) & (chrom <= 22)
        weights = np.full(len(chrom), np.inf)
        for group in (early, ~early):
            block = depth[:, group]
            n = np.asarray(block.sum(axis=1)).ravel()
            covered = block.copy()
            covered.data = (covered.data > 0).astype(float)
            n_cells = np.asarray(covered.sum(axis=1)).ravel()
            mx = np.zeros(block.shape[0])
            csr = block.tocsr()
            for i in range(csr.shape[0]):
                sl = csr.data[csr.indptr[i]:csr.indptr[i + 1]]
                if sl.size:
                    mx[i] = sl.max()
            weights = np.minimum(weights, n)
            ok &= (n >= 20) & (n_cells >= 8) & (mx <= n * 0.5)
        table = windows[windows.model == model].reset_index(drop=True)
        indexer = pd.MultiIndex.from_frame(table[["chr", "start"]]).get_indexer(
            pd.MultiIndex.from_arrays([chrom, window_start])
        )
        if model == "SA1035":
            focus = (chrom == 11) & (pos > 125e6) & (pos <= 135.5e6)
        elif model == "SA609":
            focus = (chrom == 12) & (pos > 120e6) & (pos <= 130e6)
        else:
            focus = np.zeros(len(chrom), dtype=bool)
        use = ok & ((indexer >= 0) | focus)
        chrom, pos, indexer, weights, depth, centred, focus = [
            value[use] for value in (chrom, pos, indexer, weights, depth, centred, focus)
        ]
        in_window = indexer >= 0
        design = sparse.csr_matrix(
            (weights[in_window], (indexer[in_window], np.flatnonzero(in_window))),
            shape=(len(table), len(weights)),
        )
        design = sparse.diags(1 / np.asarray(design.sum(axis=1)).ravel()) @ design
        moments = _moments(depth, centred)
        total = np.asarray(moments.sum(axis=1))
        early = np.asarray(early)
        # `early` was not row-filtered; cell axis is unchanged.
        observed_stack = moments @ early.astype(float)
        late_stack = total.ravel() - observed_stack
        observed = (_u_statistic(observed_stack) - _u_statistic(late_stack)).ravel()
        proportion_early = _proportion(observed_stack).ravel()
        proportion_late = _proportion(late_stack).ravel()
        raw = (proportion_early - proportion_late) ** 2
        read_var = (0.25 - proportion_early ** 2) / (np.split(observed_stack, 4)[0].ravel() - 1)
        read_var_late = (0.25 - proportion_late ** 2) / (np.split(late_stack, 4)[0].ravel() - 1)
        transition = (
            _u_statistic(observed_stack) + _u_statistic(late_stack) - 2 * proportion_early * proportion_late
        ).ravel()
        inverse = depth.copy()
        inverse.data = 1.0 / inverse.data
        equal_moments = _moments(depth.sign(), centred.multiply(inverse))
        equal_early = np.asarray(equal_moments @ early.astype(float))
        equal_late = np.asarray(equal_moments.sum(axis=1)).ravel() - equal_early
        equal = (
            _u_statistic(equal_early) + _u_statistic(equal_late)
            - 2 * _proportion(equal_early).ravel() * _proportion(equal_late).ravel()
        ).ravel()
        signed = design @ observed
        values = {
            "S": np.asarray(design @ np.abs(observed)).ravel(),
            "T": np.asarray(design @ transition).ravel(),
            "raw": np.asarray(design @ raw).ravel(),
            "F2": np.asarray(design @ (raw - read_var - read_var_late)).ravel(),
            "absolute": np.asarray(design @ np.sqrt(raw)).ravel(),
            "equalcell": np.asarray(design @ equal).ravel(),
        }
        for name, column in values.items():
            table[name] = column
        if "mean_abs_snp" in table:
            err = float(np.nanmax(np.abs(table["S"] - table["mean_abs_snp"])))
            checks.append({"model": model, "item": "S_versus_mean_abs_snp", "max_abs_diff": err, "pass": err < 1e-8})
        if "transition2" in table:
            err = float(np.nanmax(np.abs(table["T"] - table["transition2"])))
            checks.append({"model": model, "item": "T_versus_transition2", "max_abs_diff": err, "pass": err < 1e-8})
        for subset, group in [("full", table)] + ([("omit6_15", table[~table.chr.isin([6, 15])])] if model == "SA609" else []):
            for target in ["DNA_large", "DNA_large15"]:
                if target not in group or not group[target].any():
                    continue
                budget = int(np.ceil(len(group) * 0.1))
                labels = group[target].to_numpy()
                for name in SCORE_NAMES:
                    best = group.nlargest(budget, name)
                    rank_rows.append({
                        "model": model, "subset": subset, "target": target, "method": name,
                        "windows": len(group), "positives": int(labels.sum()), "budget": budget,
                        "AP": float(average_precision_score(labels, group[name])),
                        "hits": int(best[target].sum()),
                        "overlap_with_T": int(len(set(best.index) & set(group.nlargest(budget, "T").index))),
                        "rho_T": float(group[name].corr(group["T"], method="spearman")),
                    })
        if model in {"SA1035", "SA609"} and focus.any():
            focus_moments = _moments(depth[focus], centred[focus])
            sims = 0
            for group, sign in ((early, 1), (~early, -1)):
                n_cells = int(group.sum())
                block = focus_moments[:, group]
                draws = []
                for _ in range(30):
                    picks = rng.multinomial(n_cells, np.ones(n_cells) / n_cells, size=100).T
                    draws.append(_u_statistic(block @ picks))
                sims = sims + sign * np.hstack(draws)
            point = float(np.average(observed[focus], weights=weights[focus]))
            finite = sims[:, np.isfinite(sims).all(axis=0)]
            # The archived interval uses every column, including the way NaNs are skipped
            # inside the weighted average of each draw. Recompute draw-wise.
            draw_mean = np.array([
                np.average(sims[:, column], weights=weights[focus]) for column in range(sims.shape[1])
            ], dtype=float)
            low, high = np.nanpercentile(draw_mean, [2.5, 97.5])
            focus_rows.append({
                "model": model, "panel": "all", "snps": int(focus.sum()),
                "delta": point, "resample_lo": float(low), "resample_hi": float(high),
                "finite": int(np.isfinite(draw_mean).sum()),
            })
            if genes:
                extra, ambiguous = _logo_rows(
                    model, chrom[focus], pos[focus], weights[focus], observed[focus], sims, genes
                )
                for row in extra:
                    row["region"] = "chr11:125-135.5" if model == "SA1035" else "chr12:120-130"
                logo_rows.extend(extra)
                ambiguous_rows.extend(ambiguous)
            del finite
        # 500 permutations of the whole-cell passage label, preserving the early count.
        def score_matrix(assignments):
            early_stack = moments @ assignments
            late_stack = total - early_stack
            du = _u_statistic(early_stack) - _u_statistic(late_stack)
            prop_e = _proportion(early_stack)
            prop_l = _proportion(late_stack)
            raw_p = (prop_e - prop_l) ** 2
            f2 = raw_p - (0.25 - prop_e ** 2) / (np.split(early_stack, 4)[0] - 1)
            f2 = f2 - (0.25 - prop_l ** 2) / (np.split(late_stack, 4)[0] - 1)
            transition_p = _u_statistic(early_stack) + _u_statistic(late_stack) - 2 * prop_e * prop_l
            return np.stack([
                np.asarray(design @ np.abs(du)),
                np.asarray(np.abs(design @ du)),
                np.asarray(design @ transition_p),
                np.asarray(design @ raw_p),
                np.asarray(design @ np.sqrt(raw_p)),
                np.asarray(design @ f2),
            ], axis=0)

        chunks = []
        for _ in range(20):
            draws = np.stack([rng.permutation(early) for _ in range(25)], axis=1).astype(float)
            chunks.append(score_matrix(draws))
        permuted = np.concatenate(chunks, axis=2)
        observed_scores = score_matrix(early.astype(float)[:, None])[:, :, 0]
        valid = np.all(np.isfinite(permuted[0]), axis=0)
        y = table["DNA_large"].to_numpy()
        budget = int(np.ceil(len(y) * 0.1))
        names = ["mean_abs_snp", "abs_delta", "transition2", "raw", "absolute", "F2"]
        for index, name in enumerate(names):
            observed_hits = int(y[np.argsort(-observed_scores[index])[:budget]].sum())
            null = permuted[index][:, valid]
            null_hits = np.array([y[np.argsort(-column)[:budget]].sum() for column in null.T])
            perm_rows.append({
                "model": model, "subset": "full", "score": name, "windows": len(y),
                "positives": int(y.sum()), "budget": budget,
                "AP": float(average_precision_score(y, observed_scores[index])),
                "hits": observed_hits, "draws": int(valid.sum()),
                "mean_perm_hits": float(null_hits.mean()),
                "mean_perm_AP": float(np.mean([average_precision_score(y, column) for column in null.T])),
            })
        del depth, centred, moments, permuted, chunks
        if model == "SA535":
            # The archived subsample generator is advanced only after all four models
            # in the original script. It is not required for the reported hit totals.
            pass
    ranking = pd.DataFrame(rank_rows)
    permutations = pd.DataFrame(perm_rows)
    ranking.to_csv(outdir / "ranking.csv", index=False)
    permutations.to_csv(outdir / "permutations.csv", index=False)
    pd.DataFrame(focus_rows).to_csv(outdir / "focus_resample.csv", index=False)
    pd.DataFrame(logo_rows).to_csv(outdir / "leave_one_gene_out.csv", index=False)
    pd.DataFrame(ambiguous_rows).to_csv(outdir / "ambiguous_snps.csv", index=False)
    pd.DataFrame(checks).to_csv(outdir / "rna_reproduction_checks.csv", index=False)
    # The subsample seed is retained so a later draw cannot silently reuse RANK_SEED.
    _ = np.random.default_rng(SUBSAMPLE_SEED)
    return ranking, permutations
