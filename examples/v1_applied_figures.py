"""Figures and median tables for the V1 applied audit.

Reads ``v1_applied_results.json``. Does not refit any model. Summaries in
that file are medians across seeds. This script uses the same median.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "v1_applied_results.json"
OUT = ROOT / "figures"


def _median(rows, method, key):
    values = [row[key] for row in rows if row.get("method") == method and isinstance(row.get(key), (int, float))]
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _write_csv(path, fieldnames, records):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def main():
    document = json.loads(SOURCE.read_text())
    OUT.mkdir(exist_ok=True)
    hypothesis_a = document["hypothesis_a"]["rows"]
    depth_records = []
    for signal in ("shared", "opposite_half"):
        for rna_depth in (1, 2, 5, 20):
            chosen = [
                row for row in hypothesis_a
                if row.get("signal") == signal
                and row.get("dna_depth") == 30
                and row.get("rna_depth") == rna_depth
                and row.get("keep_probability") == 1.0
            ]
            for method in ("plugin", "nearest_centroid", "pooled_binomial", "logistic", "v1_gibbs"):
                depth_records.append({
                    "signal": signal,
                    "rna_depth": rna_depth,
                    "method": method,
                    "n": sum(row.get("method") == method for row in chosen),
                    "accuracy": _median(chosen, method, "accuracy"),
                    "macro_f1": _median(chosen, method, "macro_f1"),
                    "adjusted_rand_index": _median(chosen, method, "adjusted_rand_index"),
                    "rare_recall": _median(chosen, method, "rare_recall"),
                    "brier": _median(chosen, method, "brier"),
                })
    sparsity_records = []
    for signal in ("shared", "opposite_half"):
        for rna_depth, keep in ((1, 0.25), (2, 0.25), (2, 0.05)):
            chosen = [
                row for row in hypothesis_a
                if row.get("signal") == signal
                and row.get("dna_depth") == 30
                and row.get("rna_depth") == rna_depth
                and row.get("keep_probability") == keep
            ]
            for method in ("plugin", "pooled_binomial", "logistic", "v1_gibbs"):
                sparsity_records.append({
                    "signal": signal,
                    "rna_depth": rna_depth,
                    "keep_probability": keep,
                    "method": method,
                    "n": sum(row.get("method") == method for row in chosen),
                    "accuracy": _median(chosen, method, "accuracy"),
                    "macro_f1": _median(chosen, method, "macro_f1"),
                    "adjusted_rand_index": _median(chosen, method, "adjusted_rand_index"),
                    "rare_recall": _median(chosen, method, "rare_recall"),
                })
    selection_records = []
    for name in ("all8", "top2"):
        chosen = [row for row in document["hypothesis_a"]["selection_rows"] if row.get("selection") == name]
        for method in ("plugin", "nearest_centroid", "pooled_binomial", "logistic", "v1_gibbs"):
            selection_records.append({
                "selection": name,
                "method": method,
                "n": sum(row.get("method") == method for row in chosen),
                "accuracy": _median(chosen, method, "accuracy"),
                "macro_f1": _median(chosen, method, "macro_f1"),
                "adjusted_rand_index": _median(chosen, method, "adjusted_rand_index"),
                "rare_precision": _median(chosen, method, "rare_precision"),
                "rare_recall": _median(chosen, method, "rare_recall"),
                "frequency_l1": _median(chosen, method, "frequency_l1"),
                "brier": _median(chosen, method, "brier"),
            })
    joint_records = []
    for rna_depth in (1, 5, 20):
        for sigma in (0.25, 1.0, 2.5):
            chosen = [
                row for row in document["hypothesis_b"]["rows"]
                if row.get("rna_depth") == rna_depth and row.get("sigma") == sigma and "accuracy" in row
            ]
            for method in ("plugin", "dosage_em", "product_em"):
                joint_records.append({
                    "rna_depth": rna_depth,
                    "sigma": sigma,
                    "method": method,
                    "n": sum(row.get("method") == method for row in chosen),
                    "accuracy": _median(chosen, method, "accuracy"),
                    "macro_f1": _median(chosen, method, "macro_f1"),
                    "adjusted_rand_index": _median(chosen, method, "adjusted_rand_index"),
                    "hungarian_accuracy": _median(chosen, method, "hungarian_accuracy"),
                })
    separation_records = []
    for separation in (0.02, 0.1, 0.3):
        chosen = [row for row in document["hypothesis_d"]["separation_rows"] if row.get("separation") == separation]
        for method in ("plugin", "v1_gibbs", "logistic"):
            separation_records.append({
                "separation": separation,
                "method": method,
                "n": sum(row.get("method") == method for row in chosen),
                "accuracy": _median(chosen, method, "accuracy"),
                "macro_f1": _median(chosen, method, "macro_f1"),
                "adjusted_rand_index": _median(chosen, method, "adjusted_rand_index"),
                "brier": _median(chosen, method, "brier"),
            })
    phasing_records = []
    for rna_depth in (2, 10, 30):
        for extra_flip in (0.0, 0.25):
            chosen = [
                row for row in document["hypothesis_e"]["rows"]
                if row.get("rna_depth") == rna_depth and row.get("extra_flip") == extra_flip
            ]
            for method in ("symmetric", "correlation", "random", "truth", "unphased"):
                phasing_records.append({
                    "rna_depth": rna_depth,
                    "extra_flip": extra_flip,
                    "method": method,
                    "n": sum(row.get("method") == method for row in chosen),
                    "accuracy": _median(chosen, method, "accuracy"),
                    "macro_f1": _median(chosen, method, "macro_f1"),
                    "brier": _median(chosen, method, "brier"),
                    "final_log_likelihood": _median(chosen, method, "final_log_likelihood"),
                    "n_iterations": _median(chosen, method, "n_iterations"),
                })

    _write_csv(OUT / "depth_medians.csv", list(depth_records[0]), depth_records)
    _write_csv(OUT / "sparsity_medians.csv", list(sparsity_records[0]), sparsity_records)
    _write_csv(OUT / "selection_medians.csv", list(selection_records[0]), selection_records)
    _write_csv(OUT / "joint_medians.csv", list(joint_records[0]), joint_records)
    _write_csv(OUT / "separation_medians.csv", list(separation_records[0]), separation_records)
    _write_csv(OUT / "phasing_medians.csv", list(phasing_records[0]), phasing_records)

    colors = {
        "plugin": "#0072B2",
        "nearest_centroid": "#009E73",
        "pooled_binomial": "#D55E00",
        "logistic": "#CC79A7",
        "v1_gibbs": "#000000",
        "dosage_em": "#E69F00",
        "product_em": "#56B4E9",
        "symmetric": "#D55E00",
        "correlation": "#0072B2",
        "random": "#009E73",
        "truth": "#000000",
        "unphased": "#999999",
    }

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    for axis, signal, title in zip(axes, ("shared", "opposite_half"), ("Shared allele frequency", "Opposite halves")):
        for method in ("plugin", "pooled_binomial", "logistic", "v1_gibbs"):
            subset = [row for row in depth_records if row["signal"] == signal and row["method"] == method]
            axis.plot(
                [row["rna_depth"] for row in subset],
                [row["accuracy"] for row in subset],
                marker="o",
                color=colors[method],
                label=method,
            )
        axis.set_xscale("log")
        axis.set_xticks([1, 2, 5, 20])
        axis.set_xticklabels(["1", "2", "5", "20"])
        axis.set_xlabel("RNA allele depth")
        axis.set_title(title)
        axis.set_ylim(0.4, 1.02)
        axis.axhline(0.5, color="#bbbbbb", linewidth=0.8)
    axes[0].set_ylabel("Median accuracy")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_by_depth.png", dpi=200)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(4.6, 3.4))
    for method in ("plugin", "v1_gibbs", "logistic"):
        subset = [row for row in separation_records if row["method"] == method]
        axis.plot(
            [row["separation"] for row in subset],
            [row["accuracy"] for row in subset],
            marker="o",
            color=colors[method],
            label=method,
        )
    axis.set_xlabel("Allele-frequency separation from 0.5")
    axis.set_ylabel("Median accuracy")
    axis.set_ylim(0.4, 1.02)
    axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "separation.png", dpi=200)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(5.2, 3.4))
    methods = ["symmetric", "unphased", "correlation", "random", "truth"]
    chosen = [row for row in phasing_records if row["rna_depth"] == 10 and row["extra_flip"] == 0.0]
    order = {method: index for index, method in enumerate(methods)}
    chosen = sorted(chosen, key=lambda row: order[row["method"]])
    axis.bar(
        [row["method"] for row in chosen],
        [row["accuracy"] for row in chosen],
        color=[colors[row["method"]] for row in chosen],
    )
    axis.set_ylabel("Median accuracy")
    axis.set_ylim(0, 1.05)
    axis.set_title("RNA depth 10, no extra flip")
    fig.tight_layout()
    fig.savefig(OUT / "phasing_initialization.png", dpi=200)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(5.4, 3.4))
    sigmas = [0.25, 1.0, 2.5]
    width = 0.25
    positions = np.arange(len(sigmas))
    for offset, method in zip((-width, 0.0, width), ("plugin", "dosage_em", "product_em")):
        subset = [
            row for row in joint_records
            if row["rna_depth"] == 1 and row["method"] == method
        ]
        subset = sorted(subset, key=lambda row: row["sigma"])
        axis.bar(positions + offset, [row["accuracy"] for row in subset], width=width, color=colors[method], label=method)
    axis.set_xticks(positions)
    axis.set_xticklabels(["0.25", "1", "2.5"])
    axis.set_xlabel("Expression noise sigma")
    axis.set_ylabel("Median accuracy")
    axis.set_ylim(0, 1.05)
    axis.set_title("RNA allele depth 1")
    axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "joint_depth1.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
