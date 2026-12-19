"""One-command revision run. Paths come from the config file, not from this module."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import resource
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from . import __version__
from .dna import load_dna, load_rna_csv, load_rna_npz, scan_specimen
from .expression import (
    FOCUS, ISGS, MARKERS_CODE, SCORE_SETS, compare_stored, hallmark_membership,
    load_hallmark, stream_specimen, summarise,
)
from .external import patient_table, write_note
from .rna_rank import reproduce

CONTROLS = {"SA1035": (188, 8), "SA609": (115, 29), "SA604": (118, 5), "SA535": (63, 12)}
SERIES = {
    "SA1035": ["SA1035X4XB02879", "SA1035X5XB03021", "SA1035X6XB03216", "SA1035X7XB03502"],
    "SA609": ["SA609X3XB01584", "SA609X6XB01899", "SA609X10XB02454"],
    "SA535": ["SA535X5XB02895", "SA535X6XB03099"],
    "SA604": ["SA604X6XB01979", "SA604X7XB02089"],
}
PASSAGE = {
    "SA1035X4XB02879": "X4", "SA1035X5XB03021": "X5", "SA1035X6XB03216": "X6", "SA1035X7XB03502": "X7",
    "SA609X3XB01584": "X3", "SA609X6XB01899": "X6", "SA609X10XB02454": "X10",
    "SA535X5XB02895": "X5", "SA535X6XB03099": "X6",
    "SA604X6XB01979": "X6", "SA604X7XB02089": "X7",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _inventory_row(model, passage, modality, path, assembly, source):
    path = Path(path)
    return {
        "model": model, "passage": passage, "modality": modality,
        "file": str(path), "assembly": assembly,
        "size": path.stat().st_size if path.exists() else 0,
        "sha256": _sha256(path) if path.exists() and path.is_file() else "",
        "availability": "present" if path.exists() else "absent",
        "source": source,
    }


def _diff(rows, **item):
    rows.append(item)


def run(config_path: Path, outdir: Path):
    started = time.perf_counter()
    outdir.mkdir(parents=True, exist_ok=True)
    log = (outdir / "run.log").open("w")

    def say(message):
        print(message, flush=True)
        log.write(message + "\n")
        log.flush()

    cfg = yaml.safe_load(Path(config_path).read_text())
    (outdir / "config.used.yaml").write_text(Path(config_path).read_text())
    say(f"clonophase_revision {__version__}")
    inventory = []
    missing = []
    for model, spec in cfg["models"].items():
        for kind, filename in (("BAF", f"{model}_snp_baf.csv"), ("CNV", f"{model}_cnv.csv")):
            path = Path(cfg["dna_dir"]) / filename
            inventory.append(_inventory_row(model, f"{spec['early']}/{spec['late']}", kind, path, "GRCh37", "Zenodo 10.5281/zenodo.7517412 scdna_data.tar.gz"))
            if not path.exists():
                missing.append({"model": model, "name": filename, "role": "per-cell DNA", "source": "scdna_data_availability"})
        rna_kind = spec["rna"]
        if rna_kind == "npz":
            folder = Path(cfg["rna_matrix_root"]) / model
            for name in ("counts.npz", "barcodes.txt", "snps.txt"):
                inventory.append(_inventory_row(model, f"{spec['early']}/{spec['late']}", "RNA", folder / name, "GRCh37", "local RNA matrix cache"))
        else:
            inventory.append(_inventory_row(model, spec["early"] + "/" + spec["late"], "RNA_total", cfg["sa604_total"], "GRCh37", "SA604 validation zip extracted CSV"))
            inventory.append(_inventory_row(model, spec["early"] + "/" + spec["late"], "RNA_allele", cfg["sa604_allele"], "GRCh37", "SA604 validation zip extracted CSV"))
    for label, key, assembly in (
        ("gencode", "gencode", "GRCh37"),
        ("evaluation_windows", "evaluation_windows", "GRCh37"),
        ("focus_windows", "focus_windows", "GRCh37"),
        ("hallmark", "hallmark", ""),
        ("cell_summary", "cell_summary", ""),
        ("expression_tar", "expression_tar", ""),
        ("kim_ena", "kim_ena", ""),
    ):
        if cfg.get(key):
            inventory.append(_inventory_row("", "", label, cfg[key], assembly, "local"))
            if not Path(cfg[key]).exists():
                missing.append({"model": "", "name": str(cfg[key]), "role": label, "source": "config"})
    for name, role in (
        ("GO gene sets", "not present locally; enrichment not run"),
        ("KEGG gene sets", "not present locally; enrichment not run"),
        ("Reactome gene sets", "not present locally; enrichment not run"),
        ("Kim allele-specific DNA and RNA REF/total", "not in SRP114962 filereport; not downloaded"),
    ):
        missing.append({"model": "", "name": name, "role": role, "source": "absent"})
    pd.DataFrame(inventory).to_csv(outdir / "inventory.csv", index=False)
    pd.DataFrame(missing).to_csv(outdir / "missing_inputs.tsv", sep="\t", index=False)

    say("RNA ranking and focus resampling")
    reproduce(
        cfg["rna_matrix_root"], cfg["evaluation_windows"], cfg.get("sa604_allele"),
        cfg.get("sa604_total"), cfg.get("gencode"), outdir,
    )
    gc.collect()

    say("DNA original and corrected scans")
    windows = []
    focuses = []
    qc_rows = []
    for model, spec in cfg["models"].items():
        say(f"  {model}")
        if spec["rna"] == "npz":
            rna = load_rna_npz(Path(cfg["rna_matrix_root"]) / model, spec["early"], spec["late"])
        else:
            rna = load_rna_csv(cfg["sa604_allele"], cfg["sa604_total"], spec["early"], spec["late"])
        clone = Path(cfg["clone_dir"]) / f"{model}_cell_clones.csv.gz"
        dna, qc, _ = load_dna(Path(cfg["dna_dir"]), model, spec["early"], spec["late"], rna["snps"], clone, cfg.get("fractions"))
        part, focus, rna_qc = scan_specimen(model, spec["early"], spec["late"], rna, dna, cfg["focus"])
        qc.update(rna_qc)
        qc["role"] = spec.get("role", "")
        windows.append(part)
        focuses.append(focus)
        qc_rows.append(qc)
        del rna, dna, part, focus
        gc.collect()
    window_table = pd.concat(windows, ignore_index=True)
    focus_table = pd.concat(focuses, ignore_index=True)
    qc_table = pd.DataFrame(qc_rows)
    window_table.to_csv(outdir / "windows.csv", index=False)
    focus_table.to_csv(outdir / "focus_regions.csv", index=False)
    qc_table.to_csv(outdir / "qc_summary.csv", index=False)

    diffs = []
    stored_windows = pd.read_csv(cfg["evaluation_windows"]).query("min_depth == 20 and weight == 'fixed_depth' and rna_estimator == 'cross_cell'")
    stored_focus = pd.read_csv(cfg["focus_windows"])
    for model, (n_old, large_old) in CONTROLS.items():
        original = window_table[(window_table.model == model) & (window_table["mode"] == "original")]
        corrected = window_table[(window_table.model == model) & (window_table["mode"] == "corrected")]
        n_new = int(len(original))
        large_new = int(original["large"].sum()) if len(original) else 0
        _diff(diffs, model=model, item="windows_original", article_section="3.2 / Table 1",
              source="recomputed_from_cells", old=n_old, new=n_new, delta=n_new - n_old,
              reason="Primary gate, legacy interval join, boundary BAF retained")
        _diff(diffs, model=model, item="DNA_large_original", article_section="3.2 / Table 1",
              source="recomputed_from_cells", old=large_old, new=large_new, delta=large_new - large_old,
              reason="|delta|>=0.005 and block interval excludes zero")
        _diff(diffs, model=model, item="windows_corrected", article_section="5.3",
              source="recomputed_from_cells", old=n_old, new=int(len(corrected)), delta=int(len(corrected)) - n_old,
              reason="Unique CN interval, BAF 0/1 removed, cell-count and share gates reapplied; lost windows are absent rather than zero")
        _diff(diffs, model=model, item="DNA_large_corrected", article_section="5.3",
              source="recomputed_from_cells", old=large_old, new=int(corrected["large"].sum()) if len(corrected) else 0,
              delta=(int(corrected["large"].sum()) if len(corrected) else 0) - large_old,
              reason="Same large rule after the corrected gate")
        reference = stored_windows[stored_windows.model == model]
        merged = reference.merge(original, on=["chr", "start"], how="outer", suffixes=("_stored", "_new"))
        both = merged.dropna(subset=["DNA", "estimate"])
        if len(both):
            max_abs = float((both["DNA"] - both["estimate"]).abs().max())
            call_flips = int((both["DNA_large"].astype(bool) != both["large"].astype(bool)).sum())
        else:
            max_abs, call_flips = np.nan, 0
        _diff(diffs, model=model, item="original_versus_stored_DNA", article_section="3.2",
              source="recomputed_from_cells", old=int(len(reference)), new=int(len(original)),
              delta=max_abs, reason=f"max |DNA - recomputed| on common windows; large-call flips {call_flips}; windows only in stored {(merged['estimate'].isna() & merged['DNA'].notna()).sum()}; only in recomputation {(merged['DNA'].isna() & merged['estimate'].notna()).sum()}")
        side = original.merge(corrected, on=["chr", "start"], how="outer", suffixes=("_original", "_corrected"))
        if len(side):
            changed = side[(side["large_original"].fillna(False) != side["large_corrected"].fillna(False)) | side["estimate_corrected"].isna() | side["estimate_original"].isna()]
            changed.insert(0, "model", model)
            changed.to_csv(outdir / f"window_changes_{model}.csv", index=False)
    for _, row in focus_table.iterrows():
        stored = stored_focus[(stored_focus.model == row["model"]) & (stored_focus.chr == row["chr"]) & np.isclose(stored_focus.start, row["start"])]
        old = float(stored.iloc[0]["DNA"]) if len(stored) and row["mode"] == "original" else np.nan
        if row["mode"] == "original" and len(stored):
            delta = None if row["dna"] is None or (isinstance(row["dna"], float) and np.isnan(row["dna"])) else float(row["dna"]) - old
            _diff(diffs, model=row["model"], item=f"focus_chr{int(row['chr'])}:{row['start']}-{row['end']}_DNA_original",
                  article_section="3.3", source="recomputed_from_cells", old=old, new=row["dna"], delta=delta,
                  reason="Direct-cell squared imbalance, early minus late, legacy join")
            old_rna = float(stored.iloc[0]["RNA"])
            new_rna = row["rna"]
            delta_rna = None if new_rna is None or (isinstance(new_rna, float) and np.isnan(new_rna)) else float(new_rna) - old_rna
            _diff(diffs, model=row["model"], item=f"focus_chr{int(row['chr'])}:{row['start']}-{row['end']}_RNA",
                  article_section="3.3", source="recomputed_from_cells", old=old_rna, new=new_rna, delta=delta_rna,
                  reason="Cross-cell U, early minus late, on SNPs that also pass the DNA gate")
        if row["mode"] == "corrected":
            _diff(diffs, model=row["model"], item=f"focus_chr{int(row['chr'])}:{row['start']}-{row['end']}_DNA_corrected",
                  article_section="5.3", source="recomputed_from_cells", old=old if row["mode"] == "original" else (float(stored.iloc[0]["DNA"]) if len(stored) else np.nan),
                  new=row["dna"], delta=(None if row["dna"] is None or (isinstance(row["dna"], float) and np.isnan(row["dna"])) or not len(stored) else float(row["dna"]) - float(stored.iloc[0]["DNA"])),
                  reason="Unique interval and boundary BAF removed with gates reapplied. NA means the region lost the SNP or block minimum")
    corrected_sa604 = window_table[(window_table.model == "SA604") & (window_table["mode"] == "corrected")]
    _diff(diffs, model="SA604", item="strict_windows_control", article_section="5.3",
          source="recomputed_from_cells", old=65, new=int(len(corrected_sa604)), delta=int(len(corrected_sa604)) - 65,
          reason="Archived SA604 check after dropping BAF 0/1 and reapplying the cell and share gates")
    _diff(diffs, model="SA604", item="strict_large_control", article_section="3.3 / 5.3",
          source="recomputed_from_cells", old=5, new=int(corrected_sa604["large"].sum()) if len(corrected_sa604) else 0,
          delta=(int(corrected_sa604["large"].sum()) if len(corrected_sa604) else 0) - 5,
          reason="The five primary positive windows were reported to remain positive under the strict gate")
    pd.DataFrame(diffs).to_csv(outdir / "diff_results.csv", index=False)

    say("Expression composition")
    try:
        hallmark = load_hallmark(cfg["hallmark"]) if cfg.get("hallmark") and Path(cfg["hallmark"]).exists() else {}
        wanted = set(ISGS)
        for genes in MARKERS_CODE.values():
            wanted.update(genes)
        for name in SCORE_SETS:
            wanted.update(hallmark.get(name, []))
        all_rows, all_quality = [], []
        for model, libraries in SERIES.items():
            say(f"  expression {model}")
            block = stream_specimen(cfg["expression_tar"], model, libraries, wanted)
            rows, quality = summarise(model, block, PASSAGE)
            all_rows.extend(rows)
            all_quality.extend(quality)
            all_quality[-1]["n_genes_seen"] = block["n_genes_seen"]
            all_quality[-1]["n_mouse_like_genes"] = block["n_mouse_like_genes"]
            del block
            gc.collect()
        pd.DataFrame(all_rows).to_csv(outdir / "cell_composition.csv", index=False)
        pd.DataFrame(all_quality).to_csv(outdir / "library_quality.csv", index=False)
        compared = compare_stored(all_rows, cfg.get("cell_summary"))
        compared.to_csv(outdir / "cell_composition_vs_stored.csv", index=False)
        if hallmark:
            hallmark_membership(hallmark, FOCUS).to_csv(outdir / "hallmark_membership.csv", index=False)
            pd.DataFrame([
                {"set_name": name, "n_genes": len(members), "version": "MSigDB Hallmark 2020 local Enrichr-style file"}
                for name, members in hallmark.items()
            ]).to_csv(outdir / "hallmark_sets.csv", index=False)
    except Exception:
        say(traceback.format_exc())

    say("Kim metadata")
    try:
        if cfg.get("kim_ena") and Path(cfg["kim_ena"]).exists():
            table = patient_table(Path(cfg["kim_ena"]))
            table.to_csv(outdir / "kim_patients.csv", index=False)
            decision = write_note(table, outdir / "external_feasibility.md")
            say(f"  Kim decision {decision}")
        else:
            (outdir / "external_feasibility.md").write_text("Kim ENA filereport was not available. Decision: NO-GO.\n")
    except Exception:
        say(traceback.format_exc())

    _figures(outdir, window_table)
    elapsed = time.perf_counter() - started
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    resources = {"elapsed_seconds": elapsed, "peak_rss_kb": peak_kb, "python": _python()}
    (outdir / "resources.json").write_text(json.dumps(resources, indent=2))
    say(f"elapsed_s {elapsed:.1f} peak_rss_kb {peak_kb}")
    log.close()


def _python():
    import platform
    import numpy
    import scipy
    import sklearn
    return {
        "implementation": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
    }


def _figures(outdir, windows):
    if windows is None or windows.empty:
        return
    counts = windows.groupby(["model", "mode"]).agg(windows=("estimate", "size"), large=("large", "sum")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    models = list(CONTROLS)
    width = 0.35
    x = np.arange(len(models))
    for axis, column, title in zip(axes, ["windows", "large"], ["Eligible windows", "DNA-large windows"]):
        for offset, mode in ((-width / 2, "original"), (width / 2, "corrected")):
            vals = []
            for model in models:
                hit = counts[(counts.model == model) & (counts["mode"] == mode)]
                vals.append(float(hit[column].iloc[0]) if len(hit) else 0)
            axis.bar(x + offset, vals, width=width, label=mode)
        axis.set_xticks(x)
        axis.set_xticklabels(models)
        axis.set_title(title)
        axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / "windows_original_vs_corrected.png", dpi=140)
    plt.close(fig)
    logo = outdir / "leave_one_gene_out.csv"
    if logo.exists():
        frame = pd.read_csv(logo)
        part = frame[(frame.model == "SA1035") & frame.panel.str.startswith("drop:")].copy()
        if len(part):
            part["removed_share"] = 1 - part["weight_share_kept"]
            part = part.sort_values("removed_share", ascending=False).head(15)
            fig, ax = plt.subplots(figsize=(8.4, 4.6))
            ax.barh(part["panel"].str.replace("drop:", "", regex=False), part["delta"])
            ax.axvline(0, color="black", linewidth=0.6)
            ax.set_xlabel("RNA early−late after removing the gene")
            ax.set_title("SA1035 chr11:125–135.5 Mb, depth-weighted SNPs")
            fig.tight_layout()
            fig.savefig(outdir / "sa1035_leave_one_gene.png", dpi=140)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run the ClonoPhase revision calculations")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    args = parser.parse_args()
    run(args.config, args.outdir)


if __name__ == "__main__":
    main()
