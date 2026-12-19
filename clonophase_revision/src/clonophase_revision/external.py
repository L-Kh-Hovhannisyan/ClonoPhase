"""Metadata screen for Kim et al., Cell 2018, SRA SRP114962.

No sequencing files are downloaded. The screen uses an ENA filereport.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def patient_table(report: Path) -> pd.DataFrame:
    frame = pd.read_csv(report, sep="\t")
    frame["base_count"] = pd.to_numeric(frame["base_count"], errors="coerce")
    frame["fastq_bytes"] = pd.to_numeric(frame.get("fastq_bytes"), errors="coerce")
    title = frame["sample_title"].fillna("").str.replace("Sample_", "", regex=False)
    parsed = title.str.extract(r"(KTN\d{3})(.*)", expand=True)
    frame["patient"] = parsed[0]
    rest = parsed[1].fillna("")

    def kind(text):
        token = str(text).upper()
        if "CELL" in token:
            if "OP" in token:
                return "scrna_OP"
            if token.startswith("0") or "_0" in token[:3]:
                return "scrna_t0"
            if token.startswith("2"):
                return "scrna_t2"
            return "scrna_other"
        if "BLOOD" in token:
            return "blood"
        if token.startswith("OP") or token.startswith("_OP"):
            return "OP"
        if token.startswith("_0") or token.startswith("0"):
            return "t0"
        if token.startswith("_2") or token.startswith("2"):
            return "t2"
        return "other"

    frame["kind"] = rest.map(kind)
    frame["modality"] = frame["library_strategy"].map({"RNA-Seq": "RNA", "WGS": "DNA_WGS", "WXS": "DNA_WXS"})
    rows = []
    for patient, group in frame.dropna(subset=["patient"]).groupby("patient"):
        dna = group[group["modality"].isin(["DNA_WGS", "DNA_WXS"]) & group["kind"].isin(["t0", "t2", "OP"])]
        rna = group[group["modality"].eq("RNA")]
        rows.append({
            "patient": patient,
            "dna_times": ",".join(sorted(dna["kind"].unique())),
            "dna_strategies": ",".join(sorted(dna["modality"].unique())),
            "n_dna_runs": int(len(dna)),
            "rna_cell_times": ",".join(sorted(t for t in rna["kind"].unique() if t.startswith("scrna"))),
            "n_rna_runs": int(rna["modality"].eq("RNA").sum()),
            "dna_bases": float(dna["base_count"].sum()),
            "rna_bases": float(rna["base_count"].sum()),
        })
    table = pd.DataFrame(rows).sort_values("patient")
    table.attrs["n_runs"] = int(len(frame))
    table.attrs["bases"] = float(frame["base_count"].sum())
    table.attrs["fastq_gib"] = float(frame["fastq_bytes"].sum() / 1024 ** 3)
    table.attrs["fastq_missing"] = int(frame["fastq_bytes"].isna().sum())
    table.attrs["strategies"] = frame.groupby("library_strategy").size().to_dict()
    return table


def write_note(table: pd.DataFrame, path: Path):
    paired = table[table["dna_times"].str.count(",") >= 1]
    both = paired[paired["rna_cell_times"].str.count(",") >= 1]
    lines = [
        "# Kim et al. 2018, SRP114962 — feasibility",
        "",
        "Decision: **NO-GO** for an independent ClonoPhase run in this stage.",
        "",
        "The ENA filereport lists raw RNA-Seq, WGS and WXS runs. It does not list",
        "heterozygous SNP BAF, allele-specific copy number, or RNA REF/total matrices",
        "on a shared GRCh37 SNP panel. Those are the inputs the regional estimator uses.",
        "A treated patient series is not an untreated PDX passage pair. One expression",
        "matrix would not test allelic DNA–RNA change. No Kim run was downloaded.",
        "",
        f"Runs in the filereport: {table.attrs.get('n_runs')}.",
        f"Sum of reported base counts: {table.attrs.get('bases', 0) / 1e9:.1f} Gbp.",
        f"FASTQ bytes were present for only part of the table: {table.attrs.get('fastq_gib', 0):.1f} GiB known, {table.attrs.get('fastq_missing')} runs missing `fastq_bytes`.",
        "WXS base counts are about 1.55 Tbp and have no FASTQ size in this report, so the",
        "transfer is hundreds of gigabytes to terabytes before any alignment. This machine",
        "has about 16 GiB of RAM. Building allele-specific copy number and RNA pileups",
        "for even one patient is a separate pipeline, not a matrix check.",
        "",
        "Parser: patient id is the first `KTN` plus three digits. Bulk time labels are the",
        "suffix `_0`, `_2`, `OP` or `Blood`. Single-cell RNA titles contain `cell`.",
        "Seven patients have DNA at two or more of {t0, t2, OP} and single-cell RNA titles",
        "at two of those labels, under this parser. That shows the series has repeated",
        "samples. It does not supply the matched allele matrices.",
        "",
        "## Patients",
        "",
        both.to_csv(index=False) if len(both) else "No paired rows.",
        "",
        "The full patient table is `kim_patients.csv`.",
        "",
    ]
    path.write_text("\n".join(lines))
    return "NO-GO"
