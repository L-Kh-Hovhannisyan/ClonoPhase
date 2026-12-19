# Reproducing the ClonoPhase manuscript

This note says where the public inputs live and which commands call the code in this repository. It does not rerun the manuscript. The package does not ship patient matrices, raw sequencing reads, GENCODE, or MSigDB files. Thresholds are the constants in `clonophase_revision`. Do not retune them to match a table.

The working manuscript is the integrated article dated 19 December 2026. Its data-availability statement names the three public deposits below. The software concept DOI is [10.5281/zenodo.25417843](https://doi.org/10.5281/zenodo.25417843). The version DOI [10.5281/zenodo.25417844](https://doi.org/10.5281/zenodo.25417844) identifies package `0.1.0.dev2`. A peer-reviewed paper DOI is not assigned.

## Public inputs

| Analysis | Source | What to download | What not to commit |
| --- | --- | --- | --- |
| Passage-matched xenograft DNA and RNA | TreeAlign deposit, [doi:10.5281/zenodo.7517412](https://doi.org/10.5281/zenodo.7517412), CC BY 4.0 | Processed scDNA and scRNA matrices accompanying Shi et al., Nature Communications 2024 ([doi:10.1038/s41467-024-46710-0](https://doi.org/10.1038/s41467-024-46710-0)) and Salehi et al., Nature 2021 ([doi:10.1038/s41586-021-03648-3](https://doi.org/10.1038/s41586-021-03648-3)) | The archives themselves, extracted cell matrices, and any local cache |
| Gene spans for unique autosomal protein-coding overlap | [GENCODE human release 19](https://www.gencodegenes.org/human/release_19.html) | `gencode.v19.annotation.gtf.gz` from the GENCODE FTP site | The GTF. GENCODE has its own terms. |
| Matched DNA and RNA in the same nuclei | GEO [GSE185269](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE185269) | Processed supplements from Yu et al., Science Advances 2023 ([doi:10.1126/sciadv.abp8901](https://doi.org/10.1126/sciadv.abp8901)) | Raw FASTQ and any file that is only a mirrored BAF |
| Targeted DNA and cDNA amplicons | [doi:10.25446/oxford.23576421.v1](https://doi.org/10.25446/oxford.23576421.v1) | TARGET-seq+ genotyping tables from Jakobsen et al., Cell Stem Cell 2024 ([doi:10.1016/j.stem.2024.05.010](https://doi.org/10.1016/j.stem.2024.05.010)) | The Oxford Research Archive files |
| Optional Hallmark membership | MSigDB Hallmark 2020, only if your licence allows that file | A local gene-set file | The gene-set file. It is not an MIT-licensed part of ClonoPhase. |

Passage pairs used by the regional runner, copied from `clonophase_revision/config.example.yaml`:

| Model | Role | Early library | Late library | RNA input |
| --- | --- | --- | --- | --- |
| SA1035 | primary | `SA1035X6XB03216` | `SA1035X7XB03502` | npz matrices |
| SA609 | primary | `SA609X3XB01584` | `SA609X10XB02454` | npz matrices |
| SA604 | primary | `SA604X6XB01979` | `SA604X7XB02089` | allele and total CSV |
| SA535 | quality comparator only | `SA535X5XB02895` | `SA535X6XB03099` | npz matrices |

SA535 is not a biological contrast. SA604 has no unique published clone partition, so its turnover is not estimated. DNA coordinates are GRCh37. Clone letters are specific to a model.

Focus intervals in the example config are SA1035 chromosome 11 at 125–135.5 Mb and chromosome 8 at 70–100 Mb, SA609 chromosome 12 at 120–130 Mb, and SA604 chromosome 19 at 10–20 Mb.

## Regional runner

The public package name is `clonophase` version `0.1.0.dev3`. A manuscript reproduction uses a checkout and the editable install below, so the tests and examples stay next to the source.

Install from the repository root:

```bash
python -m pip install -e ".[test]"
python -m pytest
```

Copy `clonophase_revision/config.example.yaml` to a file outside the repository. Replace every `/path/to/...` placeholder with a local path. Keep the seeds and the library identifiers. Then:

```bash
clonophase-revision --config /path/to/config.local.yaml --outdir /path/to/revision_out
```

The equivalent module call is `python -m clonophase_revision --config ... --outdir ...`.

The runner writes tables and figures in `--outdir`. It does not rewrite the input matrices and does not select a threshold from the result. If `kim_ena` is omitted, the external-metadata note says the ENA filereport was not available and records NO-GO for that metadata check. That branch does not download reads.

Stored regional tables in the development run were produced by Python 3.12.3 with NumPy 1.26.4, pandas 2.1.4, SciPy 1.11.4, and scikit-learn 1.4.1.post1. A later sentence in the manuscript also records a Python 3.13.5 environment for other stored analyses. Repeating a table on a different NumPy build can change trailing digits. The gates do not change with the build.

What a full runner call recomputes when the inputs are present:

- direct-cell DNA allele fractions, RNA moments, and 10 Mb windows for the four models
- original and corrected copy-number interval assignment
- original boundary BAF calls and the corrected mode that drops values within `1e-8` of 0 or 1
- RNA ranking scores S, T, and A, plus the split-cell diagnostics described in the manuscript
- leave-one-gene-out on the configured focus intervals, using the supplied GENCODE file and 3000 cell resamples
- library composition, and Hallmark membership if a gene-set file is supplied

What this command does not recompute:

- the 27-specimen phase-aware held-out experiment
- gene copy-number estimation and the local dosage-versus-abundance screen
- the TARGET-seq+ plate hold-out
- the scONE-seq segment screen
- SA535 total variation, unless a separate archived table is supplied
- any Kim et al. 2018 alignment

## Small check with no external data

```bash
python examples/synthetic_regional.py
python -m clonophase.example_11_3
```

The first script checks the regional functions on synthetic rows. The second checks specification section 11.3. Neither script is a substitute for the xenograft result.

## Frozen analysis rules

These values are constants. A reproduction that changes them is a different analysis.

- RNA depth at least 20 at both endpoints
- at least 8 cells, and no cell share above 0.5
- at least 8 SNPs and 4 occupied 1 Mb blocks in a 10 Mb window
- DNA-large: absolute contrast at least 0.005 and a block-jackknife interval that excludes 0
- sensitivity label at 0.015
- direction of allelic contrasts: early minus late
- abundance and dosage fold changes, where those analyses are run: later over earlier, without a pseudocount
- lost coverage is missing, not zero
- seeds: regional `15011`, ranking `181226`, subsampling `71234`, resamples `3000`

Window index: `floor((position - 1) / 10000000)`. Block index: `floor((position - 1) / 1000000)`.

## External studies that are not reproduced results

Kim et al., Cell 2018, deposited SRA study `SRP114962` (Europe PMC `PMC6132060`), is a possible longitudinal cohort of separately assayed DNA and RNA. A low-memory counting pilot was run during development. It is not a completed biological replication, and its counts are not in this package. Do not describe that pilot as confirmation or as a negative biological result.

For GSE185269, the public processing repository separates RNA and DNA reads with a short anchor (`AACTT` and `TCATG`) and does not demultiplex cell barcodes. GEO cell identifiers do not join to SRA run titles in the public files inspected for the manuscript. Do not assign a cell identifier from run order or from clone size. Mirrored BAF cannot be used as an oriented REF/ALT count.

## Licences

Author code in this repository is MIT. Zenodo record 7517412 is CC BY 4.0. GEO, the Oxford Research Archive, GENCODE, and MSigDB keep the terms of those providers. Downloading a file does not place it under the MIT License, and this repository does not redistribute it.
