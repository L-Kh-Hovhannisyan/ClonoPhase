# ClonoPhase

ClonoPhase measures how genomic dosage, allelic imbalance, and transcription differ inside single-cell clonal populations. The regional DNA–RNA analysis compares an earlier sample with a later sample in fixed genomic windows. It estimates the change in squared allelic imbalance, the corresponding RNA contrast, and their gap. Clone summaries use a supplied cell partition when that partition is unique. Lost coverage stays missing. Thresholds, seeds, and window boundaries are fixed in the source. `docs/REPRODUCTION.md` lists the public inputs and the commands that repeat a run.

Version `0.1.0.dev3` is a metadata release of the author code. It does not change an estimator, a threshold, or an archived number. The author is Lilya Hovhannisyan, Armenian Bioinformatics Institute. The license is the MIT License. The source repository is <https://github.com/L-Kh-Hovhannisyan/ClonoPhase>. The distribution name on PyPI is `clonophase`.

Cite the software with the Zenodo concept DOI [10.5281/zenodo.25417843](https://doi.org/10.5281/zenodo.25417843). The version DOI [10.5281/zenodo.25417844](https://doi.org/10.5281/zenodo.25417844) identifies release `0.1.0.dev2`. Tags `v0.1.0.dev1` and `v0.1.0.dev2` remain in place.

The distribution installs two importable packages. Their versions answer different questions.

| Name | Version in this release | Role |
| --- | --- | --- |
| `clonophase` | `0.1.0.dev3` | Distribution version. Regional comparisons of dosage, allelic imbalance, and transcription. |
| `clonophase.SPEC_VERSION` | `0.1.2` | Mathematical specification. Unchanged by this metadata release. |
| `clonophase_revision` | `0.2.0` | Internal label of the regional DNA–RNA estimator. Not a second public version number. |

ClonoPhase is not a demonstrated superior copy-number caller, and it is not a clinical caller. It does not wrap the 2024 XClone program. The specification of the fitted models remains in `SPEC.md`. Implemented functions and known limits are in `docs/IMPLEMENTED.md`.

## Install

The reference path is CPU NumPy float64. No GPU is required. The install does not download a genome, a sequencing run, or a patient matrix.

From PyPI, this developmental release needs the pre-release flag:

```bash
python -m pip install --pre clonophase==0.1.0.dev3
```

From a checkout of the repository:

```bash
python -m pip install -e ".[test]"
```

Runtime dependencies are NumPy, SciPy, scikit-learn, pandas, matplotlib, and PyYAML, with the lower bounds in `pyproject.toml`. Tests need pytest. Python 3.10 or newer is declared. The continuous-integration workflow runs 3.11 and 3.12.

The file `clonophase_revision/pyproject.toml` records an earlier target environment with exact pins. Those pins are not the public requirement, and they are not the interpreter that wrote the stored regional tables. Do not install that directory as a second project.

## Tests

```bash
python -m pytest
```

The suite checks the problems in `SPEC.md`, the regional interval and gate rules, the synthetic regional example, and the absence of machine-specific paths in the installable sources. It does not download data.

`python -m clonophase.example_11_3` runs specification section 11.3 from seed 0 and prints JSON. The installed command is `clonophase-11-3`.

## Synthetic regional example

`examples/synthetic_regional.py` calls the frozen regional functions on a few handwritten rows. One site has eight cells at both times and passes the DNA gate. One site has seven cells and fails it. Eight equal SNP shifts of 0.02, in four 1 Mb blocks of one 10 Mb window, produce one admissible window. A lone SNP on another chromosome is absent from the table. Lost coverage stays missing. The script does not choose a new threshold.

```bash
python examples/synthetic_regional.py
```

The frozen constants are `MIN_CELLS = 8`, `MAX_FRAC = 0.5`, `MIN_SNPS = 8`, `MIN_BLOCKS = 4`, `MIN_DEPTH = 20`, `FLOOR = 0.005`, `FLOOR15 = 0.015`, and seeds `15011`, `181226`, and `71234`.

## Mathematical description

Two branches share the distribution. They estimate different quantities. The regional branch does not require a successful phase reconstruction.

### Regional DNA and RNA

For a SNP and a passage, the DNA allele fraction is the copy-number-weighted mean of individual-cell BAF values. Cells with missing or nonpositive copy number do not contribute. If no cell remains, the fraction is missing, not zero. `drop01=False` keeps BAF values at 0 and 1. `drop01=True` removes values within `1e-8` of 0 or 1 and applies the cell and weight rules again. The primary manuscript analysis keeps the original boundary calls.

Squared imbalance at an allele fraction `P` is `(P - 1/2)^2`. The DNA contrast is earlier minus later:

```text
squared_change = (P_early - 1/2)^2 - (P_late - 1/2)^2
```

A DNA site is eligible when the RNA site is eligible, the DNA estimate is finite, both passages have at least 8 contributing cells, and no cell carries more than half of the copy-number weight. RNA eligibility in the full runner requires depth at least 20 at both passages, at least 8 cells, a maximum single-cell share of at most 0.5, a finite RNA moment, and a unique copy-number bin.

The RNA moment `U` is a cross-cell product. For centred counts `X_j = K_j - n_j / 2` and `Q = N^2 - sum_j n_j^2`,

```text
U = ( (sum_j X_j)^2 - sum_j X_j^2 ) / Q
```

Within-cell products are excluded. `U` can be negative. Negative values are kept. The same square is unchanged if every designated allele is swapped, so the regional comparison does not need a known link between the DNA B allele and the RNA reference allele. That invariance does not correct inconsistent coding inside one SNP, and it discards direction.

For an eligible window, SNP weights are `w_s = min(early RNA depth, late RNA depth)`, normalized inside the window. The window contrasts are the weighted means of the SNP contrasts. The gap `G` is the RNA contrast minus the DNA contrast. It is a measured difference, not a causal effect.

Window index is `floor((position - 1) / 10 Mb)`. Block index is `floor((position - 1) / 1 Mb)`. A window enters the table only when it has at least 8 SNPs and 4 occupied blocks. The uncertainty is a delete-one-block jackknife, using a Student `t` critical value on `G - 1` degrees of freedom. A DNA-large window has absolute estimate at least 0.005 and an interval that excludes 0. The 0.015 cutoff is a sensitivity label. The jackknife is conditional on the selected blocks. It is not an independent biological replicate.

Copy-number bins use a closed interval. The corrected rule assigns a SNP only when exactly one bin covers it. The legacy lookup could not count overlapping bins. In the manuscript models, no evaluated SNP had two covering bins, and the repair did not change assignments.

Proposition 2 in the manuscript states why clonal turnover is not a lower bound on the change in squared imbalance. Two clones can replace each other and still share the same allele fraction at a locus. The scan estimates the DNA contrast from cells. It does not impute that contrast from clone frequencies.

A population gap between DNA and RNA does not identify within-cell allele regulation. Separate DNA and RNA draws can mix clone frequency, dosage, and expression. The restricted stable-mixture fit is an exploratory coefficient, not a measured transcriptional output.

### Historical V1, V2, and proposed V3

`SPEC.md` is the contract for this branch. Three labels are used there. **Historical** means printed in the unpublished diploma, including mistakes. **Corrected** means the same model with a documented mistake repaired. **Extension** means absent from the diploma and required to run the proposal. An extension is not a new method.

| Model | What the package runs |
| --- | --- |
| V1 | `v1_gibbs`, the corrected Gibbs sampler, and `v1_hillclimb`, historical Algorithm 2. DNA labels and allele probabilities are inputs. RNA clone labels are latent. |
| V2 | `fit_v2_plugin`, the historical plug-in, and `fit_v2_hard_elbo`, the corrected enumerated ELBO. Joint BAF and multinomial depth. |
| V3 | `fit_v3`, coordinate ascent on a negative-binomial ELBO. This is the extension of a proposal that had no fitted equations in the diploma. |

The shared-probability assumption is the point under test. If the RNA allele probability differs from the DNA probability, extra RNA depth need not favour the DNA genotype. A phase-aware held-out check on 27 specimens did not beat a per-SNP frequency baseline. The regional branch does not treat that check as a successful phase caller.

`fit_phasing` orients windows and estimates haplotype proportions. `init="correlation"` is the reference start. `init="symmetric"` remains available and is stationary at one half. `init="random"` is the diploma random start.

## Reproduce the manuscript

The package does not contain patient matrices, raw reads, GENCODE, or MSigDB gene sets. Public sources and the exact commands are in `docs/REPRODUCTION.md`.

Primary processed matrices: TreeAlign deposit [doi:10.5281/zenodo.7517412](https://doi.org/10.5281/zenodo.7517412) (CC BY 4.0), accompanying Salehi et al., Nature 2021, and Shi et al., Nature Communications 2024.

Matched-cell processed files: GEO [GSE185269](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE185269) (Yu et al., Science Advances 2023).

TARGET-seq+ genotyping: [doi:10.25446/oxford.23576421.v1](https://doi.org/10.25446/oxford.23576421.v1).

After those files are obtained locally, copy `clonophase_revision/config.example.yaml` to a path outside the package, fill the placeholders, and run:

```bash
clonophase-revision --config /path/to/config.local.yaml --outdir /path/to/revision_out
```

The runner reads inputs and writes tables. It does not copy patient matrices into the source tree, and it does not choose thresholds from the output.

## What this release does not include

- Raw FASTQ, BAM, or VCF files.
- Private or derived patient allele matrices, clone tables, and expression archives.
- GENCODE or MSigDB files. GENCODE v19 is obtained from the GENCODE site. Hallmark gene sets are used only when the user supplies a file they are allowed to use.
- A completed longitudinal replication on Kim et al., Cell 2018 (SRA `SRP114962`). That check is unfinished and is not a result of this package.
- A claimed cell-barcode table for GSE185269. Public files do not restore individual raw-cell identities. Mirrored BAF is not an oriented allele-count input.

## Limitations

- Eligible windows are conditional on coverage. They are not a genome-wide census, and neighbouring windows are dependent.
- The DNA-large rule and the jackknife p-value are descriptive under retrospective selection. They are not a confirmatory genome-wide test.
- Original and corrected boundary-BAF modes are both implemented. The primary analysis uses the original mode.
- Uniform copy number, if supplied by a caller that has no per-cell copy-number estimate, changes the meaning of the cell-weight gate. The manuscript DNA estimates use the deposited copy-number values.
- `v2_printed` is not built. Stage 2 and the DNA-to-RNA applied audit remain NO-GO for a novelty claim. See `STAGE2_NOVELTY_AUDIT.md` and `V1_APPLIED_NOVELTY_AUDIT.md`.
- Historical reports still describe the package versions used on the day they were written. Those version strings are records. They are not the distribution version of this release.

## Citation

Cite the software with the Zenodo concept DOI [10.5281/zenodo.25417843](https://doi.org/10.5281/zenodo.25417843). The version DOI [10.5281/zenodo.25417844](https://doi.org/10.5281/zenodo.25417844) identifies release `0.1.0.dev2` and does not name this metadata release. A peer-reviewed paper DOI is not assigned. Machine-readable fields are in `CITATION.cff`.

## License

MIT License. Copyright (c) 2026 Lilya Hovhannisyan. See `LICENSE`.

Third-party data linked from `docs/REPRODUCTION.md` keep their own licenses. The MIT License covers the author code in this repository. It does not relicense those data.
