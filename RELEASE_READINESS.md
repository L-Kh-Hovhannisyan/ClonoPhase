# Release readiness

## Current status (`0.1.0.dev3`)

Metadata only. Distribution `0.1.0.dev3` changes the package summary, the README introduction, and the citation text. Specification `0.1.2` and the runner label `0.2.0` are unchanged. No threshold or archived result was edited. Tag `v0.1.0.dev1` still points at `82df6a0`, and tag `v0.1.0.dev2` still points at `2a10fea`. Zenodo concept DOI: [10.5281/zenodo.25417843](https://doi.org/10.5281/zenodo.25417843). Zenodo version DOI [10.5281/zenodo.25417844](https://doi.org/10.5281/zenodo.25417844) identifies `0.1.0.dev2`.

## Status recorded for `0.1.0.dev2`

The review below was written before tag `v0.1.0.dev1`. That tag still points at commit `82df6a0c00b523d2bd8d7ccc8f029adae28146d7`. The repository is public: <https://github.com/L-Kh-Hovhannisyan/ClonoPhase>. The first prerelease is <https://github.com/L-Kh-Hovhannisyan/ClonoPhase/releases/tag/v0.1.0.dev1>. GitHub Actions run [50486559976](https://github.com/L-Kh-Hovhannisyan/ClonoPhase/actions/runs/50486559976) completed successfully on Python 3.11 and 3.12. Version `0.1.0.dev2` changes the distribution label and the publication wording only. Scientific constants are unchanged. The PyPI project name is `clonophase`. It was unused on 2026-12-19, immediately before this version was packed.

## Review written before tag `v0.1.0.dev1`

Date: 2026-12-19. Distribution: ClonoPhase `0.1.0.dev1`. Author: Lilya Hovhannisyan, Armenian Bioinformatics Institute. License: MIT, for the author code. Intended repository: <https://github.com/L-Kh-Hovhannisyan/ClonoPhase>.

The sentences in this section describe that review. They are not the status of version `0.1.0.dev2`. At the time of the review, the package was ready for the author to inspect. It had not been initialized as a git repository, and it had not been published.

## Result of the checks

| Check | Result |
| --- | --- |
| Editable install in a new virtual environment | Passed on Python 3.12.3 and Python 3.11.18 |
| `python -m pytest` | 79 passed, 0 failed, 0 warnings |
| Python 3.12.3 time | 9.83 s |
| Python 3.11.18 time | 9.56 s |
| Import from a directory outside the repository | `0.1.0.dev1`, spec `0.1.2`, revision label `0.2.0` |
| `examples/synthetic_regional.py` | DNA gate `[true, false]`, one window, estimate `0.02`, `large` true |
| `clonophase-11-3` | Printed the section 11.3 JSON, including `spec_version` |
| Source distribution | Built with setuptools 84.2.1. Final archive 438 KB, 102 members, including this file. No local config, experiment tree, sequencing file, GENCODE, MSigDB, `.npz`, zip, or PDF |
| Secrets in that source archive | No home-directory path, cloud key, private-key block, or embedded password |
| Scientific constants | Not edited. See the list below |
| GitHub push | Not done |

The 3.12 environment resolved NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, scikit-learn 1.10.0, matplotlib 3.11.2, PyYAML 6.0.5, and pytest 9.2.0. The 3.11 environment resolved NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2, and scikit-learn 1.9.1. Both satisfied the lower bounds in `pyproject.toml`.

GitHub Actions is defined in `.github/workflows/ci.yml` for Python 3.11 and 3.12. Those jobs install the package and run pytest. They do not download a genome or a patient matrix. The workflow has not run on GitHub, because the repository has not been pushed. The same two Python versions were run locally.

## What the public archive contains

One project, `clonophase`, installs `clonophase` and `clonophase_revision`. The regional runner keeps the internal label `0.2.0`. Specification `SPEC_VERSION` stays `0.1.2`. Commands are `clonophase-11-3` and `clonophase-revision`.

The source archive is built from `MANIFEST.in`. It includes the library, tests, examples, the synthetic-method figures, `SPEC.md`, the stage audits, `docs/REPRODUCTION.md`, and `docs/IMPLEMENTED.md`. It does not include `experiments/`, `external_validation/`, `low_memory_validation/`, `clonophase_revision/results/`, `config.local.yaml`, manuscript directories, zip archives, PDF files, FASTQ, BAM, VCF, GENCODE, MSigDB, or `.npz` matrices.

## Constants that were not changed

`MIN_CELLS = 8`, `MAX_FRAC = 0.5`, `MIN_SNPS = 8`, `MIN_BLOCKS = 4`, `MIN_DEPTH = 20`, `FLOOR = 0.005`, `FLOOR15 = 0.015`, `N_RESAMPLE = 3000`, seeds `15011`, `181226`, and `71234`. Window index remains `floor((position - 1) / 10 Mb)`. Block index remains `floor((position - 1) / 1 Mb)`. DNA-large remains absolute estimate at least 0.005 with a block-jackknife interval that excludes 0. Original and corrected boundary-BAF modes both remain. No manuscript table was recomputed.

`clonophase_revision.clones._clean` still maps a missing clone-table entry to an empty string. The call no longer fills a float column with a string, which pandas 3 warns will raise. The partition rule tested in `test_clone_columns_are_not_silently_chosen` is the same.

## Privacy and third-party files

The installable sources under `src/`, `clonophase_revision/src/`, `examples/`, and `tests/` contain no machine path. Example scripts write their JSON at the repository root through `Path(__file__)`.

These files remain on disk and are excluded by `.gitignore` and by the source-archive rules:

- `clonophase_revision/config.local.yaml` and `clonophase_revision/results/config.used.yaml`, which name local caches
- `experiments/`, including a GENCODE GTF and an MSigDB Hallmark file
- `low_memory_validation/` and `external_validation/`
- zip archives and manuscript PDFs at the repository root
- `dist/clonophase-0.1.2`, an older local build, not this release

No raw sequencing file is in the source archive. GENCODE and MSigDB are not relicensed by the MIT License and are not bundled. The correspondence address `l.hovhannisyan.research@gmail.com` is in `CITATION.cff` and `pyproject.toml` because it is the author contact on the manuscript. It is not a credential.

A future `git add -f` can still override `.gitignore`. The first commit should be reviewed with `git status` and with the source-archive file list.

## Implemented functions and limits

`docs/IMPLEMENTED.md` lists the functions that exist. In short, the distribution runs V1 Gibbs and hill-climbing, V2 plug-in and hard ELBO, V3 coordinate ascent, phasing, the exact enumeration checks, and the regional DNA–RNA estimator. `v2_printed` is specified and is not implemented.

Known scientific limits, unchanged here: Stage 2 and the DNA-to-RNA applied audit are NO-GO for a novelty claim. The phase-aware held-out check did not beat the per-SNP frequency baseline. A regional gap does not identify within-cell regulation. Eligible windows are conditional on coverage. SA535 is a quality comparator. SA604 has no unique published clone partition.

## Remaining problems

1. The working tree is not a git repository. No remote was added and nothing was pushed. Publishing is a separate decision after this review.
2. GitHub Actions has not executed on GitHub.
3. The manuscript numbers were produced with Python 3.12.3, NumPy 1.26.4, pandas 2.1.4, SciPy 1.11.4, and scikit-learn 1.4.1.post1. The clean installs used newer releases. The unit tests passed. A fresh biological rerun was not performed, so trailing digits on the newer builds are not certified.
4. Private research files remain beside the package. They are ignored, not deleted. The first commit has to be checked by hand.
5. `clonophase_revision/pyproject.toml` still describes a second project with exact pins. Those pins are a historical target environment. Installing that directory on its own is the wrong command. The public command is `python -m pip install -e ".[test]"` from the repository root.
6. From the repository root, a bare `import clonophase_revision` can meet the outer directory before the installed package. `python -m pytest` puts `clonophase_revision/src` first. Imports from another working directory, and `python examples/synthetic_regional.py`, use the installed package. This was checked.
7. There is no paper DOI. `CITATION.cff` cites the software only.
8. `v2_printed` is not implemented. The Stage 2 and V1 applied decisions remain NO-GO.
9. Longitudinal replication of Kim et al., Cell 2018 (`SRP114962`) is not finished and is not in the package. At the time of this note, process 142144 was still running the KTN126 DNA download. It had written 0 count tables. The latest log lines were download failures with exit code 1. That process was not stopped, restarted, or interpreted as a biological result.
10. Public GSE185269 files do not restore a cell-barcode table. Mirrored BAF is not an oriented allele-count input.
11. `STAGE1_FINAL_REPORT.md` and `V1_APPLIED_NOVELTY_AUDIT.md` still name the package versions used on the days they were written. Those sentences are records. The distribution version of this release is `0.1.0.dev1`.

## Disk

The checks left the root filesystem with about 242 GiB free. The temporary virtual environments and the source archive used for the scan were under `/tmp` and can be removed after review. No genome index was downloaded for this release.
