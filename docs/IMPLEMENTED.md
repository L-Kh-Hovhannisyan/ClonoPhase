# Implemented functions and known limitations

This list describes the code in version `0.1.0.dev3`. It is not a performance claim. Private helpers that only serve a public function are omitted. `v2_printed` is specified in `SPEC.md` and has no implementation.

## `clonophase` — historical models

Phasing (`clonophase.phasing`):

- `fit_phasing`, `phasing_em`, `phasing_em_clipped`
- `PhasingResult`
- reference start `init="correlation"`, plus `symmetric`, `random`, and `supplied`

V1 (`clonophase.v1`):

- `v1_gibbs`, `v1_hillclimb`
- `enumerate_label_posterior`, `likelihood`, `label_probabilities`, `sufficient_statistics`
- `V1Result`

V2 (`clonophase.v2`):

- `fit_v2_plugin`, `fit_v2_hard_elbo`
- `plugin_objective`, `hard_objective`, and their logit gradients
- `V2Result`
- not implemented: `v2_printed`, the historical free-normal model with a Monte Carlo of order 10^6

V3 (`clonophase.v3`):

- `fit_v3`, `elbo`, `resolve_anchor`, `size_factor_total`
- `V3Result`

Exact checks (`clonophase.enumerate`):

- `enumerate_v2`, `enumerate_v3`, `enumerate_simulation`
- `ExactPosterior`, `configuration_elbo`, `iter_configurations`

Simulation (`clonophase.simulate`):

- `gen_v1`, `gen_v2_fixed_theta`, `gen_v2_random_theta`, `gen_v3_fixed_theta`, `generate`
- four child streams from `SeedSequence(seed).spawn(4)`, in that order

Metrics and numerical helpers:

- `total_variation`, `co_clustering`, `co_clustering_from_configs`, `mean_absolute_pair_deviation`, `minimum_configuration_tv`
- `l1_cost`, `hungarian_assign`, `brute_force_assignment_cost`
- `independent_product`
- `log_binom_pmf`, `log_nb_pmf`, `log_multinomial_pmf`, `softmax`, `amplification`, `fixed_theta`
- `scaling_curve`, `scaling_curve_isolated`
- `provenance`
- `example_11_3.run`, also installed as `clonophase-11-3`

## `clonophase_revision` — regional estimator

Allele summaries (`allele`):

- `allele_fraction` returns `(fraction, n_cells, max_share, denominator)`
- `squared_change` is earlier minus later squared deviation from one half
- `dna_gate` applies the frozen cell-count and weight rules

Aggregation (`aggregate`):

- `jackknife` is the delete-one-block interval
- `window_table` keeps only windows with at least 8 SNPs and 4 blocks
- `region_summary` applies the same jackknife to one supplied region
- `is_large` is the 0.005 rule unless a caller passes the 0.015 sensitivity floor

Coordinates and copy-number bins (`qc`, `intervals`):

- `library_of`, `parse_snp_id`, `coordinate_mask`, `ref_exceeds_depth`
- `unique_bins` assigns a SNP only when one closed bin covers it
- `legacy_index` and `legacy_double_flag` retain the original lookup
- `brute_cover` is the reference count used by the tests

Inputs and scan (`dna`, `clones`):

- `load_dna`, `load_rna_npz`, `load_rna_csv`, `scan_specimen`
- `load_clone_table`

RNA ranking and genes (`rna_rank`):

- `reproduce` computes the RNA ranking against supplied evaluation windows
- GENCODE parsing and gene assignment are inside that module and run only when a GTF path is supplied

Expression and external metadata (`expression`, `external`):

- `stream_specimen`, `summarise`, `compare_stored`, `hallmark_membership`
- `patient_table` and `write_note` read an ENA filereport when one is configured
- `run` and `main` orchestrate a configured revision directory
- installed command: `clonophase-revision`

## Known limitations

Scientific limits, unchanged by this release:

- The framework is not a demonstrated superior CNV caller. Stage 2 is NO-GO for a novelty claim on the evaluated V2 and V3 configurations. The DNA-to-RNA applied audit is NO-GO.
- The phase-aware held-out score on 27 specimens, 91,057 RNA cells, did not beat the per-SNP frequency baseline (origin-mean −0.007801 nats per read). That result does not validate phase inference.
- A regional DNA–RNA gap does not identify within-cell regulation. DNA and RNA cells in the xenografts are separate draws.
- Eligible windows depend on coverage. Neighbouring windows are correlated. Jackknife intervals are conditional on the selected blocks.
- The primary analysis keeps BAF values at 0 and 1. The corrected mode drops values within `1e-8` of those boundaries and reapplies the gates. Both modes remain available.
- Missing coverage is missing. It is not filled with zero.
- Squared imbalance is invariant to a global allele swap. It loses direction and does not repair inconsistent coding within a site.
- SA535 is a quality comparator. SA604 has no unique published clone partition.
- Chromosomes 3, 7, 6, 15, and 10 are not claims of a new regional finding in the development audits.
- Uniform copy number makes the weight gate a cell-count gate. The manuscript DNA estimates use deposited copy-number values, not a constant.
- `v2_printed` is not implemented. The diploma TensorFlow ELBO was not recovered and is not the V2 objective in this package.
- Gene-body overlap does not identify an isoform. Hallmark membership is optional and is not an enrichment test. GO, KEGG, and Reactome are not run.

Packaging and data limits:

- Patient matrices, raw reads, GENCODE, and MSigDB files are not in the package. A fresh manuscript run needs the public deposits in `docs/REPRODUCTION.md`.
- The distribution version `0.1.0.dev3`, specification `0.1.2`, and runner label `0.2.0` are different labels. Changing the distribution version did not retune a constant.
- Regional tables were computed on Python 3.12.3 and NumPy 1.26.4. The old exact pins in `clonophase_revision/pyproject.toml` are a target-environment record.
- GSE185269 public files do not restore a raw cell-barcode table. Mirrored BAF is not an input to `allele_fraction`.
- SRA `SRP114962` was not finished as an independent biological replication. Partial counts from that attempt are excluded from the package.
- No paper DOI exists yet. `CITATION.cff` cites Zenodo concept DOI `10.5281/zenodo.25417843`. Version DOI `10.5281/zenodo.25417844` identifies release `0.1.0.dev2`.
- The source repository is public at <https://github.com/L-Kh-Hovhannisyan/ClonoPhase>. Tags `v0.1.0.dev1` and `v0.1.0.dev2` are unchanged. Version `0.1.0.dev3` is the metadata release. The distribution name on PyPI is `clonophase`. The review that preceded the first tag remains in `RELEASE_READINESS.md`.
