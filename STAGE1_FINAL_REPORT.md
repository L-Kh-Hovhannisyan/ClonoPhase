# Stage 1 final report

ClonoPhase 0.1.1 reconstructs the diploma formulations V1, V2, and the proposed V3. Spec version 0.1.1. Report date 2026-12-17. This file records measurements, tests, limitations, and remaining issues. It does not claim a new method, and it does not prepare a manuscript.

Three labels are used with the same meaning as in `SPEC.md`. **Historical** means printed in the diploma, including mistakes. **Corrected** means the same model with a mistake repaired. **Extension** means absent from the diploma and required to run the proposal.

Every number in the measurement sections is copied from `stage1_measurements.json`, or is named below as a separate print from the same Python environment. The JSON was written by `examples/measure_stage1.py`. Diploma figures are not ground truth. Simulator labels are not the posterior.

## 1. Package

The library is the repository root. The import name is `clonophase`. Version 0.1.1. The installed import path checked while writing this report is `src/clonophase/__init__.py`.

License at the time of this report: Apache-2.0. Copyright 2026 The ClonoPhase Authors. The 2026-12-19 public distribution replaces that draft license with the MIT License. See `CHANGELOG.md`. The diploma author's name is not printed in the source manuscript and is not invented here. Formal supervisor Yuanhua Huang. The 2024 XClone program is a different method. This package does not wrap it and does not copy its source.

`pyproject.toml` declares NumPy, SciPy, and scikit-learn. The console script is `clonophase-11-3`, which calls `clonophase.example_11_3:main`. Development status is Alpha. `v2_printed` is specified and is not built. Its status string in the JSON is `specified but not a standard experiment`.

Setuptools 72.1.0, the version present when the package was installed, rejects the PEP 639 string `license = "Apache-2.0"`. The metadata uses `license = {text = "Apache-2.0"}`. The `LICENSE` file is the Apache 2.0 text. This is a packaging constraint of that setuptools release.

No git commit was created. No remote was created. Nothing was uploaded to PyPI. GitHub-ready here means the tree contains `README.md`, `LICENSE`, `pyproject.toml`, `SPEC.md`, `CHANGELOG.md`, tests, the §11.3 example, this report, and `stage1_measurements.json`.

## 2. Machine

Recorded inside `stage1_measurements.json`:

| Field | Value |
| --- | --- |
| Python | 3.13.5 |
| NumPy | 2.5.2 |
| Platform | Linux-7.0.0-44-generic-x86_64-with-glibc2.39 |
| MemTotal | 15762984 KiB |

Printed separately while preparing this report, and not stored in the JSON: setuptools 72.1.0, SciPy 1.16.0, scikit-learn 1.6.1, pytest 8.3.4.

The reference path is CPU NumPy float64. This report contains no CUDA timing. The scaling test's acceptance thresholds, which are checks rather than measurements, are resident-set high-water mark below 2048 MiB, high-water growth below 64 MiB, and a seconds-per-million-cell-blocks ratio below 50 between the 200×500 point and the 100×100 point.

## 3. Tests

On 2026-12-17, `python -m pytest -q --tb=line` was run in `the repository root` and exited 0. The progress line completed with no failure summary. `python -m pytest --collect-only -q` listed 62 tests:

| File | Tests |
| --- | ---: |
| `tests/test_generators.py` | 12 |
| `tests/test_phasing.py` | 5 |
| `tests/test_v1.py` | 9 |
| `tests/test_metrics.py` | 5 |
| `tests/test_v2.py` | 14 |
| `tests/test_v3.py` | 7 |
| `tests/test_stability.py` | 6 |
| `tests/test_baseline.py` | 1 |
| `tests/test_scaling.py` | 1 |
| `tests/test_example.py` | 1 |
| `tests/test_package.py` | 1 |
| Total | 62 |

The suite covers generator stream order and a second process, phasing ascent of the observed-data log-likelihood, the V1 hand posterior and conjugacy counts, Gibbs acceptance, unused beta draws, the Monte Carlo interval, Hungarian assignment against brute force, co-clustering invariance, V2 enumeration and exchangeability, the plugin gradient including the KL term, the hard ELBO bound, symmetric initialization, the symmetry-breaking dataset, chunk size, the `T^N > 256` refusal, the depth-0 coupling counterexample, V3 at `K=1`, Propositions B and C, scale anchors, the switch-latent guard, `gammaln` at depth 0, the scaling memory cap, and the §11.3 example.

`test_statement_4_2_matches_a_direct_evaluation` asserts the one-segment posterior `[0.8, 0.2]` for depth 2, allele count 2, θ = {0.5, 0.25}, and clone frequency 0.5. `test_statement_4_3_adds_integer_counts_to_the_prior` asserts maternal 15 and paternal 15 on the used state and an unchanged prior on the unused state. `test_gibbs_label_frequencies_agree_with_enumeration_up_to_monte_carlo_error` uses 2000 sweeps, burn-in 400, and 1600 kept samples. For a labeling with posterior below `1/1600` it allows a count of at most 5. Otherwise it requires the absolute gap to be at most `4` standard errors plus `1/1600`. That test passed in the run above. The frequency gap stored in the JSON is defined only on labelings with posterior at least `1/1600`.

## 4. Phasing

Call: `phasing_em` on two integer matrices of shape (6, 5), drawn as `default_rng(0).integers(0, 8)`, with `seed=2`. Formulation `corrected`. The clipped historical option was not the measured path. The source clips each θ coordinate to `[1e-12, 1-1e-12]` on this path as well. This run does not record whether any coordinate sat on that bound.

| Quantity | Value |
| --- | --- |
| Iterations | 1 |
| Final observed-data log-likelihood | -149.02664382038824 |
| Minimum relative increase of ℓ | 0.0 |
| Minimum diagnostic Q increase | 0.0 |
| Clipped | false |

The relative increase after the first M-step is 0, which is below the stop tolerance `1e-6`, so the run halted after one iteration. The diagnostic Q increase on that step is 0. A decrease of ℓ or of Q above `1e-8` would have raised on this unclipped path. None was raised.

## 5. V1

Gibbs is the corrected kernel: every catalogue pair is drawn, including an unused pair, and every proposal is accepted. Hill climbing is the historical algorithm: it scores the likelihood and stops at the first proposal that does not increase it. Both start θ at the prior mean. The beta mode at a boundary is not the initializer.

The measured Gibbs problem uses seed 7, 2000 sweeps, one segment, four DNA cells, four RNA cells, depth 30, states `(1,1)`, `(2,0)`, `(0,2)`, and clone frequencies `[0.5, 0.5]`. The enumerated labeling posterior has 16 atoms. The zero-depth hill climb uses seed 0 and at most 5 proposals.

| Quantity | Value |
| --- | --- |
| Gibbs formulation | corrected |
| Hill-climb formulation | historical |
| Posterior mass error | 5.440092820663267e-15 |
| Sweeps | 2000 |
| Burn-in | 400 |
| Kept samples | 1600 |
| Effective sample size | 1600.0 |
| Max absolute frequency gap | 4.910369501542888e-05 |
| Co-clustering MAE, Gibbs vs enumerated | 2.9083017460232895e-05 |
| Gibbs rejections | 0 |
| Gibbs accepts every proposal | true |
| Unused catalogue draws | 2000 |
| Hill-climb rejections on zero depth | 1 |
| Initial θ | [0.5, 0.6666666666666666, 0.49751243781094534] |
| Prior means | [0.5, 0.6666666666666666, 0.49751243781094534] |

Initial θ equals the prior means. For states `(1,1)`, `(2,0)`, and `(0,2)` those means are 0.5, 2/3, and `1/2.01`. The JSON stores the third mean as `0.49751243781094534`.

The effective sample size is the minimum, over RNA cells, of the effective sample size of the binary series "the kept label equals the last kept label." In `v1.py`, a centered series that is identically zero returns the length of the series. The stored value equals `n_kept`, so that binary series was constant for every cell. This is the definition that was evaluated. It is not evidence that successive sweeps are independent, and it is not a convergence claim.

Unused draws count catalogue pairs with zero maternal and zero paternal counts, summed over sweeps. The stored total is 2000 across 2000 sweeps, one per sweep on average. The zero-depth hill climb rejected its first proposal and stopped. That rejection count is 1.

Hungarian `L1` and the adjusted Rand index, where they appear below, match simulator clone labels. They are not a comparison with the exact posterior.

## 6. V2

`v2_plugin` maximizes the historical plugin objective `J`. `v2_hard_elbo` maximizes the corrected hard ELBO by a closed categorical update, one block at a time. The plugin is not called a hard ELBO. `elbo_minus_evidence` in the tables is `configuration_elbo(q)` minus the enumerated log evidence. `fit_objective` is the scalar the optimizer stored. For the hard model those two scalars agree on these draws. For the plugin they are different objects and are both reported.

Grid: `N=2` blocks, `M=6` cells, allele depth 20, total depth 40, `m_i = 1/2`, fixed θ. Equal catalogue `(1,1)`, `(2,0)`. Unequal catalogue `(2,0)`, `(2,1)`. `K=1` uses generator seed 4. `K=2` uses generator seed 5. Fits use the same seed, at most 30 iterations, and the default relative tolerance `1e-6`. At `K=1` there are 4 configurations. At `K=2` there are 1024. The exact clone marginal is flat: the stored exchangeability gaps are 0 at `K=1`, `1.5543122344752192e-15` for the equal `K=2` posterior, and `3.885780586188048e-16` for the unequal `K=2` posterior.

In every V2 and V3 fit recorded in the JSON, `configuration_tv` equals `unpermuted_configuration_tv`, and the stored permutation is the identity. The search over clone-label permutations did not reduce the distance on these draws. When the exact posterior is exchangeable, a permutation cannot remove that symmetry.

### 6.1 Equal totals

| Objective | Configuration TV | Co-clustering MAE | ELBO minus evidence | Fit objective | Enumerated ELBO | Iterations | Min relative increase | Uniform TV |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hard, K=1 | 9.77229597127459e-51 | 0.0 | 0.0 | -23.06472380928494 | -23.06472380928494 | 2 | 0.0 | 0.0 |
| plugin, K=1 | 9.185023758784766e-10 | 0.0 | -5.582088746791669e-08 | -23.064723865105847 | -23.064723865105826 | 2 | -6.161294103633873e-16 | 0.0 |
| hard, K=2 | 0.5000000000000007 | 1.1620377240745966e-15 | -0.6931471805599969 | -37.74796473558891 | -37.74796473558896 | 2 | 1.0969966701089916e-07 | 0.4999992978747189 |
| plugin, K=2 | 0.49999999999999967 | 1.3603424552327487e-09 | -0.696256803928641 | -37.75107435895761 | -37.7510743589576 | 2 | 6.505695001001919e-07 | 0.4999992971945475 |

At `K=1` the configuration total variation is numerical zero for both objectives. Equal totals make depth uninformative, which is why the factorized family can match this posterior. The plugin's minimum relative increase at equal `K=1` is negative and has magnitude about `6e-16`, inside the `1e-8` decrease tolerance. It was not raised.

At `K=2` the configuration total variation is one half for both objectives, and the hard ELBO sits `0.6931471805599969` below the log evidence. `log(2)` printed in this environment is `0.6931471805599453`. Co-clustering MAE on the hard fit is `1.1620377240745966e-15`. Uniform TV is about one half, so `q(Z)` is peaked while the exact marginal is flat. That is the reverse-KL mode gap on an exchangeable posterior. It is not a failure of the permutation alignment, and the specification does not require this distance to be zero.

### 6.2 Unequal totals

| Objective | Configuration TV | Co-clustering MAE | ELBO minus evidence | Fit objective | Enumerated ELBO | Iterations | Min relative increase | Uniform TV |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hard, K=1 | 2.9436260011855376e-64 | 0.0 | 0.0 | -44.72154457592656 | -44.72154457592657 | 2 | 0.0 | 0.0 |
| plugin, K=1 | 2.308406186123423e-12 | 0.0 | -1.9831958297800156e-10 | -44.721544576115434 | -44.72154457612489 | 2 | 0.0 | 0.0 |
| hard, K=2 | 0.5000005780983002 | 5.690483514594483e-07 | -0.6931483365769644 | -32.23528067913309 | -32.23528067913311 | 3 | 0.0 | 0.4999081063847451 |
| plugin, K=2 | 0.5000004563711556 | 1.9885296441818606e-06 | -0.709237573665785 | -32.2485460363636 | -32.25136991622193 | 30 | 1.1778035017498988e-05 | 0.4999069880027119 |

The `K=1` unequal generator draw also has configuration total variation at numerical zero. That draw is a point mass, and a point mass factors. It is not a demonstration that the hard multinomial factors for every unequal catalogue. The coupling check is a constructed problem: allele counts 0, depths 0, reads `(10, 10)`, states `(2,0)` and `(2,1)`, one cell, `K=1`. The total variation between the exact configuration posterior and the product of its block marginals is `0.10050125312472824`.

On unequal `K=2`, the hard fit stops at iteration 3 with a minimum relative increase of 0. Configuration TV is `0.5000005780983002` and co-clustering MAE is `5.690483514594483e-07`. The plugin fit uses all 30 allowed iterations. Its minimum relative increase is `1.1778035017498988e-05`, which is still above `1e-6`. Its configuration TV is `0.5000004563711556`. Its fit objective is `-32.2485460363636` and its enumerated configuration ELBO is `-32.25136991622193`. The difference, fit objective minus enumerated ELBO, printed while preparing this report, is `0.0028238798583331004`. The plugin objective is not bounded by the hard evidence. The stored `elbo_minus_evidence` for that plugin row is `-0.709237573665785`, from the configuration ELBO, while the hard row is `-0.6931483365769644`.

### 6.3 Gradient check

Finite differences use step `1e-5` on non-uniform `N(0,1)` logits from `default_rng(1)`, with π and u both random, on the unequal `K=2` simulation from seed 6. The analytic plugin gradient includes `-log(ũ/u)`. The likelihood-only gradient drops that term and is compared with the same finite difference of `J`.

| Gradient | Max absolute error |
| --- | --- |
| Plugin, full objective J | 1.5594023849985206e-09 |
| Plugin, likelihood only | 0.20446530705008847 |
| Hard ELBO | 7.421842029842196e-10 |

The likelihood-only gradient misses `J` by `0.20446530705008847`. The full plugin gradient matches the finite difference to `1.5594023849985206e-09`. The hard gradient matches to `7.421842029842196e-10`. The hard fit itself uses the closed block update. The hard gradient is retained for this check.

### 6.4 Scale and whole-genome doubling

Totals `(2, 3)`, `ε_ρ = 1e-3`, equal block weights. `ρ = (1.001, 1.501)`, `2ρ = (2.002, 3.002)`, biological doubling `ρ(2τ) = (2.001, 3.001)`.

| Quantity | Value |
| --- | --- |
| f(ρ) | 0.40007993605115905 |
| f(2ρ) | 0.40007993605115905 |
| f(ρ(2τ)) | 0.40003998400639745 |
| Multiplicative absolute gap | 0.0 |
| Biological absolute gap | 3.9952044761593086e-05 |

In this Python, `1001/2502` prints as `0.40007993605115905` and `2001/5002` prints as `0.40003998400639745`. Both match the stored frequencies with absolute difference 0. `125/3128751` prints as `3.995204476163172e-05`. The stored biological gap is the subtraction of the two stored frequencies, `3.9952044761593086e-05`. Multiplicative rescaling leaves the frequency unchanged. Biological doubling with the additive floor does not.

### 6.5 Symmetry

From `init_symmetric`, four deterministic sweeps, tolerance 0, seed argument 7, on the unequal seed-6 simulation: column gaps of π and of u are both 0. Uniform `(π̃, ũ)` stayed a fixed point.

The symmetry-breaking dataset uses seed 11, states `(2,0)` and `(2,1)`, labels `[0,0,0,1,1,1]`, and depth at least 20. It is not drawn from the four generator child streams. The hard ELBO from the reference start gives column gaps 1 and 1, adjusted Rand index 1, and Hungarian `L1` cost `2.195255207480797e-12`.

| Quantity | Value |
| --- | --- |
| Symmetric column gap, π | 0.0 |
| Symmetric column gap, u | 0.0 |
| Separated column gap, π | 1.0 |
| Separated column gap, u | 1.0 |
| Adjusted Rand index | 1.0 |
| Hungarian L1 | 2.195255207480797e-12 |

## 7. V3

V3 is an extension: coordinate ascent on a negative-binomial ELBO with frozen dispersion. The negative binomial is the mean-dispersion form, `Var = mean + dispersion * mean²`. `scale_anchor="none"` requires numeric library size and `μ0`, returns the message `whole-genome duplication is not identified`, and sets `wgd_call` to null. The ELBO does not estimate the size factor. `φ` stays frozen.

### 7.1 Enumeration grid, seed 3

Generator `gen_v3_fixed_theta`, seed 3, unequal states, allele depth 20, `μ0 = 10`, dispersion 0.1, library size 1, `N=2`, `M=6`. `K=1` was called with `max_iterations=1` and `tolerance=0`. `K=2` was called with `max_iterations=30` and tolerance `1e-6`. Exchangeability gaps: 0 at `K=1`, and `4.440892098500626e-16` at `K=2`.

| K | Configuration TV | Co-clustering MAE | ELBO minus evidence | Fit objective | Enumerated ELBO | Iterations | Min relative increase | Uniform TV | wgd_call |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.2781529461539778e-74 | 0.0 | 0.0 | -51.8249309841275 | -51.8249309841275 | 1 | 0.5688869690428799 | 0.0 | null |
| 2 | 0.9385869284318676 | 0.4535453755014475 | -2.8594489222738275 | -53.90027932328008 | -53.900279323280074 | 7 | 8.351681962339886e-07 | 0.4985296166026441 | null |

At `K=1`, one coordinate update reaches configuration TV `1.2781529461539778e-74`, co-clustering MAE 0, and ELBO equal to the log evidence (`elbo_minus_evidence` is 0, and the fit objective equals the enumerated ELBO). The minimum relative increase `0.5688869690428799` is the increase of that single forced update. The call did not continue, because `max_iterations` was 1. This is the exact categorical update at `K=1`, measured on this draw.

At `K=2`, the same seed stops after 7 iterations because the minimum relative increase `8.351681962339886e-07` is below `1e-6`. Configuration TV is `0.9385869284318676`. Co-clustering MAE is `0.4535453755014475`. Uniform TV is `0.4985296166026441`, so `q(Z)` is peaked. The ELBO is `2.8594489222738275` below the log evidence. The factorized approximation did not recover the pairwise co-clustering of this weak draw. This run is not a successful clone recovery.

### 7.2 Symmetry-breaking dataset

Seed 11, anchor `simulator_truth`. Column gaps of π and of u are both 1. Adjusted Rand index against the simulator labels is 1.

| Quantity | Value |
| --- | --- |
| Column gap, π | 1.0 |
| Column gap, u | 1.0 |
| Adjusted Rand index | 1.0 |

### 7.3 Propositions B and C

Proposition C is the mean identity `(s, ρ)` and `(c s, ρ/c)`. On counts `[0, 3, 10, 40]`, dispersion 0.1, the unit test compares `log_nb_pmf` at means `1 * 10 * 2` and `2 * 10 * 1` and requires the maximum absolute gap to be below `1e-10`. The same expression, printed while preparing this report, has maximum absolute gap `0.0`. The example stores `loglik_s1_rho2_minus_s2_rho1` as `0.0` on its recorded count.

The JSON field `v3.proposition_c_loglik_abs` is also `0.0`. In `examples/measure_stage1.py` that field subtracts `log_nb_pmf(counts, 20, 0.1)` from itself. The value coincides with the identity because both products equal 20. The expression in the script does not spell the two products.

Proposition B is a likelihood comparison on one negative-binomial draw, not an identity. Seed 1, the recorded seed, draws count 19. `loglik(mean 20) - loglik(mean 10)` is `1.4113082955021907`. The same draw from seed 0, printed while preparing this report, has count 9 and gap `-1.465512429015618`. The larger mean does not win on every seed.

| Quantity | Value | Where |
| --- | --- | --- |
| Count, seed 1 | 19 | JSON and example |
| Log-likelihood gap, seed 1 | 1.4113082955021907 | JSON and example |
| Count, seed 0 | 9 | printed while writing this report |
| Log-likelihood gap, seed 0 | -1.465512429015618 | printed while writing this report |
| Proposition C absolute gap on four counts | 0.0 | printed while writing this report |
| JSON `proposition_c_loglik_abs` | 0.0 | self-difference in the measurement script |
| Floor mean gap, `10 * 2.002 - 10 * 2.001` | 0.00999999999999801 | JSON |
| Example floor mean gap, `10 * 1e-3` | 0.01 | example JSON |

The two floor gaps are the same quantity at two float evaluations: `0.00999999999999801` and `0.01`.

### 7.4 Example §11.3, fit seed 0

`python -m clonophase.example_11_3` fits V3 at seed 0 and evaluates Propositions B and C at seed 1. Anchor `none`. Both fits store the message `whole-genome duplication is not identified` and `wgd_call` null. `v2_printed` in the example payload is `specified but not a standard experiment`.

| Quantity | K=1 | K=2 |
| --- | --- | --- |
| Configuration TV | 4.037408799506653e-76 | 0.5000067813983409 |
| Unpermuted configuration TV | 4.037408799506653e-76 | 0.5000067813983409 |
| Co-clustering MAE | 0.0 | 6.965233106511678e-06 |
| Fit ELBO | -54.86668634122966 | -54.48343071801838 |
| Enumerated ELBO | -54.866686341229666 | -54.48343071801844 |
| Log evidence | -54.866686341229666 | -53.790269978197045 |
| Iterations | 2 | 3 |
| Minimum relative ELBO increase | 0.0 | 1.914484316331182e-13 |
| Posterior mass | 1.0 | 1.0000000000000022 |
| q mass | 1.0 | 1.000000000000001 |
| Permutation | [0] | [0, 1] |

`K=1` configuration TV is `4.037408799506653e-76`. The fit ELBO and the log evidence agree at `-54.86668634122966` and `-54.866686341229666`. `K=2` configuration TV is `0.5000067813983409` under the identity permutation. Co-clustering MAE is `6.965233106511678e-06`. The fit ELBO is `-54.48343071801838` and the log evidence is `-53.790269978197045`. Their difference, computed from those stored values, is `-0.6931607398213373`, beside `-log(2) = -0.6931471805599453`. Co-clustering matched on this draw while the configuration distance stayed near one half. Objective traces:

- `K=1`: `[-154.04481607493014, -54.86668634122966, -54.86668634122966]`
- `K=2`: `[-121.34540069798186, -56.992517211970544, -54.48343071802881, -54.48343071801838]`

Example proposition block, seed 1: count 19; means of `(s=1, ρ=2)` and `(s=2, ρ=1)` both 20; mean of `(s=1, ρ=1)` is 10; `loglik_s1_rho2_minus_s2_rho1` is 0; `loglik_rho2_minus_rho1` is `1.4113082955021907`; `ρ(τ)` for total 2 is 1.001; biological double is 2.001; twice the floored `ρ` is 2.002.

## 8. Co-clustering

Pairwise co-clustering is an evaluation metric. It does not enter a likelihood or an update. Under `q` it is `Σ_k π̃_jk π̃_j'k`. Under the enumerated posterior it is the probability that two cells carry the same clone label. A common permutation of clone labels leaves both values unchanged. The reported distance is the mean absolute deviation over pairs `j < j'`. At `K=1` every entry is 1, and the measured MAE is 0 on the V2 and V3 `K=1` rows and on the example `K=1` fit.

The metric separates two situations that configuration TV does not. On the example seed-0 `K=2` fit, configuration TV is about one half and co-clustering MAE is `6.965233106511678e-06`. On the V3 seed-3 `K=2` fit, configuration TV is `0.9385869284318676` and co-clustering MAE is `0.4535453755014475`. The V1 Gibbs co-clustering MAE against the enumerated posterior is `2.9083017460232895e-05`.

## 9. Baseline

`independent_product` is a software baseline. It is not the 2024 XClone caller.

| Comparison | Mean block-marginal TV |
| --- | --- |
| V3, K=1, seed 0, uniform-prior product | 5.64237288394698e-36 |
| V2 unequal, seed 1, total depth 80, `independent_log_rho` | 0.4999999999999991 |

The JSON note is: uniform prior makes an extra prior factor constant on V3; the multinomial normalizer does not factor. The V3 product TV of `5.64237288394698e-36` is that constant-prior identity on this draw. The V2 independent-depth TV of `0.4999999999999991` is the baseline missing the multinomial coupling.

## 10. Switch-latent guard

This table is a guard against adding a switch latent `q(s)`. It is not a fitted model. Depth 20. `P(a | L) = 0.5 * (0.95^20 + 0.05^20)`. `P(a | balanced) = 2^(-20)`.

| Quantity | Value |
| --- | --- |
| P(a given L) | 0.17924296120427094 |
| P(a given balanced) | 9.5367431640625e-07 |
| Bayes factor | 187949.8672877296 |
| log P(a given L) | -1.719013068310957 |
| Mean-field score | -30.470255679415406 |
| log Bin(0; 20, 0.5) | -13.862943611198906 |

The mean-field score is below the balanced binomial log probability. The guard argues against a switch latent inside the factorized family. It does not forbid `q(Z) q(Y)`.

## 11. Hardware measurements

Each scaling row is one V3 sweep in a fresh process, seed 0, `K=7`, `T=16`, chunk 32. High-water mark and resident set are read from `/proc/self/status` and reported in MiB. `delta_hwm_mib` is the growth during the sweep. The string `well under 100 MB at M=200, N=200, K=7, T=16, chunk 32` is stored on each row as `theoretical_standard_rss`. It is a theoretical label. The measured process high-water marks are the `hwm_mib` column and include the interpreter, which is already about 58–65 MiB before the sweep.

| Cells | Blocks | Seconds | Seconds per million cell-blocks | HWM MiB | Delta HWM MiB | RSS MiB | Objective |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 20 | 0.007328102001338266 | 7.328102001338266 | 59.1796875 | 1.06640625 | 59.1796875 | -7219.169654583967 |
| 50 | 100 | 0.030528972998581594 | 6.105794599716319 | 61.015625 | 2.75 | 60.21875 | -34848.0097818679 |
| 50 | 500 | 0.15134420200047316 | 6.053768080018926 | 71.1015625 | 11.23828125 | 61.546875 | -170355.25473845395 |
| 100 | 20 | 0.01106860400250298 | 5.53430200125149 | 59.296875 | 1.23828125 | 59.296875 | -13369.829213635427 |
| 100 | 100 | 0.050491406000219285 | 5.0491406000219285 | 61.76953125 | 2.92578125 | 60.37109375 | -72053.99657129405 |
| 100 | 500 | 0.2584786260013061 | 5.169572520026122 | 74.125 | 12.5703125 | 64.5 | -343898.74440182233 |
| 200 | 20 | 0.017308648999460274 | 4.327162249865069 | 59.51171875 | 1.19140625 | 59.51171875 | -28085.43641441459 |
| 200 | 100 | 0.09674643899779767 | 4.837321949889883 | 61.99609375 | 2.55859375 | 60.734375 | -140798.84175451036 |
| 200 | 500 | 0.44018872900051065 | 4.4018872900051065 | 76.9375 | 12.1796875 | 67.6484375 | -704466.9772594653 |

The largest delta high-water mark is `12.5703125` MiB, at 100 cells and 500 blocks. The largest high-water mark is `76.9375` MiB, at 200 cells and 500 blocks. Both are under the 2048 MiB and 64 MiB checks. No 6 GiB abort fired.

Seconds per million cell-blocks fall from `7.328102001338266` at 50×20 to `4.4018872900051065` at 200×500. The ratio of the 200×500 rate to the 100×100 rate (`5.0491406000219285`) was printed while preparing this report as `0.8718092124402297`. The acceptance check is a ratio below 50.

Standard point, 200 cells by 200 blocks, seed 0, same `K` and `T`, fresh process:

| Model | Seconds | Seconds per million | HWM MiB | HWM before | Delta HWM | RSS MiB | Objective |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v3 | 0.1707072489989514 | 4.267681224973785 | 66.0703125 | 61.4296875 | 4.640625 | 62.69921875 | -279033.0187213056 |
| v2_plugin | 0.08446977200219408 | 2.111744300054852 | 65.06640625 | 59.12890625 | 5.9375 | 63.65234375 | -203457.5259512468 |

V3 at this point: 0.1707072489989514 seconds, high-water mark 66.0703125 MiB, delta 4.640625 MiB. The plugin: 0.08446977200219408 seconds, high-water mark 65.06640625 MiB, delta 5.9375 MiB. The theoretical cost stored beside these rows is `O(NMKT)` per sweep.

## 12. Limitations

- `v2_printed` is specified and is not built. A Monte Carlo of order 10^6 was not run.
- The reference arithmetic is CPU float64. No CUDA timing is in this report.
- The package reads count matrices. It does not read BAM or FASTQ, and this stage used no tumor dataset, no genome build, and no external caller output.
- Diploma figures are not ground truth. Hungarian cost and the adjusted Rand index score simulator labels.
- The additive floor `ε_ρ = 1e-3` leaves a biological-doubling frequency gap of `3.9952044761593086e-05`. Multiplicative scaling of the floored vector leaves the frequency unchanged.
- Proposition B depends on the draw. Seed 1, count 19, favors mean 20 by `1.4113082955021907`. Seed 0, count 9, favors mean 10 by `1.465512429015618` in the other direction.
- Mean-field at `K=1` is exact for V3 on the measured draws, and for the V2 equal-total catalogue because depth is uninformative. The unequal V2 generator draw at `K=1` is a point mass. The coupling counterexample is the depth-0 problem with reads `(10, 10)` and product-marginal TV `0.10050125312472824`.
- At `K=2`, configuration TV near one half on the random grids is the exchangeable mode gap. The V3 seed-3 grid is weaker than that: TV `0.9385869284318676` and co-clustering MAE `0.4535453755014475`. The seed-11 symmetry datasets reach adjusted Rand index 1 for both V2 and V3.
- The plugin objective is historical. On unequal `K=2` its stored objective and the configuration ELBO differ by `0.0028238798583331004`.
- The V1 effective sample size equals the number of kept draws because the binary series was constant. It is not a mixing diagnostic beyond that definition.
- Phasing θ is clipped to `[1e-12, 1-1e-12]`. The measured phasing run does not record whether the clip bound. It halted after one iteration on the small integer example.
- The V3 product baseline TV of `5.64237288394698e-36` is the uniform-prior constant on that draw.
- Process high-water marks of about 59–77 MiB include the interpreter. The sweep deltas are 1.07–12.57 MiB. The phrase "well under 100 MB" in the JSON is the theoretical label, not the measured resident set.
- Setuptools 72.1.0 required the license text table. A newer setuptools prefers the SPDX license string.

## 13. Remaining issues

- The `K=2` variational gap on weak exchangeable data remains. The specification does not require that gap to be zero. Closing it would be a different algorithm.
- `v2_printed` remains unimplemented.
- No real count matrix has been fit. Calibration on tumor data is outside this stage.
- `examples/measure_stage1.py` stores `v3.proposition_c_loglik_abs` by subtracting a log probability from itself. A reader who wants the two-product expression should use the unit test or the print recorded in §7.3, which is 0.0.
- The plugin run on unequal `K=2` stopped at the imposed cap of 30 iterations with relative increase `1.1778035017498988e-05`, still above the tolerance.
- The phasing measurement on this integer draw does not exercise a long EM path.
- The license field form is tied to setuptools 72. A rebuild on a newer setuptools may want the SPDX string.
- There is no public git remote and no PyPI release. This report does not create either.

## 14. Original XClone tree

`the separate XClone tree` is not a git repository, so this report does not cite a git status. No source file in that tree was edited by the ClonoPhase implementation or by this report. While preparing the report, one pytest process was started with that directory as the working directory. It wrote `.pytest_cache` and three pytest bytecode files under `__pycache__`. Those generated files were removed. XClone source files were not part of that write.

## 15. Regenerating the record

From `the repository root`, with the package installed editable:

```bash
python -m pytest -q --tb=line
python examples/measure_stage1.py
python -m clonophase.example_11_3
```

`measure_stage1.py` overwrites `stage1_measurements.json`. Scaling seconds and resident-set readings are process measurements and will not match this file digit for digit on another run. The seeded likelihood, posterior, and gradient values are deterministic given the same NumPy. Re-running the scaling curve also replaces the timings in §11.

## 16. Build check

Built on 2026-12-17 with setuptools 72.1.0 into `dist/`. Nothing was uploaded.

- Source distribution: `dist/clonophase-0.1.1.tar.gz`. It contains `SPEC.md`, `CHANGELOG.md`, `STAGE1_FINAL_REPORT.md`, `stage1_measurements.json`, `LICENSE`, `README.md`, `pyproject.toml`, `.gitignore`, the tests, and the examples.
- Wheel: `dist/clonophase-0.1.1-py3-none-any.whl`. It contains the `clonophase` modules, `LICENSE`, and package metadata. The report, the specification, and the tests travel in the source distribution.

`build/` and `src/clonophase.egg-info/` are produced while packaging and were removed after the archives were written. They are ignored by `.gitignore`.

## 17. Addendum, 2026-12-17, package 0.1.2

This addendum closes the reconstruction items in §13. It does not replace the tables above. `stage1_measurements.json` was not regenerated. Its effective-sample-size value 1600 and its Proposition C field remain the historical record of the script that wrote them.

- Proposition C in `examples/measure_stage1.py` now evaluates the two parameterizations separately. A later recomputation on counts `[0, 3, 10, 40]` has maximum absolute gap 0.0. The unit test checks that the script names both calls.
- A constant kept-label series is `ess_status="constant_chain"` with a non-finite size. The length of that series is not reported as a sample size. An alternating series of 40 ones and 40 zeros, computed while preparing the Stage 2 audit, has status `computed` and size 2.999062792877226.
- The reference phasing start remains `theta = p = 1/2`, which does not move. On the 8 by 6 matrix in the phasing test, a supplied start at 0.2 takes 3 iterations and ends at log-likelihood -272.7149047825154, above the fixed-point value -280.0314609462179.
- The `K=2` gap in §7.1 is explained in `STAGE2_NOVELTY_AUDIT.md`. Seeds 3 and 4 of `gen_v3_fixed_theta` at allele depth 20 assign both clones the states `[[1, 1], [0, 0]]`. The exact posterior does not separate those clones. The fit is not described as clone recovery.
- `v2_printed` remains unimplemented.
- The 0.1.1 archives named in §16 were removed when the 0.1.2 archives were built. Section 16 remains the historical build note.
