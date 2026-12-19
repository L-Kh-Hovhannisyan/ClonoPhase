# Changelog

## 0.1.0.dev3 — 2026-12-19

Metadata release. The distribution version is `0.1.0.dev3`. Specification `0.1.2` is unchanged. The regional runner's internal label stays `clonophase_revision.__version__ == "0.2.0"`. No threshold, seed, window rule, update, or archived result was changed. Tags `v0.1.0.dev1` and `v0.1.0.dev2` stay on their original commits.

- The package summary is now "Quantitative analysis of genomic dosage, allelic imbalance, and transcriptional divergence in single-cell clonal populations." The same sentence is the GitHub and PyPI description.
- The README introduction states the biological comparison, the regional DNA–RNA window analysis, allelic imbalance, clonal partitions, and the fixed reproduction path. Names of the historical fitted models remain in `SPEC.md`, `docs/IMPLEMENTED.md`, and the technical section of this README.
- `CITATION.cff` records Zenodo concept DOI `10.5281/zenodo.25417843`. Version DOI `10.5281/zenodo.25417844` identifies release `0.1.0.dev2`.

## 0.1.0.dev2 — 2026-12-19

Documentation release. The distribution version is `0.1.0.dev2`. Specification `0.1.2` is unchanged. The regional runner's internal label stays `clonophase_revision.__version__ == "0.2.0"`. No threshold, seed, window rule, update, or archived result was changed. Tag `v0.1.0.dev1` still points at the first public commit.

- The README no longer says that this tree has not been published. The public repository is <https://github.com/L-Kh-Hovhannisyan/ClonoPhase>. Tag `v0.1.0.dev1` is the first GitHub prerelease.
- `docs/IMPLEMENTED.md` and `RELEASE_READINESS.md` separate that earlier review from the current publication status.
- The PyPI project name is `clonophase`. This developmental release is installed with `python -m pip install --pre clonophase==0.1.0.dev2`.

## 0.1.0.dev1 — 2026-12-19

Public packaging release. The distribution version is `0.1.0.dev1`. Specification `0.1.2` is unchanged. The regional runner's internal label stays `clonophase_revision.__version__ == "0.2.0"`. No threshold, seed, window rule, or update was retuned. Archived numerical results were not recomputed.

- One installable project, `clonophase`, now discovers both `src/clonophase` and `clonophase_revision/src/clonophase_revision`.
- Author code is released under the MIT License, copyright Lilya Hovhannisyan, 2026. Earlier changelog sections described an Apache-2.0 draft. That license text is replaced for this distribution. The historical notes below are kept as written.
- Dependencies are lower bounds (NumPy, SciPy, scikit-learn, pandas, matplotlib, PyYAML). The exact pins previously listed under `clonophase_revision/pyproject.toml` remain a record of a target environment. The regional tables were computed with Python 3.12.3, NumPy 1.26.4, pandas 2.1.4, SciPy 1.11.4, and scikit-learn 1.4.1.post1.
- `examples/synthetic_regional.py` calls the frozen regional functions on a few synthetic rows. It does not read a patient matrix.
- Example scripts that write JSON now place the same filenames at the repository root through `Path(__file__)`.
- Patient matrices, raw reads, local configuration, GENCODE, and MSigDB gene sets are not part of the distribution.
- `clonophase_revision.clones._clean` still turns missing clone-table entries into empty strings. It no longer calls `fillna("")` on a float column, which pandas 3 warns will raise. The clone-partition rule is unchanged.

## 0.1.3 — 2026-12-17

Specification 0.1.2. The V1, V2, and V3 updates are unchanged. `v2_printed` stays specified and is not built.

- The phasing start `theta = p = 1/2` is stationary on every count matrix. It remains available as `init="symmetric"`. The reference start is `init="correlation"`: windows are oriented by covariance with an anchor window, and haplotype proportions are the M-step at that orientation. `init="random"` is the diploma Algorithm 1 random start, drawn from Uniform(0.05, 0.95) with the recorded seed. Passing `initial_theta` or `initial_switch` is `init="supplied"`.
- `examples/measure_stage1.py` and the phasing check in `examples/stage2_pilot.py` call `init="symmetric"` so those archived measurements keep their original start. They were not re-run.
- `V1_APPLIED_NOVELTY_AUDIT.md` is the DNA-to-RNA investigation. The decision is NO-GO. No new estimator was added. `examples/v1_applied_experiment.py` writes `v1_applied_results.json`. `examples/v1_applied_figures.py` draws the figures from that file.

## 0.1.2 — 2026-12-17

Corrections after `STAGE1_FINAL_REPORT.md`. The mathematical specification stays 0.1.1. `v2_printed` stays specified and is not built.

- Proposition C in `examples/measure_stage1.py` now evaluates `log_nb_pmf` at means `1 * mu0 * 2` and `2 * mu0 * 1` separately. The archived `stage1_measurements.json` field was a self-difference. Both expressions equal 0 on counts 0, 3, 10, and 40.
- A constant Gibbs series is reported as `ess_status="constant_chain"` with NaN effective sample size. The length of a stuck chain is not treated as evidence of mixing.
- The phasing start `theta = p = 1/2` is a fixed point on every count matrix, so the reference EM stops in one iteration. `initial_theta` and `initial_switch` are optional experimental starts. The reference start is unchanged.
- The weak-signal V3 `K=2` measurement is diagnosed in `v3_failure_diagnosis.json` and interpreted in `STAGE2_NOVELTY_AUDIT.md`. Seeds 3 and 4 at allele depth 20 drew identical copy-number states for both clones. The exact posterior does not separate those clones. No new inference method is added.
- `examples/stage2_pilot.py` writes `stage2_pilot_results.json`. The pilot is synthetic. The Stage 2 decision in `STAGE2_NOVELTY_AUDIT.md` is NO-GO for all four applied directions.

## 0.1.1 — 2026-12-17

Stage 1.1 of `SPEC.md` was approved. The seven corrections below match the sections of `SPEC.md` that they name. Stages 1.2–1.8 implement that approved specification.

### Evaluation extension

Label-invariant pairwise co-clustering is defined in §11.6. For two cells it is \(\sum_k \tilde\pi_{jk}\tilde\pi_{j'k}\) under \(q\), and the posterior probability that those cells share a clone under the enumerated \(p\). A permutation of clone labels leaves both values unchanged. The mean absolute deviation over pairs is reported beside the configuration total variation of §11.5. It does not replace that total variation, the Hungarian \(L_1\) assignment, or any update. The diagnostic total variation of \(\tilde\pi\) against the uniform matrix is the mean over cells of \(\tfrac12\sum_k|\tilde\pi_{jk}-1/K|\).

`v2_printed` stays specified and is not a standard experiment. The implementation does not build it.

### Implementation record

Stages 1.2–1.8 are implemented in this tree. Measured results, the test run, limitations, and remaining issues are in `STAGE1_FINAL_REPORT.md`. The raw record is `stage1_measurements.json`, written by `examples/measure_stage1.py`.

The `0.1.1-draft` section below is the pre-implementation note and is unchanged. Its statements that stages 1.2–1.8 had not started, and that the doubling fractions had not been measured by a run, describe that draft.

## 0.1.1-draft — 2026-12-17

Mathematical revision of `SPEC.md` before Stage 1.1 approval. Historical diploma formulations remain in the specification and stay labeled Historical. Each item below is a correction of the previous draft, or a check that the previous draft did not contain. No inference code, simulator, or package was written. No novelty claim was added. The research scope is unchanged.

### Corrections

1. **Phasing EM stop (§3.2).** The printed rule compares \(Q(\Theta^{(t+1)}\mid\Theta^{(t+1)})\) with \(Q(\Theta^{(t)}\mid\Theta^{(t)})\). An earlier correction in this draft compared \(Q\) terms conditioned on different parameters. The reference stop is the relative increase of the closed-form observed-data log-likelihood \(\ell\), with denominator \(\max(1,|\ell|)\). The inequality \(Q(\Theta^{(t+1)}\mid\Theta^{(t)})-Q(\Theta^{(t)}\mid\Theta^{(t)})\ge 0\) may be logged. It is not a second stopping rule.

2. **Unused conditional betas in V1 Gibbs (§4.3, §11.1).** Every catalogue pair \((l,t)\) is drawn on every sweep, including \(u=v=0\), which is a draw from the prior. Skipping an unused pair freezes \(\Theta_{l,t}\) and is not the Gibbs kernel. Historical Algorithm 2 already loops over every \(t\in\tau\). That restriction is withdrawn.

3. **\(\Theta\) at the boundary (§4.3, §8).** `v1_gibbs` and `v1_hillclimb` initialize every \(\Theta_{l,t}\) at the prior mean \(\alpha/(\alpha+\beta)\in(0,1)\). The beta mode is \(0\) when \(t_0=0\) and \(1\) when \(t_1=0\). A binomial log-likelihood at that boundary is \(-\infty\) as soon as one read supports the other allele.

4. **KL term in the V2 plugin gradient (§5.5).** The Euclidean derivative of the plugin objective \(J\) is

   \[
   \frac{\partial J}{\partial\tilde u_{ikt}}
   =
   \sum_j\tilde\pi_{jk}\log\mathrm{Binomial}(A_{ij};D_{ij},\theta_t)
   +\rho_t\frac{n_{ik}-\bar R_k f_{ik}}{\bar\rho_{ik}}
   -\log\frac{\tilde u_{ikt}}{u_{ikt}}
   -1.
   \]

   The final \(-1\) is removed by the softmax Jacobian. \(-\log(\tilde u/u)\) is not. A uniform prior does not cancel it. Dropping it ascends \(\mathbb E_q[\log p]\) rather than \(J\). Finite differences on §11.2 target \(J\) for the plugin and \(\mathbb E_q[\log p]-\mathrm{KL}(q\|p)\) for the hard ELBO.

5. **Symmetric initialization of V2 and V3 (§5.5, §6.3, §11.5).** Uniform \((\tilde\pi,\tilde u)\) is a fixed point of every deterministic update in those sections. It is kept only as the diagnostic `init_symmetric`. The reference start, for both models, draws independent \(\mathcal N(0,1)\) logits and applies softmax, with a fresh draw for each clone.

6. **Mean-field at \(K=1\) for the multinomial (§5.4, §7, §11.2).** The previous draft required total variation below \(10^{-6}\) at \(K=1\) on states \((1,1)\) and \((2,0)\), and said the factorized family contains the posterior. Both totals equal 2, so the floored amplification is constant, depth does not depend on \(Y\), and exactness holds only for that reason. The general claim is withdrawn. For \(N>1\) and unequal totals, \(\log f(Y)\) couples the blocks and \(q(Y)=\prod_i q(y_i)\) does not contain the posterior. V3 still factors across blocks given \((Z,Y)\), so the \(10^{-6}\) tolerance at \(K=1\) remains there.

7. **Whole-genome doubling with an additive floor (§5.6, Proposition B, §11.2, §11.3).** For a positive vector \(v\), \(f(c\cdot v)=f(v)\) for every \(c>0\), including a floored \(v\). Biological doubling is the catalogue map \(\tau\mapsto 2\tau\). With \(\rho_t(\tau)=\tau_t/2+\varepsilon_\rho\),

   \[
   \rho(2\tau)=\tau+\varepsilon_\rho,
   \qquad
   2\rho(\tau)=\tau+2\varepsilon_\rho.
   \]

   These are proportional for every catalogue only if \(\varepsilon_\rho=0\) or every positively weighted total is the same. Otherwise \(f(\rho(\tau))\neq f(\rho(2\tau))\), and the negative-binomial means are not exactly doubled. Proposition C is unchanged: \((s,\rho)\) and \((cs,\rho/c)\) have the same mean for any positive \(\rho\). The floor does not identify library size separately from amplification.

### Checks added

- **V2-equal.** States \((1,1)\) and \((2,0)\). Negative control: depth is uninformative, and \(K=1\) mean-field is exact only because of that.
- **V2-unequal.** States \((2,0)\) and \((2,1)\), totals 2 and 3, fixed \(\theta\) equal to \(201/202\) and \(201/302\). Same 1024 configurations at \(K=2\). At \(K=1\), record total variation and do not require \(10^{-6}\).
- **Multiplicative scale, theoretical.** Totals \((2,3)\), \(\varepsilon_\rho=10^{-3}\): \(f_1(\rho)=f_1(2\rho)=1001/2502\). Require absolute error below \(10^{-12}\).
- **Biological doubling, theoretical.** \(f_1(\rho(2\tau))=2001/5002\). The gap is \(125/3128751\approx 3.995\times 10^{-5}\). Require it to exceed \(10^{-5}\). With \(\varepsilon_\rho=0\) the gap is below \(10^{-12}\). These fractions were not measured by a run.
- **Symmetry.** From `init_symmetric`, clone columns of \(\tilde\pi\) and \(\tilde u\) stay equal to \(10^{-12}\) after any number of deterministic sweeps. From the reference start, on a recorded dataset with distinct clone states and depth at least 20, the clones separate by more than \(10^{-3}\). Both checks apply to V2 and to V3.
- **Label switching (§11.5).** The exact marginal is \(P(z_j=k\mid\mathrm{data})=1/K\). Do not score a peaked \(q\) against that flat marginal. Compare configuration probabilities and report the minimum total variation over the \(K!\) permutations of the clone index, applied to both \(Z\) and \(Y\). Do not require that minimum to be 0 for \(K>1\). If the posterior is exchangeable, the permutation does not reduce the distance. A gap near one half is the reverse-KL mode gap. Hungarian \(L_1\) remains the match to simulator truth, not this calibration.
- **Generators (§11.4).** Four child streams from `numpy.random.SeedSequence(seed).spawn(4)`, in the order `gen_v1`, `gen_v2_fixed_theta`, `gen_v2_random_theta`, `gen_v3_fixed_theta`. Changing one does not change the others. JSON stores `generator_name` and `theta_source`. Enumeration of a fixed-\(\theta\) model reads only `gen_v2_fixed_theta` or `gen_v3_fixed_theta`. `gen_v2_random_theta` draws \(\theta_{i,t}\) once per block and state. The historical cell-tied draw of one \(\theta_i\) per cell is not implemented.

### Not in this revision

Stages 1.2–1.8 have not started. XClone is unchanged. Figures 5.1–5.3 are not treated as ground truth.
