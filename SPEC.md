# ClonoPhase mathematical specification

**Status:** approved 2026-12-17. Stages 1.2–1.8 implement this file. The approval was subject to consistency with `CHANGELOG.md`. The seven corrections in that file match the sections cited there.

**Spec version:** 0.1.2  
**Date:** 2026-12-17  
**Revision:** mathematical corrections in `CHANGELOG.md`. The label-invariant co-clustering metric in §11.6 was added after approval, as an evaluation extension. It does not change a likelihood or an algorithm. Version 0.1.2 adds the phasing initialization rule in §3.2. It does not change a V1, V2, or V3 update.  
**Package path:** the repository root that contains this file.  
**This file does not live in the XClone tree.** The separate XClone source tree stays unchanged.

**Sources.**

- Unpublished diploma `manuscript-2-110.pdf` (109 pages). Formal supervisor Yuanhua Huang. Project supervision acknowledged to Oliver Stegle. Earlier mentoring acknowledged to Yuri L. Pritykin. The author's name is not printed. Do not invent one.
- English rendering `Variational_Bayesian_Inference_in_Graphical_Models_for_Clonal_Structure.pdf`, used only as a check on the V2 chapter. It is not a second study.
- `CLONOPHASE_FULL_AUDIT.md`, both passes. The audit's NO-GO applies to a claim of methodological novelty. It does not forbid this reconstruction. This spec does not reopen the audit's research gaps.

**Three labels used below.**

| Label | Meaning |
| --- | --- |
| Historical | Printed in the diploma, including mistakes. |
| Corrected | The same model, with a mistake repaired. Not a new method. |
| Extension | Absent from the diploma, and required before the proposal can be executed. Not a novelty claim. |

An equation is not historical just because it is a natural reading of a paragraph. If the diploma did not write it, it is an extension.

---

## 1. What this reconstruction is

ClonoPhase reconstructs three successive formulations from the diploma.

| Name | Role in the diploma | Data | Inference as printed |
| --- | --- | --- | --- |
| V1 | §§4.3, pp. 33–45. BAF only. Transfer DNA clone labels to RNA cells. | scDNA and scRNA allele counts | Called Gibbs sampling. Algorithm 2 is a likelihood-accepting hill climb. |
| V2 | §§4.4, pp. 46–73. Joint BAF and read depth on scDNA. | `AD`, `DP`, `RD` | Variational inference. Hand-derived mean-field ELBO, optimized by Adam in TensorFlow 2 / TensorFlow Probability. That code is lost. |
| V3 | §4.4.5.1, pp. 64–66, and §6, pp. 99–100. Proposal only. | scDNA, same matrices | Not derived and not implemented. Plate diagram Figure 6.1 has no equations. |

Modern XClone 0.4.2 (Huang et al., Nature Communications 2024) is a different program: two hidden Markov models whose posteriors are multiplied. It is not V1, V2, or V3. ClonoPhase does not wrap it, does not copy its source, and does not describe it as the diploma.

This phase does not claim that any of the three formulations is new, better than CHISEL, SIGNALS, Alleloscope, SEACON, CNRein, CalicoST, or Numbat, or a solution of mirrored subclonal copy number. Publication targets later in the roadmap are GitHub, PyPI, and, if a note is written, a reconstruction manuscript. Zenodo is not a target. A novelty review is a separate later activity. It is not part of this specification.

---

## 2. Notation

Indices:

- blocks or segments \(i \in \{1,\ldots,N\}\);
- DNA cells \(j \in \{1,\ldots,M_G\}\), RNA cells \(h \in \{1,\ldots,M_E\}\), or, in V2 and V3, cells \(j \in \{1,\ldots,M\}\);
- clones \(k \in \{1,\ldots,K\}\);
- allele-specific states \(t \in \{1,\ldots,T\}\), each a pair \(c_t = (c_{t,m}, c_{t,p})\) of maternal and paternal integer copy numbers.

Counts:

- \(A_{ij}\): reads supporting the maternal allele (diploma matrix `AD`);
- \(D_{ij}\): reads covering a heterozygous site (`DP`);
- \(B_{ij} = D_{ij} - A_{ij}\);
- \(R_{ij}\): total read depth in the block (`RD`). The cell total is \(R_j = \sum_i R_{ij}\).

The diploma's subscript order swaps between \(a_{c,i}\) and \(a_{i,c}\) in the phasing section. This spec uses block \(\times\) cell throughout.

Indicators:

- \(I^G_j \in \{1,\ldots,K\}\): DNA clone label. In V1 it is an input.
- \(I^E_h \in \{1,\ldots,K\}\): RNA clone label. In V1 it is latent.
- \(z_{jk} = 1\) if cell \(j\) belongs to clone \(k\). One-hot in \(k\).
- \(y_{ikt} = 1\) if block \(i\) of clone \(k\) is in state \(t\). One-hot in \(t\).

\(\psi\) is the digamma function. \(\operatorname{gammaln}\) is \(\log\Gamma\). All verification arithmetic is float64. A probability vector is stored and updated in log space and normalized with log-sum-exp.

The diploma writes \(\mathrm{Multinom}(1; K, \pi)\) for a single draw. That is a categorical distribution. This spec says categorical.

---

## 3. Shared preprocessing

Preprocessing is not part of the V1, V2, or V3 posterior. It produces the matrices those models treat as observed. ClonoPhase consumes `AD`, `DP`, and `RD`. It does not read BAM or FASTQ in this phase.

### 3.1 Coverage story

**Historical (§4.1).** A Poisson story for reads on segment \(i\),

\[
X_i \sim \mathrm{Poisson}\big(S \cdot p_i \cdot Q(g_i) \cdot m_i\big),
\]

with library scale \(S\), copy number \(p_i\), GC adjustment \(Q(g_i)\), and mappability \(m_i\). The diploma uses this story to justify CellRanger DNA bins of 20 kb and a 70% mappability filter. \(Q\) and \(m\) do not appear in the V1, V2, or V3 likelihoods.

**Corrected.** Do not describe a fitted V1, V2, or V3 model as GC-corrected unless \(Q\) is an input covariate in that fit. This phase does not add \(Q\) to the likelihood.

### 3.2 Haplotype-switch EM inside a block

**Historical (§4.2.4, Statement 4.1, Algorithm 1).** Eagle2 phase is treated as reliable inside about 20–50 kb and possibly flipped between windows. Inside one block of \(N\) windows, flips are independent Bernoulli variables \(z_i \sim \mathrm{Bernoulli}(p_i)\). Cell \(c\) has allele counts \((a_{c,i}, b_{c,i})\) and a block-level haplotype proportion \(\theta_c\). If \(z_i = 1\) the window keeps its orientation. If \(z_i = 0\) the two alleles are swapped. The M-step printed as (4.1) is

\[
\theta_c^{(t+1)}
=
\frac{\sum_i \big(a_{i,c}\,\gamma_{i,1}^{(t)} + b_{i,c}\,\gamma_{i,0}^{(t)}\big)}{\sum_i r_{i,c}},
\qquad
\gamma_{i,j}^{(t)} = P(z_i = j \mid X, \Theta^{(t)}).
\]

The stable update for \(p_i\), printed immediately after that derivation, is

\[
p_i^{(t+1)}
=
\left(
1 + \exp\Big(
\operatorname{clip}_{[-C,C]}\big(
\log(1-p_i^{(t)}) - \log p_i^{(t)}
+ \sum_c (b_{c,i}-a_{c,i})\log\frac{\theta_c^{(t)}}{1-\theta_c^{(t)}}
\big)
\Big)
\right)^{-1},
\]

with \(C = 100\). Algebra check: this expression equals the sigmoid of \(\operatorname{logit}(p_i) + \sum_c (a_{c,i}-b_{c,i})\operatorname{logit}(\theta_c)\), which is the Bernoulli posterior responsibility when each window has its own \(p_i\). The M-step then sets the parameter equal to that responsibility. The two coincide.

**Historical stopping rule (Algorithm 1).** Continue while \(Q(\Theta^{(t+1)}\mid \Theta^{(t+1)}) - Q(\Theta^{(t)}\mid \Theta^{(t)}) > \varepsilon\).

**Corrected stopping rule.** The printed difference compares two auxiliary functions conditioned on different parameter values, and each is conditioned on itself. That quantity is not the EM ascent. The observed-data log-likelihood of this phasing model is closed form. For window \(i\),

\[
\begin{aligned}
\log L_{i,1}
&=
\sum_c \big(a_{c,i}\log\theta_c + b_{c,i}\log(1-\theta_c)\big), \\
\log L_{i,0}
&=
\sum_c \big(b_{c,i}\log\theta_c + a_{c,i}\log(1-\theta_c)\big), \\
\ell(\Theta)
&=
\sum_i \operatorname{logsumexp}\big(\log p_i + \log L_{i,1},\; \log(1-p_i)+\log L_{i,0}\big).
\end{aligned}
\]

Stop when the relative increase of this \(\ell\) falls below \(\varepsilon\),

\[
\frac{\ell(\Theta^{(t+1)}) - \ell(\Theta^{(t)})}{\max(1, |\ell(\Theta^{(t)})|)} < \varepsilon.
\]

EM guarantees \(\ell(\Theta^{(t+1)}) \ge \ell(\Theta^{(t)})\). A decrease above \(10^{-8}\) absolute is a bug. The matching M-step test, which may be logged and is not a second rule, is

\[
Q(\Theta^{(t+1)}\mid \Theta^{(t)}) - Q(\Theta^{(t)}\mid \Theta^{(t)}) \ge 0,
\]

with both terms conditioned on the same \(\Theta^{(t)}\). Do not form \(Q(\Theta^{(t+1)}\mid \Theta^{(t+1)})\), and do not subtract \(Q(\Theta^{(t)}\mid \Theta^{(t-1)})\). An optional parameter check \(\|\Theta^{(t+1)}-\Theta^{(t)}\|_\infty < \varepsilon\) may stop a run early. It does not replace \(\ell\). Implementation default, **extension:** \(\varepsilon = 10^{-6}\).

**Corrected numerical form.** Compute \(\gamma_{i,1}\) by log-sum-exp. Do not form the product of thousands of binomial factors. The clip at \(C = 100\) is retained only in a named historical option, `phasing_em_clipped`. The reference option, `phasing_em`, does not clip. A logit of magnitude 100 already saturates float64 sigmoid, so the clip is a hard assignment. Document that when the historical option is used.

**Historical initialization (Algorithm 1).** \(\Theta^{(0)}\) is initialized randomly. No distribution and no seed are printed.

**Diagnostic initialization, package 0.1.2.** \(\theta_c = p_i = 1/2\). This point is stationary on every count matrix. \(\operatorname{logit}(\theta_c) = 0\), so the printed update of \(p_i\) does not move, and \(\gamma_{i,1} = 1/2\), so the update of \(\theta_c\) returns \(1/2\). When every \(\theta_c = 1/2\), \(\ell\) does not depend on \(p\). The point remains available as `init="symmetric"`. It is not the reference start. The Stage 1 measurement of this start is unchanged.

**Corrected reference initialization.** `init="correlation"`, the default of `phasing_em` and of `phasing_em_clipped`. Let \(\delta_{i,c} = a_{i,c} - b_{i,c}\) and \(r_{i,c} = a_{i,c} + b_{i,c}\). The anchor window \(i^\star\) maximizes \(\sum_c |\delta_{i,c}|\), and the smallest index wins a tie. Window \(i\) is aligned when \(\sum_c \delta_{i,c}\delta_{i^\star,c} \ge 0\), and flipped otherwise. The anchor is aligned with itself. If \(\sum_{i,c} r_{i,c} > 0\),

\[
w = \frac12 + \frac12 \frac{\sum_{i,c}|\delta_{i,c}|}{\sum_{i,c} r_{i,c}}.
\]

Otherwise \(w = 1/2\). Set \(p_i^{(0)} = w\) for an aligned window and \(p_i^{(0)} = 1-w\) for a flipped window, then set \(\theta^{(0)}\) to the M-step (4.1) at responsibilities \(\gamma_{i,1} = p_i^{(0)}\). Clip every coordinate to \([10^{-12}, 1-10^{-12}]\). Any positive total absolute allele difference gives \(w > 1/2\), so the start is not the stationary point. Replacing \((\theta, p)\) by \((1-\theta, 1-p)\) leaves \(\ell\) unchanged. The anchor selects one of those two representatives. This initialization is a standard complete-data start for an existing EM. It is not a new estimator of clonal labels.

**Random initialization.** `init="random"` draws each coordinate independently from \(\mathrm{Uniform}(0.05, 0.95)\) with `numpy.random.Generator(seed)`. The bounds are an extension. If every coordinate is within \(10^{-8}\) of \(1/2\), \(p_0\) is set to \(0.9\) before clipping. This is the diploma's random start. It is not the reference start: a draw near \(1/2\) is a seed-dependent estimator.

**Supplied initialization.** Passing `initial_theta` or `initial_switch` overrides `init` and is recorded as `init="supplied"`. A missing vector stays at \(1/2\). Supplied coordinates are clipped to the same interval.

**Historical claim (p. 29).** DNA flips can be reused on RNA from the same patient.

**Corrected scope.** That reuse assumes the same heterozygous sites and the same reference panel, and it ignores RNA allelic dropout. The diploma later reports that RNA BAF was too sparse for the transfer (p. 97). V1 may accept a DNA-derived phase as an input. It must record that the phase was not re-estimated on RNA.

After EM, reads inside a block are summed. A switch that remains inside the summed block is not a latent variable of V1, V2, or V3. This phase does not put a switch indicator into the variational posterior. Section 9 says why that omission is not repaired by citing the audit's counterexample.

---

## 4. V1: BAF transfer from DNA to RNA

### 4.1 Inputs and latents

**Historical (pp. 34–39).**

Observed: \(A^G, D^G\) of shape \(N \times M_G\) and \(A^E, D^E\) of shape \(N \times M_E\).

Fixed before sampling, and marked as known in the plate diagram (p. 37):

- clone frequencies \(f = (f_1,\ldots,f_K)\), default \(f_k = 1/K\);
- configuration matrix \(T_{ik}\), the allele-specific state of segment \(i\) in clone \(k\);
- DNA labels \(I^G\).

Latent: RNA labels \(I^E\) and allele frequencies \(\Theta_{l,t} \in (0,1)\) for segment \(l\) and configuration \(t = (t_0, t_1)\).

The state catalogue excludes \((0,0)\). The diploma's default maximum total copy number is \(T_{\max} = 6\). Total copy number is not latent. It enters through \(T\), which the abandoned heuristic built from CellRanger.

**Historical prior.** \(\Theta_{l,t} \sim \mathrm{Beta}(\alpha_{l,t}, \beta_{l,t})\), with the beta mode set to the maternal copy fraction,

\[
\frac{\alpha-1}{\alpha+\beta-2} = \frac{t_0}{t_0+t_1}, \qquad \alpha \ge 1,\ \beta \ge 1.
\]

- If \(t_0 = 0\), then \(\alpha = 1\) and \(\beta = 1+\varepsilon\) for some \(\varepsilon > 0\).
- If \(t_0 > 0\), set \(\alpha = C > 1\) and

\[
\beta = (C-1)\frac{t_1}{t_0} + 1.
\]

Any \(C > 1\) is allowed. Larger \(C\) is a stronger prior. No numerical default is printed.

**Extension, implementation default.** \(\varepsilon = 0.01\) and \(C = 2\), overridable, both recorded in the result. These values are not from the diploma. The mode identity holds for every \(C > 1\):

\[
\frac{C-1}{(C-1)(t_0+t_1)/t_0} = \frac{t_0}{t_0+t_1}.
\]

If \(t_1 = 0\) and \(t_0 > 0\), the same formula gives \(\beta = 1\) and mode 1. If \(t_0 = t_1 = 0\), the state is outside the V1 catalogue.

**Historical likelihood.** Given the configuration of a cell, allele counts are independent binomials,

\[
A_{ij} \mid D_{ij}, X_{ij} \sim \mathrm{Binomial}(D_{ij}, X_{ij}),
\]

where \(X_{ij}\) is the \(\Theta\) entry of the segment's configuration under the cell's clone. Integrating \(\Theta\) gives a beta-binomial marginal likelihood. The sampler conditions on \(\Theta\) and uses the binomial. The diploma calls the model beta-binomial (p. 38). Both names are right at different levels of marginalization. The implementation samples the conditional binomial. It does not evaluate a beta-binomial pmf inside the sampler.

**Corrected joint density used by the reference sampler.** DNA labels are observed, so they contribute one binomial term, not a sum over clones.

\[
\begin{aligned}
p(A^G, A^E, \Theta, I^E \mid D^G, D^E, I^G, T, f)
&=
p(\Theta)
\prod_{j=1}^{M_G}\prod_{i=1}^{N}
\mathrm{Binomial}(A^G_{ij}; D^G_{ij}, \Theta_{i, T_{i, I^G_j}}) \\
&\quad\times
\prod_{h=1}^{M_E}
f_{I^E_h}
\prod_{i=1}^{N}
\mathrm{Binomial}(A^E_{ih}; D^E_{ih}, \Theta_{i, T_{i, I^E_h}}).
\end{aligned}
\]

Equation (4.2) writes a sum over a clone index in the DNA factor. With \(I^G\) fixed, that sum is the single term at \(k = I^G_j\). The RNA factor in (4.2) already multiplies by \(f_k\). The beta prior is not inside (4.2). It enters the posterior through (4.6).

### 4.2 Full conditionals

**Historical Statement 4.3, and the algebra it names.** For fixed labels,

\[
\Theta_{l,t} \mid \text{rest}
\sim
\mathrm{Beta}(\alpha_{l,t} + u_{l,t},\ \beta_{l,t} + v_{l,t}),
\]

\[
\begin{aligned}
u_{l,t}
&=
\sum_{j:\, T_{l, I^G_j}=t} A^G_{lj}
+
\sum_{h:\, T_{l, I^E_h}=t} A^E_{lh}, \\
v_{l,t}
&=
\sum_{j:\, T_{l, I^G_j}=t} B^G_{lj}
+
\sum_{h:\, T_{l, I^E_h}=t} B^E_{lh}.
\end{aligned}
\]

The diploma omits the expansion after the joint density. The update is the ordinary beta-binomial conjugate update under independent binomial observations. It is the conditional to implement.

**Historical Statement 4.2.** For fixed \(\Theta\),

\[
P(I^E_h = k \mid I^E_{-h}, A^E, D^E, f, \Theta)
\propto
f_k \prod_{i=1}^{N} \mathrm{Binomial}(A^E_{ih}; D^E_{ih}, \Theta_{i, T_{ik}}).
\]

The displayed proportionality (4.8) is this product. The printed proof swaps \(f\) and \(\Theta\) in one denominator. Implement (4.8) as displayed, in log space:

\[
\log P(I^E_h = k \mid \text{rest})
=
\log f_k
+
\sum_i \log \mathrm{Binomial}(A^E_{ih}; D^E_{ih}, \Theta_{i,T_{ik}})
-
\operatorname{logsumexp}_{k'}.
\]

DNA counts do not appear in this conditional. They appear in the conditional of \(\Theta\).

### 4.3 Two samplers that must not share a name

**Historical Algorithm 2 (pp. 42–43).** Initialize \(I^E\) at random. While the objective grows: draw every RNA label from its full conditional, draw every \(\Theta_{l,t}\) from Statement 4.3, and keep the pair only if \(\mathcal L\) increases. The diploma calls the result a MAP. The acceptance score is the likelihood \(\mathcal L(\Theta, I^E)\) in (4.2), which includes \(f\) and excludes the beta prior.

**Corrected description of Algorithm 2.** This is a stochastic hill climb with full-conditional proposals. It is not a Gibbs sampler. Its stationary distribution is not the posterior. Gibbs sampling does not, in the limit, return the MAP. The sentence on p. 40 that says it does is false. The MAP is the mode of the joint posterior. Neither the hill climb, which scores (4.2), nor a Gibbs sampler, which targets the posterior, is an algorithm for that mode.

**Corrected Gibbs sampler, reference name `v1_gibbs`.**

1. Initialize \(I^E\) from \(f\). Initialize every \(\Theta_{l,t}\) at its prior mean \(\alpha_{l,t}/(\alpha_{l,t}+\beta_{l,t})\), which lies in \((0,1)\). Record the seed. Algorithm 2 does not state an initial \(\Theta\). The mode \(( \alpha-1)/(\alpha+\beta-2)\) is an unsafe substitute: it equals \(0\) when \(t_0=0\) and equals \(1\) when \(t_1=0\). A binomial log-likelihood at \(\Theta\in\{0,1\}\) is \(-\infty\) as soon as a read supports the other allele, so the chain is no longer the Gibbs kernel on the interior parameter space. The prior mean is the corrected initial value for `v1_gibbs` and for `v1_hillclimb`.
2. For each RNA cell, sample \(I^E_h\) from the categorical distribution in Statement 4.2. Always accept the draw.
3. Sample every catalogue pair \((l,t)\), including pairs that no current label uses. The draw is Statement 4.3. If \(u_{l,t}=v_{l,t}=0\), that conditional is the prior \(\mathrm{Beta}(\alpha_{l,t},\beta_{l,t})\), and it is still drawn. Skipping the unused pair freezes \(\Theta_{l,t}\) at its initial value. The next time a cell receives configuration \(t\), the kernel would condition on a point that was not drawn from the prior. That is not Gibbs. Historical Algorithm 2 already loops over every \(t\in\tau\). The restriction to used pairs is withdrawn.
4. Repeat for \(S\) iterations.

The chain targets the joint posterior of \((I^E, \Theta)\) under the corrected density in §4.1. It does not target a point estimate. The reported RNA assignment is the posterior mean of the one-hot labels after burn-in, together with the sample itself. A single last state is not the posterior.

**Historical sampler, reference name `v1_hillclimb`.** Algorithm 2 as printed, so that a reproduction attempt can name what it reproduced. It is not the reference inference.

**Extension, defaults for `v1_gibbs`.** \(S = 2000\) iterations on the verification problem in §11, and \(S = 10^4\) only when the user asks for the historical iteration count from p. 76. Burn-in is the first 20% of iterations. The diploma specifies neither burn-in nor a convergence diagnostic. The result records both. Effective sample size is computed and reported. It is not used as a claim that the diploma's figures converged.

### 4.4 Label matching

**Historical (pp. 43–45).** Soft label matrix \(P \in \mathbb R^{M \times K}\) is matched to a reference matrix \(Q\) by minimum-cost assignment. The cost of a column pair is the \(L_1\) distance. The Hungarian algorithm is cited.

**Historical complexity.** \(O(K^4)\) time.

**Corrected complexity.** The Kuhn–Munkres algorithm is \(O(K^3)\) time and \(O(K^2)\) extra memory. For the diploma's \(K = 7\) the difference is irrelevant. The printed exponent is still wrong.

**Extension metric.** Also report the adjusted Rand index on hard labels after the same assignment. \(L_1\) on probability columns and adjusted Rand index answer different questions. The diploma reports only the assignment.

### 4.5 What V1 cannot identify

- RNA labels cannot be more accurate than the inputs \(I^G\) and \(T\).
- Segments are independent given the clone and \(\Theta\). The diploma assumes this. It is false for a real genome. This phase does not add a Markov prior.
- Maternal and paternal labels are those of the supplied phase. A global flip that swaps the two alleles inside every configuration, and swaps \(\Theta\) with \(1-\Theta\), leaves the likelihood unchanged.
- \(K\) is an input.
- At \(D_{ih} \in \{0,1\}\) the binomial likelihood is nearly flat across clones. The diploma's own 10x RNA experiment failed for this reason (pp. 77–78). That failure is a property of the likelihood at that depth.

---

## 5. V2: joint BAF and multinomial read depth

V2 is scDNA only. There is no RNA plate.

### 5.1 Printed model

**Historical inputs (p. 46).** Integer matrices `RD`, `DP`, `AD`, each \(N \times M\). User inputs \(K\) and a catalogue \(\tau\) of \(T\) pairs. The default catalogue has 16 states, each allele in \(\{0,1,2,3\}\), **including** \((0,0)\). V1 excluded \((0,0)\). Keep that difference.

**Historical latents and priors, (4.10).**

\[
z_j \sim \mathrm{Categorical}(\pi_j),
\qquad
y_{i,k} \sim \mathrm{Categorical}(u_{i,k}).
\]

**Historical BAF, (4.11)–(4.12).**

\[
\theta_{i,t} \sim \mathrm{Beta}(c_{t,1}+0.01,\ c_{t,2}+0.01),
\]

\[
p(AD, DP \mid Z, Y, \theta)
=
\prod_{i,j,k,t}
\mathrm{Binomial}(A_{ij}; D_{ij}, \theta_{i,t})^{z_{jk}\, y_{ikt}}.
\]

The prior parameters depend on the state and not on the block. The random variable \(\theta_{i,t}\) depends on the block. The pseudocount 0.01 is historical.

**Historical RDR, (4.13)–(4.15).**

\[
f_{i,k}(Y, m, \gamma)
=
\frac{m_i \exp(\gamma_{t(i,k)})}{\sum_{b=1}^{N} m_b \exp(\gamma_{t(b,k)})},
\]

where \(t(i,k)\) is the state selected by \(y_{i,k}\). The printed fraction writes \(P(y_{ikt}=1)\) in place of the indicator. In the generative model that factor is the indicator. Section 5.4 separates the later plug-in, which puts a probability in the same place.

\[
R_{\cdot j} \mid z_{jk}=1, f_{\cdot k}
\sim
\mathrm{Multinomial}\Big(R_j,\ f_{\cdot k}\Big).
\]

If \(m\) is unknown, \(m \sim \mathrm{Dirichlet}(\omega)\). The diploma does not give \(\omega\). If the reference path fixes \(m\), \(\omega\) is unused.

\[
\gamma \mid \mu, \Sigma \sim \mathcal N(\mu, \Sigma),
\]

\[
\mu_t = \log\Big(\frac{c_{t,m}+c_{t,p}}{2} + \varepsilon\Big),
\qquad
\Sigma_{tt'}
=
\ell_1 \exp\Big(
-\ell_2\big[(c_{t,m}-c_{t',m})^2 + (c_{t,p}-c_{t',p})^2\big]
\Big).
\]

**Historical name.** "Discrete Gaussian process."

**Corrected name.** Multivariate normal on \(\mathbb R^T\). No continuous index set is defined, so no Gaussian-process posterior is defined. \(\ell_1\), \(\ell_2\), and \(\varepsilon\) are not given numerically. They are required inputs of `v2_printed` and are unused by `v2_practical`.

**Historical generative list (p. 49), step 3.** Draw \(\theta_i \sim \mathrm{Beta}(\alpha_{y_{i,z_j}}, \beta_{y_{i,z_j}})\). That draw is indexed by the cell.

**Corrected generative list.** This is the list that matches (4.12), which is the likelihood the ELBO differentiates.

1. Draw \(z_j \sim \mathrm{Categorical}(\pi)\).
2. Draw \(y_{i,k} \sim \mathrm{Categorical}(u_{i,k})\) once per block and clone, not once per cell.
3. Draw \(\theta_{i,t} \sim \mathrm{Beta}(c_{t,1}+0.01,\ c_{t,2}+0.01)\) once per block and state.
4. Draw \(A_{ij} \sim \mathrm{Binomial}(D_{ij}, \theta_{i, t(i, z_j)})\).
5. Draw the depth vector from the multinomial in (4.14) under the realized states.

Do not implement the cell-tied draw.

### 5.2 What was actually fit for the figures

**Historical restrictions (§4.4.5.1, pp. 60–65), reference name `v2_practical`.** The author reports that the free model was abandoned before the real-data figures:

- \(m_i = \ell_i / \sum_b \ell_b\), the block length fraction;
- \(\mathbb E[\exp(\gamma_t)]\) fixed at \((c_{t,m}+c_{t,p})/2\), after a KL weight of order \(10^6\) was tried and discarded;
- \(\theta_t\) tied across blocks and then fixed, because block-specific \(\theta\) overfit and disagreed with the read-depth states (Figure 4.10). The prose says \(\mathbb E[\theta_t] = c_{t,m}/(c_{t,m}+c_{t,p})\).

`v2_practical` is still a historical formulation. It is not V3. A reconstruction that frees \(\gamma\) and block-specific \(\theta\) will not be a reconstruction of those figures.

**Corrected fixed allele frequency.** The ratio \(c_{t,m}/(c_{t,m}+c_{t,p})\) is undefined at \((0,0)\). The prior mean of the printed beta prior is defined there:

\[
\theta_t
=
\frac{c_{t,1}+0.01}{c_{t,1}+c_{t,2}+0.02}.
\]

`v2_practical` uses this value. For every state with both copies positive it is close to the printed ratio and not equal to it. The result records `theta_source: prior_mean`.

**Corrected fixed amplification.**

\[
\rho_t = \frac{c_{t,m}+c_{t,p}}{2} + \varepsilon_\rho,
\qquad
\varepsilon_\rho = 10^{-3}.
\]

The additive floor is an extension. Without it, state \((0,0)\) gives a structural zero in the multinomial, and one cell with a read in that block makes the likelihood zero. The diploma already put a positive \(\varepsilon\) inside \(\mu_t\) for the same reason and did not choose its value.

### 5.3 Variational family

**Historical review, which is right.** Definition 4.6 and Statement 4.5:

\[
\log p(X) = \mathcal L(q) + \mathrm{KL}\big(q \,\|\, p(\cdot\mid X)\big),
\qquad
\mathcal L(q)
=
\mathbb E_q[\log p(X,\Omega)] + H(q).
\]

Algorithm 3 minimizes \(\mathrm{KL}(q\|p(\cdot\mid X))\). That is ordinary variational inference.

**Historical naming (p. 52).** \(\mathrm{KL}(q\|p)\) is called forward KL, and \(\mathrm{KL}(p\|q)\) is called reverse KL.

**Corrected naming.** The usual names are the opposite. \(\mathrm{KL}(q\|p)\) is reverse KL and is mode-seeking. The Gaussian cartoons on that page match reverse KL. Only the names are swapped. The algorithm minimizes \(\mathrm{KL}(q\|p)\).

**Historical claim (p. 55).** Independence of the priors of \(\{Z,Y,m,\gamma\}\) and factorization of the likelihood into a BAF factor and an RDR factor imply that the posterior factorizes.

**Corrected.** Delete that claim. \(Z\) and \(Y\) enter both likelihoods, so the posterior couples them. A factorized \(q\) is an approximation family, not a consequence of the prior. The hand derivation already assumes that family. It is the derivation to implement.

**Historical contradiction (p. 55).** The text says mean-field is not used, because TensorFlow Probability optimizes the ELBO automatically, and then differentiates a fully factorized ELBO by hand.

**Corrected.** Implement the factorized family that is actually differentiated. Do not implement a black-box TensorFlow ELBO. The original program is lost, and an automatic ELBO on an unspecified joint is not a specification.

**Reference family.**

\[
q(Z, Y, \theta, m, \gamma)
=
q(Z)\,q(Y)\,q(\theta)\,q(m)\,q(\gamma),
\]

\[
q(z_j)=\mathrm{Categorical}(\tilde\pi_j),
\qquad
q(y_{i,k})=\mathrm{Categorical}(\tilde u_{i,k}).
\]

In `v2_practical`, \(m\), \(\gamma\), and \(\theta\) are fixed, so those three factors are point masses and their KL terms are omitted. In `v2_printed`, \(q(\theta_{i,t})=\mathrm{Beta}(\tilde\alpha_{i,t}, \tilde\beta_{i,t})\), \(q(m)\) is Dirichlet, and \(q(\gamma)\) is normal.

### 5.4 ELBO, term by term

#### BAF evidence

**Historical printed line (Statement 4.6).**

\[
\sum_{i,j,k,t}
\tilde\pi_{jk}\,\tilde u_{ikt}
\big[
w_{ij} + A_{ij}\psi(\alpha_t) + B_{ij}\psi(\beta_t) - D_{ij}\psi(\alpha_t+\beta_t)
\big],
\]

with \(w_{ij} = \log\binom{D_{ij}}{A_{ij}}\) and \((\alpha_t,\beta_t)\) the prior parameters.

The interchange \(\mathbb E[z_{jk} y_{ikt} \log \mathrm{Binomial}] = \tilde\pi_{jk}\,\tilde u_{ikt}\,\mathbb E[\log\mathrm{Binomial}]\) is valid inside the factorized family because the log binomial is multilinear in the two indicators. The digamma identity

\[
\mathbb E[\log\theta] = \psi(\tilde\alpha)-\psi(\tilde\alpha+\tilde\beta)
\]

is the expectation under the variational beta, not under the prior. The printed line inserts the prior parameters. One intermediate line of the proof passes a derivative under the integral without a domination argument. The identity itself is standard and is used.

**Corrected BAF term, free \(\theta_{i,t}\).**

\[
\begin{aligned}
\mathbb E_q[\log p(AD,DP\mid Z,Y,\theta)]
&=
\sum_{i,j,k,t}
\tilde\pi_{jk}\,\tilde u_{ikt}
\Big[
w_{ij}
+ A_{ij}\big(\psi(\tilde\alpha_{i,t})-\psi(\tilde\alpha_{i,t}+\tilde\beta_{i,t})\big) \\
&\qquad
+ B_{ij}\big(\psi(\tilde\beta_{i,t})-\psi(\tilde\alpha_{i,t}+\tilde\beta_{i,t})\big)
\Big].
\end{aligned}
\]

The optimal factor is the conjugate update

\[
\tilde\alpha_{i,t}
=
c_{t,1}+0.01
+
\sum_{j,k}\tilde\pi_{jk}\,\tilde u_{ikt}\, A_{ij},
\]

and the same formula for \(\tilde\beta_{i,t}\) with \(B_{ij}\) and \(c_{t,2}+0.01\). The diploma's ELBO calls this expectation the expectation of a beta-binomial density and then expands a binomial log-pmf. The expansion is the one that matches a beta \(q(\theta)\). The name "beta-binomial density" on that line is wrong.

**Corrected BAF term, `v2_practical`.** \(\theta_t\) is fixed, so there is no digamma and no KL for \(\theta\):

\[
\sum_{i,j,k,t}
\tilde\pi_{jk}\,\tilde u_{ikt}
\big[
w_{ij} + A_{ij}\log\theta_t + B_{ij}\log(1-\theta_t)
\big].
\]

If \(D_{ij} = 0\), the binomial contribution is 0 for every \(t\).

**Historical binomial coefficient (p. 59).** Ramanujan's approximation

\[
\log n!
\approx
n\log n - n + \frac{\log\big(n(1+4n(1+2n))\big)}{6} + \frac{\log\pi}{2}.
\]

**Corrected.** Use \(\operatorname{gammaln}\). Ramanujan's formula is an asymptotic approximation and is inaccurate at the small SNP depths this model is for. The overflow the diploma avoids by not forming \(\binom{n}{n/2}\) is already avoided by `gammaln`. The coefficient does not depend on \((Z,Y,\theta)\). It cancels in the categorical updates. It is required when an ELBO is compared with an enumerated log evidence. The reference implementation does not call the Ramanujan formula.

#### RDR evidence

**Historical Statement 4.7.**

\[
\sum_{i,j,k}
\tilde\pi_{jk}\, R_{ij}\, \mathbb E_{m,\gamma}[\log \tilde f_{i,k}] + C,
\]

where \(\tilde f\) inserts \(\tilde u\) into (4.13), and \(C\) collects \(\log(R_j!) - \sum_i\log(R_{ij}!)\). The diploma says \(\mathbb E[\log\tilde f]\) has no closed form, cites Dufresne (2004) on sums of log-normals, and reports a Monte Carlo average of order \(10^6\) draws for about three correct digits.

**Corrected reading of that term.** \(\log f_{i,k}(Y)\) is not linear in \(Y\), because of the normalizing sum across blocks. Therefore

\[
\mathbb E_{q(Y)}[\log f_{i,k}(Y)]
\neq
\log f_{i,k}(\tilde u).
\]

The BAF factorization does not license the plug-in. Statement 4.7 is a further approximation on top of mean-field. Two objectives are specified, under different names.

| Name | Objective | Status |
| --- | --- | --- |
| `v2_plugin` | Plug \(\tilde u\) into (4.13), then take \(\log f\). With \(\rho\) fixed this is deterministic. | Historical computational formula. |
| `v2_hard_elbo` | \(\mathbb E_{q(Y)}[\log f(Y)]\), with \(f\) the complete-data multinomial probability. | Corrected ELBO of the generative model inside the factorized family. |

For \(N > 2\), the hard expectation does not factor over blocks. On the verification grid of §11, \(N = 2\) and the expectation is a sum of \(T^{NK}\) configurations. It is exact, not a Monte Carlo estimate. Genome-scale Monte Carlo of this term is not a standard experiment. See §10.

**Corrected: \(K=1\) does not make this mean-field family exact.** With one clone, \(Z\) is a point and the binomial factors across blocks given \(Y\). The multinomial does not. For \(N>1\), \(\log f_i(Y)\) depends on the states of the other blocks through the normalizer whenever the weighted totals \(\rho_t\) are not all equal. The joint posterior of \(Y\) then does not factor, and \(q(Y)=\prod_i q(y_i)\) does not contain it. The factorized family contains that posterior only when the block likelihood factors: \(N=1\), or every state that can receive mass has the same \(\rho\). An additive floor does not separate states that already share a total, and it does not remove a gap between states whose totals differ. The plugin objective puts \(\mathbb E_q[Y]\) inside \(f\). It is a different model, and it is not the hard posterior even in the cases where the factorized family contains that posterior. Section 11.2 keeps an equal-total grid as a negative control and an unequal-total grid as the coupling check. The tolerance \(10^{-6}\) is required only on the first. Spec 0.1.0 stated the general claim on the equal-total grid. That claim is withdrawn.

\(C\) is computed with `gammaln` when the ELBO is compared with an enumerated evidence. It does not change the optimizing \(q\).

#### KL terms

**Historical (4.25).** \(\mathrm{KL}(q\|p)\) is written as the sum of four KLs, for \(Z\), \(Y\), \(m\), and \(\gamma\). That split holds only inside a factorized \(q\). The sum omits \(\theta\).

**Corrected.** Include \(\mathrm{KL}(q(\theta)\|p(\theta))\) whenever \(\theta\) is random. Omit a factor that has been fixed.

\[
\begin{aligned}
\mathrm{KL}(q(Z)\|p(Z))
&=
\sum_{j,k}\tilde\pi_{jk}\log\frac{\tilde\pi_{jk}}{\pi_{jk}}, \\
\mathrm{KL}(q(Y)\|p(Y))
&=
\sum_{i,k,t}\tilde u_{ikt}\log\frac{\tilde u_{ikt}}{u_{ikt}}.
\end{aligned}
\]

For \(q = \mathrm{Beta}(\tilde\alpha,\tilde\beta)\) and prior \(\mathrm{Beta}(\alpha_0,\beta_0)\),

\[
\begin{aligned}
\mathrm{KL}(q\|p)
&=
\log\frac{B(\alpha_0,\beta_0)}{B(\tilde\alpha,\tilde\beta)}
+ (\tilde\alpha-\alpha_0)\psi(\tilde\alpha)
+ (\tilde\beta-\beta_0)\psi(\tilde\beta) \\
&\quad
- (\tilde\alpha-\alpha_0+\tilde\beta-\beta_0)\psi(\tilde\alpha+\tilde\beta).
\end{aligned}
\]

**Extension, prior defaults when the diploma gives none.** \(\pi_k = 1/K\) and \(u_{ikt} = 1/T\). Record them as defaults, not as estimates.

### 5.5 Inference

**Historical optimizer.** Adam, learning rate not stated, initialization not stated, tolerance not stated. The author reports that clone probabilities on synthetic data stabilized in a few dozen iterations (p. 79) and that \(\gamma\) collapsed within a few iterations on real data (Figure 4.9).

**Corrected reference optimizer.** Coordinate ascent on \((\tilde\pi, \tilde u)\), and on the beta parameters when \(\theta\) is free.

For `v2_practical` with the plugin objective, one sweep is:

1. Form \(\bar\rho_{ik} = \sum_t \tilde u_{ikt}\rho_t\) and

\[
f_{ik}
=
\frac{m_i \bar\rho_{ik}}{\sum_b m_b \bar\rho_{bk}}.
\]

2. Update each cell in log space,

\[
\log\tilde\pi_{jk}
=
\log\pi_k
+
\sum_{i,t}\tilde u_{ikt}\log\mathrm{Binomial}(A_{ij}; D_{ij}, \theta_t)
+
\sum_i R_{ij}\log f_{ik}
-
\operatorname{logsumexp}_{k'}.
\]

3. Update \(\tilde u\) by exponentiated gradient on the plugin objective, with backtracking. Parameterize \(\tilde u_{ik\cdot}=\operatorname{softmax}(\lambda_{ik\cdot})\). Write \(n_{ik}=\sum_j\tilde\pi_{jk} R_{ij}\), \(\bar R_k=\sum_i n_{ik}\), and \(Z_k=\sum_b m_b\bar\rho_{bk}\). Then

\[
\frac{\partial}{\partial\bar\rho_{ik}}\sum_{b} n_{bk}\log f_{bk}
=
\frac{n_{ik} - \bar R_k f_{ik}}{\bar\rho_{ik}},
\qquad
\frac{\partial\bar\rho_{ik}}{\partial\tilde u_{ikt}}=\rho_t.
\]

The BAF part of the objective is linear in \(\tilde u\). The objective being differentiated is the plugin ELBO, not the expected complete log-likelihood alone. Its dependence on \(\tilde u\) includes

\[
-\mathrm{KL}(q(Y)\|p(Y))
=
-\sum_{i,k,t}\tilde u_{ikt}\log\frac{\tilde u_{ikt}}{u_{ikt}}.
\]

The Euclidean derivative is therefore

\[
\begin{aligned}
\frac{\partial J}{\partial\tilde u_{ikt}}
&=
\sum_j \tilde\pi_{jk}\log\mathrm{Binomial}(A_{ij};D_{ij},\theta_t)
+
\rho_t\frac{n_{ik}-\bar R_k f_{ik}}{\bar\rho_{ik}}
-
\log\frac{\tilde u_{ikt}}{u_{ikt}}
-
1.
\end{aligned}
\]

The final \(-1\) is constant on each simplex and is removed by the softmax Jacobian. The term \(-\log(\tilde u_{ikt}/u_{ikt})\) is not. Dropping it ascends \(\mathbb E_q[\log p]\) and is not a step on \(J\). A uniform prior does not make this term zero. The closed-form update of \(\tilde\pi\) already contains \(\log\pi_k\), so the KL in \(Z\) is present there and is not an analogous omission.

Push \(\partial J/\partial\tilde u\) through the softmax Jacobian to get \(\nabla_\lambda\). Take a step \(\lambda\leftarrow\lambda+\eta\nabla_\lambda\). Start at \(\eta=1\) and halve \(\eta\) until \(J\) does not decrease. One accepted step may update every \((i,k)\) together. The sweep records \(J\) before and after. A stored step that decreases it by more than \(10^{-8}\) relative is a bug. There is no closed-form M-step for \(\tilde u\) under the plugin, because \(\log f\) couples the blocks. On the §11.2 grid, a finite-difference check of \(\nabla_\lambda J\), including the KL term, is part of the test. A gradient that matches only the likelihood part fails that check.

4. Stop when the objective increases by less than \(10^{-6}\) relative, or at a recorded iteration cap.

This update is not the historical Adam procedure. Adam may be implemented later as a named option `v2_adam`. It is not the verification path, and it is not monotone.

For `v2_hard_elbo` on the §11 grid, the same coordinate ascent uses the enumerated \(\mathbb E_{q(Y)}[\log p(R\mid Y,Z)]\) instead of the plugin. Finite differences are applied to the enumerated ELBO, \(\mathbb E_q[\log p]-\mathrm{KL}(q\|p)\), not to \(\mathbb E_q[\log p]\) alone.

**Initialization, extension, corrected.** The prior \(\pi_k=1/K\), \(u_{ikt}=1/T\) is symmetric in the clone index. Starting at that prior is a fixed point of every deterministic update in §5.5 and §6.3: every clone receives the same expected log-likelihood, and the next \((\tilde\pi,\tilde u)\) is again constant across \(k\). That start cannot represent two different clones. It is retained only as the diagnostic `init_symmetric` in §11.5.

The reference start draws independent logits from the recorded seed,

\[
\lambda_{jk}\sim\mathcal N(0,1),
\qquad
\tilde\pi_{j\cdot}=\operatorname{softmax}(\lambda_{j\cdot}),
\qquad
\lambda_{ikt}\sim\mathcal N(0,1),
\qquad
\tilde u_{ik\cdot}=\operatorname{softmax}(\lambda_{ik\cdot}),
\]

with a fresh draw for each \(k\). The same rule is the reference start for V3. The diploma's figure seeds are not printed. Do not invent them. Do not replace this draw by a Dirichlet concentrated tightly about the uniform prior.

### 5.6 Scale invariance

**Historical, and algebraically correct (pp. 70–71).** For every \(c > 0\),

\[
f_{i,k}(c\cdot e^{\gamma}) = f_{i,k}(e^{\gamma}).
\]

A whole-genome doubling that multiplies every amplification by the same positive constant does not change the multinomial likelihood. BAF is also unchanged if both alleles of every state are doubled and \(\theta\) depends only on the allelic fraction.

**Corrected scope of that identity once an additive floor is present.** For a positive vector \(v\), \(f(c\cdot v)=f(v)\) for every \(c>0\). That algebraic cancellation still holds for the floored vector \(\rho\). It is not the biological map. Write \(\tau_t=c_{t,m}+c_{t,p}\) and \(\rho_t(\tau)=\tau_t/2+\varepsilon_\rho\). Doubling every copy number sends \(\tau\mapsto 2\tau\) and

\[
\rho(2\tau)=\tau+\varepsilon_\rho,
\qquad
2\rho(\tau)=\tau+2\varepsilon_\rho.
\]

These vectors are proportional for every catalogue if and only if \(\varepsilon_\rho=0\), or every state that receives positive weight has the same \(\tau\). Otherwise \(f(\rho(\tau))\neq f(\rho(2\tau))\). The additive pseudocount therefore destroys exact whole-genome-duplication invariance of `v2_practical` on any catalogue whose totals are not all equal. Section 11.2 tests both the multiplicative cancellation and this failure. The historical claim, with no additive floor, stays as stated above.

The diploma concludes that the Stuttgart medulloblastoma is tetraploid from laboratory colleagues and from a CHISEL heatmap (Figure 4.13). Those are not measurements made by V2. ClonoPhase must not report them as V2 output.

High-depth cells dominate the multinomial likelihood because the trial count is \(R_j\) (§4.4.5.5). Conditioning on \(R_j\) removes the global scale and keeps the dependence on depth. V2 has no separate library-size parameter to estimate. That is why the scale is not identifiable, not because the implementation forgot a parameter.

---

## 6. V3: negative-binomial depth

### 6.1 What the diploma wrote

**Historical (pp. 64–66 and pp. 99–100).** Replace the multinomial by an independent negative binomial on each block. The success probability, or the mean, of a clone is the normal-cell parameter amplified by \((c_{t,m}+c_{t,p})/2\). The amplification is a constant, not a Gaussian process. The log evidence is an expectation under the posterior of \(Y\). The module is meant to be symmetric to the BAF module. The author expects a whole-genome duplication to become visible. No likelihood, no dispersion, no library-size model, no ELBO, and no algorithm are written. Figure 6.1 is a plate diagram only.

Everything in §6.2–§6.6 that gives those objects a formula is an **extension** completing the proposal. It is the specification of `v3`, not a transcription.

### 6.2 Likelihood

Let \(\mu_{0,i} > 0\) be a diploid baseline rate for block \(i\), and let \(s_j > 0\) be a library size for cell \(j\). Both are inputs. Section 6.4 says when they can be estimated.

\[
\rho_t = \frac{c_{t,m}+c_{t,p}}{2} + \varepsilon_\rho,
\qquad
\varepsilon_\rho = 10^{-3},
\]

the same floor as in `v2_practical`.

The mean of block \(i\) in cell \(j\) under clone \(k\) and state \(t\) is

\[
\mu_{ijkt} = s_j \cdot \mu_{0,i} \cdot \rho_t.
\]

The depth model is the negative binomial in mean-dispersion form,

\[
R_{ij} \mid z_{jk}=1,\ y_{ikt}=1
\sim
\mathrm{NB}(\mu_{ijkt},\ \phi),
\]

with \(\mathrm{Var}(R) = \mu + \phi\mu^2\) and \(\phi > 0\) shared across blocks and cells. The probability mass function used in code is

\[
\begin{aligned}
\log\mathrm{NB}(r;\mu,\phi)
&=
\operatorname{gammaln}(r + \phi^{-1})
- \operatorname{gammaln}(\phi^{-1})
- \operatorname{gammaln}(r+1) \\
&\quad
+ r\log\frac{\mu}{\mu+\phi^{-1}}
+ \phi^{-1}\log\frac{1}{1+\phi\mu}.
\end{aligned}
\]

This is the SciPy parameterization \(n = 1/\phi\) and success probability \(p = 1/(1+\phi\mu)\), written so that \(\mu = 0\) is never evaluated. The floor on \(\rho_t\) keeps \(\mu > 0\).

**Why this parameterization.** The diploma says "parameter \(p\)" and also says "amplified by \((c_m+c_p)/2\)". Amplifying a mean by the copy-number factor matches the Poisson story in §4.1 and the author's fixed amplification. Amplifying SciPy's success probability \(p\) by a copy-number factor does not produce a mean linear in copy number. `v3` amplifies the mean. A result records `nb_form: mean_dispersion`.

**Dispersion default, extension.** \(\phi\) is frozen at a positive input. In the simulator it is the value used to generate the counts. A free \(\phi\) can flatten the likelihood and hide copy number. Estimating \(\phi\) inside the ELBO is out of scope for the reference model. A diagnostic that frees \(\phi\) must be named `v3_free_phi` and is not the definition of V3.

BAF keeps the fixed \(\theta_t\) of `v2_practical` and the binomial likelihood (4.12). Blocks are independent given \((Z,Y)\). The diploma presents that independence as the point of the proposal. It is false for a real genome. This phase does not add a hidden Markov or Potts prior.

The joint model still treats `RD` as conditionally independent of `(AD, DP)` given the latents. The diploma notes a positive correlation and drops it (V2 text before (4.18)). `v3` keeps that historical approximation and records it.

### 6.3 ELBO

With \(\theta\), \(s\), \(\mu_0\), and \(\phi\) fixed, and with the factorized family \(q(Z)q(Y)\),

\[
\begin{aligned}
\mathcal L(q)
&=
\sum_{i,j,k,t}\tilde\pi_{jk}\,\tilde u_{ikt}
\Big[
\log\mathrm{Binomial}(A_{ij}; D_{ij}, \theta_t)
+
\log\mathrm{NB}(R_{ij}; \mu_{ijkt}, \phi)
\Big] \\
&\quad
-
\sum_{j,k}\tilde\pi_{jk}\log\frac{\tilde\pi_{jk}}{\pi_k}
-
\sum_{i,k,t}\tilde u_{ikt}\log\frac{\tilde u_{ikt}}{u_{ikt}}.
\end{aligned}
\]

The binomial and negative-binomial log-likelihoods are multilinear in \((z_{jk}, y_{ikt})\). Inside this family the replacement of \(\mathbb E[z y \log p]\) by \(\tilde\pi\,\tilde u\,\log p\) is an equality, not a plug-in across a normalizing constant. That is the symmetry with the BAF module that the diploma asked for. It is not true of the V2 multinomial, and §5.4 keeps the distinction.

No Monte Carlo term remains. No digamma term remains while \(\theta\) and \(\phi\) are fixed.

**Coordinate ascent.** The unique optimal factors, for the other factor held fixed, are

\[
\begin{aligned}
\log\tilde\pi_{jk}
&=
\log\pi_k
+
\sum_{i,t}\tilde u_{ikt}\,
\big[
\log\mathrm{Binomial}(A_{ij};D_{ij},\theta_t)
+
\log\mathrm{NB}(R_{ij};\mu_{ijkt},\phi)
\big]
-
\operatorname{logsumexp}_{k'}, \\[4pt]
\log\tilde u_{ikt}
&=
\log u_{ikt}
+
\sum_{j}\tilde\pi_{jk}\,
\big[
\log\mathrm{Binomial}(A_{ij};D_{ij},\theta_t)
+
\log\mathrm{NB}(R_{ij};\mu_{ijkt},\phi)
\big]
-
\operatorname{logsumexp}_{t'}.
\end{aligned}
\]

Each full sweep weakly increases \(\mathcal L\) up to floating-point error in log-sum-exp. The tolerance is a relative increase below \(10^{-6}\), with a recorded iteration cap. Monotonicity of this objective does not imply that \(q\) equals the posterior. On the §11 grid the comparison with enumeration is mandatory.

**Initialization and priors.** The priors stay \(\pi_k=1/K\) and \(u_{ikt}=1/T\). The reference start is the asymmetric logit draw in §5.5, with the seed recorded. A start at that uniform prior is the fixed point `init_symmetric`. It is not the start used for the enumeration comparison.

### 6.4 Library size and whole-genome duplication

**Proposition A, historical algebra, V2.** Stated in §5.6. For every \(c>0\), \(f(c\cdot v)=f(v)\). That cancellation still holds after the vector has been floored. Biological doubling of the catalogue is the map \(\tau\mapsto 2\tau\), which is not multiplication of the floored vector when \(\varepsilon_\rho>0\) and the totals are not all equal.

**Proposition B, extension, V3.** Suppose \(s_j\), \(\mu_{0,i}\), and \(\phi\) are fixed.

*Multiplicative scale.* Replacing the vector \(\rho\) by \(c\rho\), for \(c>0\), multiplies every mean by \(c\). In particular, \(2\rho\) doubles every mean, whether or not \(\rho\) already contains \(\varepsilon_\rho\). The negative-binomial likelihood changes, except on a set of counts that does not include all count vectors. A global multiplicative doubling is therefore visible to the likelihood when the anchor \((s, \mu_0, \phi)\) is held fixed.

*Biological doubling, with the floor.* The catalogue map is \(\tau\mapsto 2\tau\), with \(\rho_t(\tau)=\tau_t/2+\varepsilon_\rho\). Then \(\rho(2\tau)=\tau+\varepsilon_\rho\) and \(2\rho(\tau)=\tau+2\varepsilon_\rho\). The means under biological doubling are not the doubled means unless \(\varepsilon_\rho=0\). `v3` does not inherit an exact whole-genome-doubling identity for the mean on a floored catalogue. The same split is in §5.6 for the multinomial. Section 11.3 tests the multiplicative identity and records the floored residual.

**Proposition C, extension, the confounding.** For every \(c > 0\) and every positive \(\rho\), floored or not,

\[
(s_j,\ \rho_t)
\quad\text{and}\quad
(c\, s_j,\ \rho_t / c)
\]

give the same mean \(\mu_{ijkt}\), hence the same negative-binomial likelihood at every count. In particular, \((s_j, 2\rho)\) and \((2 s_j, \rho)\) are indistinguishable. The floor does not identify \(s_j\) separately from \(\rho\). A whole-genome duplication and a doubled library size are not separately identifiable from `RD` alone.

**Corollary.** V3 does not, by itself, solve the identifiability failure the diploma attributed to V2. It moves the unidentified scale from the multinomial simplex into the product \(s_j\rho_t\). The scale is identified only if \(s_j\) is anchored by data that are not multiplied by the same duplication.

**Reference rule.** `v3` does not estimate \(s_j\) inside the ELBO. The caller passes `library_size` and the fit records one of:

| `scale_anchor` | Meaning |
| --- | --- |
| `simulator_truth` | \(s_j\) is the value the simulator drew. Valid only on synthetic data. |
| `diploid_blocks` | \(s_j\) is estimated from a user-supplied set of blocks fixed at state \((1,1)\), then frozen. Those blocks are not updated in \(q(Y)\). |
| `reference_mu0` | \(\mu_0\) is estimated from cells declared diploid and then frozen. \(s_j\) still has to come from one of the other rows. |
| `none` | No anchor. The fit may run. Copy-number scale is relative. The output must say that whole-genome duplication is not identified. |

**Forbidden as a silent default.** The estimator \(s_j = (\sum_i R_{ij}) / (\sum_i \mu_{0,i})\) absorbs average ploidy into the library size. It may be computed by a function named `size_factor_total` for the confounding check. It is not the default input of `v3`.

**Required numerical check, not a biological result.** On one block and one cell, with the floor off so that the scalars are the copy-number factors themselves:

1. \(\log\mathrm{NB}\) at \((s,\rho)=(1,2)\) equals \(\log\mathrm{NB}\) at \((2,1)\) for the same count and the same \(\mu_0,\phi\), because the means are equal. This is Proposition C.
2. \(\mu(s=1,\rho=2)=2\mu_0\) and \(\mu(s=1,\rho=1)=\mu_0\). On a count generated from mean \(2\mu_0\), the doubled state has the higher likelihood. This is the multiplicative half of Proposition B.

With the floor on, \(\tau=2\) and \(\varepsilon_\rho=10^{-3}\): \(\rho(\tau)=1.001\), \(\rho(2\tau)=2.001\), and \(2\rho(\tau)=2.002\). The biological-doubling mean and the doubled floored mean differ by \(s_j\mu_{0,i}\varepsilon_\rho\). Assert that difference. These comparisons are the whole content of "V3 addresses library size and whole-genome duplication" in this phase. They do not use a tumor, and they do not confirm the diploma's tetraploidy sentence.

### 6.5 Allele-specific states that share a total

\(\rho_t\) depends on \(c_{t,m}+c_{t,p}\) only. States \((2,0)\) and \((1,1)\) can share a total of 2 after the floor is ignored, and then the negative binomial does not separate them. The binomial separates them when \(\theta_{(2,0)} \neq \theta_{(1,1)}\) and \(D_{ij} > 0\). States \((2,0)\) and \((0,2)\) have the same \(\rho\) and satisfy \(\theta_{(0,2)} = 1-\theta_{(2,0)}\) under the fixed-theta rule. A global maternal/paternal flip swaps them and leaves both likelihoods unchanged. V3 does not identify absolute haplotype labels without the supplied phase.

A mirrored pair of clones, one in \((2,0)\) and one in \((0,2)\) on the same block, is representable if the input allele counts already carry those two orientations. V3 has no extra latent that decides the mirror. Residual switch error inside an aggregated block remains preprocessing error.

---

## 7. The mean-field counterexample, and what it does not say

The audit computed the following one-site identity. It remains a check on any future code that might reintroduce a switch latent. It is not a defect of §6.3.

Depth \(d = 20\), all reads on one allele, LOH allele frequency \(\varepsilon = 0.05\), switch probability \(1/2\). Exact arithmetic:

| Quantity | Value |
| --- | --- |
| \(P(a\mid L)\) | 0.17924 |
| \(P(a\mid \text{balanced})\) | \(9.537\times 10^{-7}\) |
| Bayes factor of \(L\) against balance | \(1.879\times 10^{5}\) |
| Exact \(\log P(a\mid L)\) | \(-1.719\) nats |
| Mean-field score \(\tfrac12\log\mathrm{Bin}(0;20,0.05)+\tfrac12\log\mathrm{Bin}(0;20,0.95)\) | \(-30.470\) nats |
| \(\log\mathrm{Bin}(0;20,0.5)\) | \(-13.863\) nats |

\(L\) is allele-invariant loss of heterozygosity. The exact marginal at a switch probability of one half still favors \(L\). The factorized score \(\mathbb E_{q(s)}[\log p(a\mid s)]\) favors balance, because the logarithm is outside the mixture over the switch. That is Jensen's inequality applied to one factorization, \(q(s)q(Y)\), with the switch multiplying the success probability inside the binomial.

**What this does not say.**

- It is not a proof that variational inference is biased against loss of heterozygosity.
- It is not a proof that the factorized family \(q(Z)q(Y)\) in §5 and §6 is an invalid algorithm.
- In §6.3 the log-likelihood is evaluated at each copy-number state, then averaged with \(\tilde u\). The average is \(\sum_t \tilde u_t \log p(a\mid t)\). No latent switch sits inside \(p(a\mid t)\). The usual gap \(\log\sum_t \tilde u_t p(a\mid t) - \sum_t \tilde u_t\log p(a\mid t)\) remains. It is the ordinary reverse-KL gap of mean-field VI. It is not the numerical gap in the table above.
- A chain-structured \(q\), or any family that keeps the sum over a discrete index inside the likelihood, is a different estimator. Numbat's forward-backward is of that second kind. Re-deriving it is not part of this reconstruction.

V1, V2, and V3 as specified here have no switch latent. Phasing is the point-estimate EM of §3.2. Do not add \(q(s)\) in order to answer the audit. That question is outside this phase.

The legitimate warning that remains inside this phase is narrower. Mean-field \(q(Z)q(Y)\) replaces the joint posterior by a product. Where the likelihood factors across blocks given \((Z,Y)\), as it does for V3 and for V2 only when \(N=1\) or every weighted \(\rho_t\) is equal, the product contains the posterior of \(Y\) at \(K=1\). It does not contain the posterior of the hard multinomial when \(K=1\), \(N>1\), and the totals differ, because the multinomial normalizer couples the blocks (§5.4). For \(K>1\) the shared clone index couples the blocks even when each block likelihood factors, and the prior is exchangeable in that index, so the exact marginal is \(P(z_j=k\mid\mathrm{data})=1/K\). Section 11.5 compares configuration probabilities after the best clone permutation. It does not compare a peaked \(q\) with that flat marginal. A nonzero gap on the unequal multinomial, or after the best permutation at \(K>1\), is not a failed implementation. A failure is a coordinate-ascent step that decreases the declared objective, or a disagreement with enumeration on a model whose factorized family contains the posterior: V3 at \(K=1\), and V2 at \(K=1\) only on the equal-total grid.

---

## 8. Numerical stability

| Site | Rule |
| --- | --- |
| Categorical updates | log-sum-exp. Never multiply the raw binomial terms. |
| Binomial and multinomial coefficients | `gammaln`. Never Ramanujan. Never `math.comb` followed by `log` for large \(n\). |
| \(\theta \in \{0,1\}\) | Fixed \(\theta_t\) for V2 and V3 uses the beta prior mean, which lies in \((0,1)\). `v1_gibbs` and `v1_hillclimb` initialize every \(\Theta_{l,t}\) at the prior mean \(\alpha/(\alpha+\beta)\), not at the mode. The mode is \(0\) when \(t_0=0\) and \(1\) when \(t_1=0\), and a binomial log-likelihood there is \(-\infty\) as soon as one read supports the other allele. A user-supplied \(\theta\) is clipped only if it falls outside \([10^{-12}, 1-10^{-12}]\), and the clip is recorded. |
| \(\rho = 0\) | Floor \(\varepsilon_\rho = 10^{-3}\). |
| Beta sampler in `v1_gibbs` | If a parameter is below 1, use a library sampler that accepts that case. Do not call a shape-\(>1\) only routine. |
| Empty depth | \(D_{ij}=0\) contributes 0 to the BAF term. \(R_{ij}=0\) is a legal negative-binomial observation. |
| Multinomial structural zero | Prevented by the floor on \(\rho\). If a user turns the floor off and \(f_{ik}=0 < R_{ij}\), the log-likelihood is \(-\infty\) and the fit stops with that reason. |
| ELBO scale | Do not multiply the BAF or RDR term by a weight. The diploma observed that the RDR term can dominate by orders of magnitude (§4.4.5.3) and called a weight a trick that leaves the derivation. Report the two terms separately. |
| float32 | Not used on the verification path. A later paired comparison may enable it only after the float64 result on the same input is stored and the absolute difference is reported. |
| Seeds | One parent integer. The four generators take child streams from `numpy.random.SeedSequence(seed).spawn(4)` in the order of §11.4. A fit that does not draw data uses one `numpy` Generator from that integer. The diploma's hashed strings are not printed. |

---

## 9. Identifiability catalogue

Collected so an implementation does not rediscover them as bugs.

| Object | Status |
| --- | --- |
| Global scale of \(\rho\) in the V2 multinomial | Not identifiable under multiplication by \(c>0\). Proposition A. Biological doubling of an unequal-total catalogue is a different map once \(\varepsilon_\rho>0\), and then \(f\) changes. §5.6. |
| Global scale of \(\rho\) in V3 with fixed \(s,\mu_0,\phi\) | Identifiable under multiplication of a fixed \(\rho\). Proposition B, multiplicative half. Biological doubling with the floor is not exactly that multiplication. |
| The split between \(s_j\) and \(\rho\) | Not identifiable. Proposition C. The floor does not remove the confounding. |
| Biological whole-genome doubling under \(\varepsilon_\rho>0\) | Not an exact invariance of \(f\), nor of the negative-binomial mean, when totals differ. |
| \((2,0)\) versus \((0,2)\) under a global allele flip | Not identifiable from the tumor likelihood alone. |
| \((2,0)\) versus \((1,1)\) when totals agree | Separated by BAF when \(D_{ij}>0\), not by \(\rho\). |
| Clone labels | Exchangeable. The exact marginal \(P(z_j=k\mid\mathrm{data})\) is \(1/K\). Score the minimum configuration distance over the \(K!\) relabelings (§11.5). Hungarian \(L_1\) matches simulator truth and is not that calibration. |
| \(K\) | An input. The diploma's wish to select \(K\) by a tree-structured Parzen estimator is not part of V1, V2, or V3. |
| Block-level residual phase switch | Not in the posterior. Preprocessing only. |
| Whole-genome duplication of the Stuttgart sample | Not a result of these models. |

---

## 10. Complexity, memory, and hardware

### 10.1 Measured machine

These figures are from the audit on 2026-12-17. They were not re-measured while writing this spec.

| Item | Value | Label |
| --- | --- | --- |
| CPU | 22 logical threads | Measured |
| RAM | 15 GiB total, about 7.8 GiB available, 1.8 GiB of swap already used | Measured |
| GPU | RTX 4070 Laptop, 8188 MiB in `nvidia-smi`, 7805.6 MiB reported by PyTorch | Measured |
| Driver | 580.196.07, reported CUDA compatibility 13.0 | Measured |
| PyTorch | 2.8.0+cu128, one float32 \(1024\times 1024\) product succeeded, 20 MiB reserved | Measured probe, not a model benchmark |
| Disk free | About 250 GB, stated by the user | Not re-measured |

Caps for every standard experiment:

1. CPU first. The reference implementation is NumPy float64. PyTorch CUDA is optional and is not on the acceptance path.
2. Peak resident set under 6 GiB. Design point under 2 GiB. Abort if resident set approaches 6 GiB. Swap is already partly full.
3. If a GPU path is later enabled, peak GPU memory under 6 GiB, recorded with `torch.cuda.max_memory_allocated`. Re-run the CUDA probe after any PyTorch upgrade before enabling it.
4. Do not allocate a dense cell \(\times\) block \(\times\) clone \(\times\) state tensor.
5. No BAM, FASTQ, or dataset download. No HCDSIM archive, no hg38, no CHISEL S0 bundle.
6. Checkpoint any run that can exceed a few minutes: seed, iteration, objective, and the arrays \(\tilde\pi\) and \(\tilde u\).

### 10.2 What is stored

Let \(C\) be a cell chunk, default 32.

| Array | Shape | At \(N=200\), \(M=200\), \(K=7\), \(T=16\) | Label |
| --- | --- | --- | --- |
| Counts `AD`, `DP`, `RD` | \(N\times M\) int32 | about 0.5 MB for three matrices | Theoretical |
| \(\tilde\pi\) | \(M\times K\) float64 | 11 KB | Theoretical |
| \(\tilde u\) | \(N\times K\times T\) float64 | 1.4 MB | Theoretical |
| One chunk of log-likelihoods | \(C\times N\times T\) float64 | 1.6 MB | Theoretical |

The chunk is reduced against \(\tilde\pi\) or \(\tilde u\) and discarded. A cell \(\times\) block \(\times\) state array for the full \(M\), at this size, would be about 10 MB and is still unnecessary. The forbidden four-way array at 1,000 cells, 30,000 blocks, 10 clones, and 15 states is 16.8 GiB in float32. That shape is not an experiment.

### 10.3 Arithmetic

| Procedure | Cost of one sweep or one pass | Bottleneck | Lightweight alternative |
| --- | --- | --- | --- |
| `v1_gibbs`, one iteration | \(O(M_E N K + N T)\) | Beta draws | Enumeration in §11.1 |
| `v2_practical` plugin sweep | \(O(NMKT)\) plus an \(O(NK)\) normalization of \(f\) | Coupled \(f\) inside the \(\tilde u\) update | §11.2 with \(N=2\) |
| `v2_printed` Monte Carlo, historical \(10^6\) draws, rebuilding \(f\) | \(O(10^6 NKT)\) if each draw touches every block | Does not fit a standard experiment. At \(N=30{,}000\) this is trillions of operations and, if stored, far above 6 GiB | Do not run it. The hard ELBO on §11.2 is a sum of 16 configurations, not a Monte Carlo. |
| `v3` sweep | \(O(NMKT)\) | Memory traffic through the chunk, not the ELBO algebra | §11.3 |
| Hungarian matching | \(O(K^3)\) | None at \(K\le 20\) | Brute-force permutations for \(K\le 6\) as a test |

**Standard synthetic size, theoretical, not timed.** \(M=200\) cells, \(N=200\) blocks, \(K=7\), \(T=16\), chunk 32. Expected resident set well under 100 MB if the implementation follows §10.2. This is a planning figure. Stage 1.7 measures it. The diploma's 100 DNA and 100 RNA cells with 7 clones are the historical design this size resembles. The real depth vectors used for Figures 5.1–5.3 are not available, so matching the size does not reproduce the figures.

**Scaling curve, Stage 1.7, not run here.** Cells in \(\{50,100,200\}\), blocks in \(\{20,100,500\}\), one seed, resident set from `/proc/self/status`, time per sweep. The curve must be linear in \(NM\) after chunking. A jump means a dense tensor was allocated. Stop the grid at 500 blocks. Do not extend it to a whole genome until that curve is written down. Checkpoint after each grid point.

**Optional CUDA.** Only after the CPU scaling curve exists, and only for the chunked log-likelihood reduction. Copy \(\tilde\pi\), \(\tilde u\), and one chunk. Do not copy a four-way tensor. The CPU sweep remains the reference result.

---

## 11. Verification problems

These problems are the acceptance tests for later stages. They are specified now so the implementations have a target. None of them is run in Stage 1.1.

Ground truth in these problems is the simulator's own latents, or an enumerated posterior. A figure in the diploma is not ground truth. A call from another program is not ground truth.

### 11.1 V1 conjugate and Gibbs

**V1-A, exact conditional.** One segment, two clones, four RNA cells, fixed \(\Theta\), depths in \(\{0,1,\ldots,20\}\). The categorical probabilities from Statement 4.2 match a direct log-sum-exp evaluation to absolute error \(10^{-10}\).

**V1-B, conjugacy.** Known labels. Posterior beta parameters match Statement 4.3 exactly, as integers plus the prior.

**V1-C, enumeration.** \(M_E \le 6\), \(N = 1\), \(K = 2\), \(\Theta\) integrated analytically or gridded finely enough that the discrete posterior of \(I^E\) is stable under a finer grid. `v1_gibbs` posterior frequencies agree with that posterior up to Monte Carlo error, reported as an interval, not as a single hard match. `v1_hillclimb` is not required to agree. The test asserts that the hill climb can reject a draw and that `v1_gibbs` does not have a rejection branch. It also asserts that the initial \(\Theta\) is the prior mean, and that a catalogue pair with \(u=v=0\) is drawn from its prior on that sweep.

Hypothesis count for labels only, \(N=1\): \(K^{M_E} \le 64\). Memory under 1 MB. Time under one second. **Theoretical.**

### 11.2 V2 against enumeration

Two instances. Both use \(K\in\{1,2\}\), \(N=2\), \(T=2\), \(M=6\), \(\theta\) fixed at the beta prior mean, \(\rho_t=\tau_t/2+\varepsilon_\rho\) with \(\varepsilon_\rho=10^{-3}\), and \(m_i=1/2\). Counts come from `gen_v2_fixed_theta` only (§11.4). A draw from `gen_v2_random_theta` is a misspecification check and is not this pass.

At \(K=2\) the number of latent configurations is \(K^{M}\times T^{NK}=2^{6}\times 2^{4}=1024\). At \(K=1\), \(Z\) is a point and \(Y\) has \(T^{N}=4\) configurations. Memory under 1 MB. Time under one second on one core. **Theoretical.**

**V2-equal, negative control.** States \((1,1)\) and \((2,0)\). Both totals equal 2, so both floored amplifications equal \(1+\varepsilon_\rho\). Then \(f_i=m_i/\sum_b m_b\) does not depend on \(Y\), and depth is uninformative. The block likelihood factors. At \(K=1\) the factorized family contains the posterior of \(Y\) because of this degeneracy. That is not a property of the multinomial at \(K=1\) in general. Spec 0.1.0 stated the general claim on this grid. That claim is withdrawn.

**V2-unequal, the coupling check.** States \((2,0)\) and \((2,1)\), totals 2 and 3. The fixed \(\theta\) values are \((2.01)/2.02=201/202\) and \((2.01)/3.02=201/302\). Here \(N>1\) and the totals differ, so \(\log f(Y)\) couples the blocks. At \(K=1\) the factorized family does not contain the posterior. Record the total variation between \(q(Y)\) and the enumerated posterior of \(Y\). Do not require it to be below \(10^{-6}\).

**Procedure.** Enumerate the joint posterior of \((Z,Y)\) under the hard multinomial model, in float64 log space, on both instances. Fit `v2_hard_elbo` by coordinate ascent from the reference asymmetric start in §5.5. Fit `v2_plugin` on the same counts. The symmetric start is not used for this comparison. It is the subject of §11.5.

**Pass conditions.**

- The enumerated log evidence is finite and the posterior sums to 1 within \(10^{-10}\).
- One coordinate-ascent sweep on `v2_hard_elbo` does not decrease the enumerated ELBO by more than \(10^{-8}\) relative. Finite differences of that ELBO target \(\mathbb E_q[\log p]-\mathrm{KL}(q\|p)\), not \(\mathbb E_q[\log p]\) alone.
- On V2-equal at \(K=1\), the total variation between \(\tilde u\) and the enumerated marginal of \(Y\) is below \(10^{-6}\).
- On V2-unequal at \(K=1\), record that total variation. Do not require \(10^{-6}\).
- At \(K=2\), on either instance, the distance to the exact posterior is the minimum in §11.5 over the two clone permutations. Do not score the raw marginal \(P(z_j=k)\). Do not require the minimum to be 0.
- A finite-difference check of \(\nabla_\lambda J\) for the plugin includes the KL term \(-\log(\tilde u/u)\). A likelihood-only gradient fails.
- Multiplicative scale, unequal catalogue. For totals \((2,3)\) and \(\varepsilon_\rho=10^{-3}\), \(\rho=(1.001,1.501)\) and \(2\rho=(2.002,3.002)\). Then \(f_1(\rho)=f_1(2\rho)=1001/2502\), and \(|f(\rho)-f(2\rho)|<10^{-12}\). **Theoretical**, exact arithmetic, not a measured run.
- Biological doubling, same catalogue. \(\rho(2\tau)=(2.001,3.001)\) and \(f_1(\rho(2\tau))=2001/5002\). The absolute gap against \(f_1(\rho)\) is \(500/12515004=125/3128751\approx 3.995\times 10^{-5}\). Assert that the computed gap is greater than \(10^{-5}\). With \(\varepsilon_\rho=0\) the biological map is multiplication by 2 and the gap is below \(10^{-12}\). On V2-equal the floored vector is constant, biological doubling leaves \(f\) unchanged, and the test records that depth stays uninformative.

Lightweight alternative if enumeration is ever considered large: V1-B, which has a closed posterior and no multinomial. The \(K=1\) unequal instance measures the coupling. It is not an exactness test.

### 11.3 V3 against enumeration

**Instance.** \(K\in\{1,2\}\), \(N=2\), \(T=2\), \(M=6\), states \((2,0)\) and \((2,1)\). Replace the multinomial by \(\mathrm{NB}(s_j\mu_{0,i}\rho_t,\phi)\) with \(s_j=1\), \(\mu_{0,i}=10\), \(\phi=0.1\), and the same fixed \(\theta\) as V2-unequal. Counts come from `gen_v3_fixed_theta` only.

At \(K=2\) there are 1024 configurations. At \(K=1\) there are 4. Memory under 1 MB. Time under one second on one core. **Theoretical.**

The negative binomial and the binomial both factor across blocks given \((Z,Y)\). Unequal totals do not couple those blocks. At \(K=1\), \(Z\) is a point, the posterior of \(Y\) is a product of categoricals, and one update of \(\tilde u\) is that posterior.

**Pass conditions.**

- Coordinate ascent does not decrease \(\mathcal L\) in §6.3.
- At \(K=1\), total variation against the enumerated categorical posterior of \(Y\) is below \(10^{-6}\), including on this unequal-total catalogue.
- At \(K=2\), the distance is the permutation minimum of §11.5. Record it. Do not require zero.
- Proposition C: the log-likelihood at \((s,\rho)=(1,2)\) equals the log-likelihood at \((2,1)\) to absolute error \(10^{-10}\) on a fixed count vector.
- Proposition B, multiplicative, floor off: \(\mu(s=1,\rho=2)=2\mu_0=\mu(s=2,\rho=1)\) and \(\mu(s=1,\rho=1)=\mu_0\). With \(s\) frozen at 1, the likelihood at \(\rho=2\) exceeds the likelihood at \(\rho=1\) on a count drawn from mean \(2\mu_0\) with the recorded seed. The mean identity is asserted independently of that draw.
- Proposition B, floor on: \(\varepsilon_\rho=10^{-3}\) and \(\tau=2\) give biological-doubling amplification \(2.001\) and twice the floored amplification \(2.002\). The means differ by \(s\mu_0\cdot 10^{-3}\). Assert that difference. Do not describe the floored biological map as exact doubling.

### 11.4 Generators

Four named generators. They are part of Stage 1.3. One parent integer seed. Child streams are `numpy.random.SeedSequence(seed).spawn(4)`, in this order and in no other order:

1. `gen_v1`
2. `gen_v2_fixed_theta`
3. `gen_v2_random_theta`
4. `gen_v3_fixed_theta`

Each generator consumes only its own child stream. Changing the draws inside one generator does not change the arrays of another. The JSON record stores `generator_name`, `theta_source`, the parent seed, and the spec version, together with the counts, the true labels, the true states, and, where the model has them, \(s\), \(\mu_0\), and \(\phi\).

| Generator | \(\theta\) | Counts | Which fit it matches |
| --- | --- | --- | --- |
| `gen_v1` | One draw from the V1 beta prior in §4.1, with the extension defaults \(C=2\) and \(\varepsilon=0.01\). Not the V2 pseudocount 0.01. | Independent binomials. The catalogue excludes \((0,0)\). | The posterior targeted by `v1_gibbs`. |
| `gen_v2_fixed_theta` | The constant prior mean \((c_{t,1}+0.01)/(c_{t,1}+c_{t,2}+0.02)\), which is the value the fitter uses. | Multinomial depth given the realized \(Y\) and \(\rho(\varepsilon_\rho)\), plus the fixed-\(\theta\) binomial. | `v2_practical`, `v2_plugin`, and `v2_hard_elbo` with \(\theta\) fixed. Enumeration in §11.2 consumes only this generator. |
| `gen_v2_random_theta` | \(\theta_{i,t}\sim\mathrm{Beta}(c_{t,1}+0.01,\, c_{t,2}+0.01)\), once per block and state, and stored. Not one draw per cell. | Multinomial depth given the realized \(\theta\) and \(Y\), plus the binomial at that \(\theta\). | The corrected generative list and the `v2_printed` BAF term. Feeding these counts to `v2_hard_elbo` with \(\theta\) held fixed is a misspecification check. It is not the §11.2 pass. |
| `gen_v3_fixed_theta` | The same constant prior mean as `gen_v2_fixed_theta`. | Independent negative binomials at the \((s,\mu_0,\phi,\rho)\) the fitter is given, plus the fixed-\(\theta\) binomial. | `v3`. Enumeration in §11.3 consumes only this generator. |

The historical generative list also contains a cell-tied draw of one \(\theta_i\) per cell. Do not implement that draw. The likelihood that is fitted uses \(\theta_{i,t}\) shared across cells. A cell-tied draw would be a third model.

These generators do not reproduce Figures 5.1–5.3. Those figures depend on unprinted seeds and on real depth vectors that are not in the diploma.

Matched checks use data from the same likelihood that is fitted. A matched check that recovers its own labels is a software test. It is not evidence about tumors. The scale identities in §5.6 and §6.4 are identifiability checks. They are not tumor results.

### 11.5 Symmetry and label switching

**Symmetric start.** From `init_symmetric`, after any number of deterministic sweeps of §5.5 or §6.3,

\[
\max_{k\neq k'}\|\tilde\pi_{\cdot k}-\tilde\pi_{\cdot k'}\|_\infty = 0
\]

within \(10^{-12}\), and the same equality for \(\tilde u\). The test runs at \(K=2\) on V2-unequal and on the V3 grid. This start is not used for the posterior comparison.

**Reference start.** From the asymmetric logits in §5.5, build one recorded dataset with \(K=2\), \(N=2\), \(M=6\), the V2-unequal catalogue, the two clones assigned different states, and depth at least 20 in every block. After the recorded iteration cap, that max-norm is greater than \(10^{-3}\), and the same bound holds for \(\tilde u\) on the blocks where the clones differ. Repeat the construction for V3 with the negative binomial. A dataset in which both clones carry the same state is not this check. If the bound fails, the run is reported as a failure to break symmetry.

**Exchangeability.** The prior is exchangeable in the clone index. The exact posterior marginal is \(P(z_j=k\mid\mathrm{data})=1/K\) for every cell \(j\) and every label \(k\). A \(q\) that has locked onto one labeling has a large total variation against that flat marginal even when it matches a mode. Permuting the columns of the flat marginal does not reduce that distance. Do not score total variation on the raw marginals \(P(z_j=k)\).

**Configuration distance.** For a factorized \(q\),

\[
q(Z,Y)
=
\prod_j \tilde\pi_{j,z_j}
\prod_{i,k}\tilde u_{i,k,y_{ik}}.
\]

For each permutation \(\sigma\) of the \(K\) clone indices, apply \(\sigma\) to the clone index of both \(Z\) and \(Y\) in the exact posterior, and compute

\[
\mathrm{TV}(q,\, p\circ\sigma)
=
\frac12\sum_{(Z,Y)}\big|q(Z,Y)-p(\sigma(Z),\sigma(Y))\big|.
\]

Report the minimum over the \(K!\) permutations. At \(K=2\) there are two. At \(K=1\) there is nothing to permute, and the sum is over the \(T^{N}\) states of \(Y\). Do not require the minimum to be 0 when \(K>1\). When the exact posterior is itself exchangeable, \(p\circ\sigma=p\) and the minimum equals the unpermuted configuration distance. The permutation is still computed. It does not cancel a mode-seeking gap. If the exact posterior splits its mass across the two labelings, reverse KL selects one mode, and a gap near one half is that approximation. Report also the total variation between \(\tilde\pi\) and the uniform matrix, only as a diagnostic that the symmetry was broken.

Hungarian assignment with the \(L_1\) column cost matches \(\tilde\pi\) to simulator truth. That is the metric of §4.4. It is not this posterior calibration.

The diagnostic total variation between \(\tilde\pi\) and the uniform matrix is the mean over cells of \(\tfrac12\sum_k|\tilde\pi_{jk}-1/K|\).

### 11.6 Label-invariant co-clustering

**Extension, evaluation only.** Added after Stage 1.1 approval. It does not change a likelihood, an ELBO, a sampler, or a coordinate update.

For cells \(j\) and \(j'\),

\[
c^q_{jj'}
=
\sum_{k}\tilde\pi_{jk}\,\tilde\pi_{j'k},
\qquad
c^p_{jj'}
=
\sum_{Z,Y}p(Z,Y)\,1\{z_j=z_{j'}\}.
\]

For V1 the same formulas use the posterior mean of the RNA labels, and \(c^p\) is the co-clustering probability under the enumerated label posterior. A common permutation of the clone index leaves both matrices unchanged. The distance is the mean absolute deviation over pairs \(j < j'\). It is reported beside the configuration total variation of §11.5. It does not replace that total variation, and it is not the Hungarian \(L_1\) match to simulator truth. At \(K=1\) every entry equals 1.

---

## 12. Data contract

Arrays, not file formats. Stage 1.2 chooses the on-disk layout.

| Model | Required arrays | Types |
| --- | --- | --- |
| V1 | \(A^G,D^G,A^E,D^E\), \(T\), \(I^G\), \(f\), \(C\), \(\varepsilon\) | Counts integer. \(T\) integer pairs. \(I^G\) integer. |
| V2 | `AD`, `DP`, `RD`, block lengths, \(K\), catalogue | Counts integer. Lengths positive. |
| V3 | V2 arrays plus \(s\), \(\mu_0\), \(\phi\), `scale_anchor` | \(s\) and \(\mu_0\) positive float64. \(\phi>0\). |

No silent reordering of cells or blocks. Evaluation joins on stored ids. A result object stores the spec version, the model name (`v1_gibbs`, `v1_hillclimb`, `v2_practical`, `v2_plugin`, `v2_hard_elbo`, `v2_printed`, `v3`), the seed, the constants from §8, and the objective trace. A simulator record also stores `generator_name` and `theta_source` from §11.4.

`v2_printed` is specified in §5 so the free model is not forgotten. It is not a standard experiment. Stage 1.5 implements it only if the hard ELBO on §11.2 is already in place, and only at that size, with \(\gamma\) fixed or with a streaming Monte Carlo whose draw count is an input much smaller than \(10^6\). The historical draw count stays in the documentation as a historical draw count.

---

## 13. Constants

| Constant | Value | Label |
| --- | --- | --- |
| V2 beta pseudocount | 0.01 | Historical |
| V1 \(C\) | 2 unless overridden | Extension default. Historical: any \(C>1\). |
| V1 \(\varepsilon\) in \(\mathrm{Beta}(1,1+\varepsilon)\) | 0.01 unless overridden | Extension default. Historical: some positive number. |
| Phasing clip \(C\) | 100, historical option only | Historical |
| EM and ELBO \(\varepsilon\) | \(10^{-6}\) relative | Extension |
| \(\varepsilon_\rho\) | \(10^{-3}\) | Extension |
| \(\pi\), \(u\) prior | uniform | Extension default. The reference start is not this prior. |
| Reference initialization | independent \(\mathcal N(0,1)\) logits, softmax, fresh per clone | Extension, corrected. `init_symmetric` is diagnostic only. |
| V1 Gibbs length | 2000 on §11; \(10^4\) only if requested | Historical figure is \(10^4\) |
| V1 burn-in | 20% | Extension |
| Monte Carlo draws in the lost program | order \(10^6\) | Historical, not the reference default |
| float width on the reference path | 64 | Extension, required by the audit's hardware rules |

---

## 14. Attribution, licensing, and code that must not be copied

- The diploma text and figures are not vendored. Equations may be reimplemented. Attribution of the historical specification is "unpublished diploma `manuscript-2-110.pdf`, formal supervisor Yuanhua Huang".
- XClone 0.4.2 is Apache-2.0, copyright Rongting Huang, Yuanhua Huang, and the StatBiomed Lab, as stated in that repository. ClonoPhase does not copy those files. A numerical comparison against a freshly derived digamma identity is allowed. Importing `_vb_binomial.py` as the specification is not. That file is a Vireo-style binomial mixture, not the diploma ELBO.
- `phasing.py` carries a Vireo header. Do not copy it. The EM in §3.2 is reimplemented from Statement 4.1.
- Intended license of ClonoPhase, for Stage 1.8: Apache-2.0. This draft does not create the license file.
- README authorship, when a README exists: the diploma and its supervisors; the 2024 XClone paper as a different method that must not be conflated; ClonoPhase as a reconstruction, dated, with no novelty sentence.

---

## 15. Out of scope

The following are named so that later stages do not absorb them.

- A latent haplotype switch inside \(q\), and any paper about that construction.
- Hidden Markov or Potts priors on \(Y\).
- Automatic choice of \(K\), phylogenetic tree structure, RNA modules inside V3, mitochondrial or somatic-mutation modules.
- Reweighting the ELBO, L-BFGS as the definition of the fit, and TensorFlow Probability.
- Calibration, abstention rules, and adaptive windows.
- Downloads of STP, HCDSIM, CHISEL S0, or a reference genome.
- Treating CHISEL, Numbat, XClone, SIGNALS, SEACON, CNRein, or CNVeil calls as labels.
- Claiming that a matched simulation, a monotone ELBO, or a small total-variation distance on §11 establishes a new method.

---

## 16. Implementation roadmap

Stage 1.1 is this document. Stages 1.2–1.8 start only after this document is approved. Estimates of effort are not given. Hardware limits are those of §10.

### Stage 1.1. Mathematical specification

**Deliverable:** this file.  
**Exit:** written approval, or a reviewed edit of the constants in §13 and the V3 anchors in §6.4.  
**Not done in this stage:** package code, simulator, fits, downloads.

### Stage 1.2. Package foundation

Create this repository as an installable Python package beside the XClone tree, not inside it.

Include `pyproject.toml`, a test directory, a license file, a README that uses the attribution in §14, and a provenance module that writes the spec version and the seed. The data contract is §12. Documentation at this stage describes how to run tests. It does not describe results that have not been computed.

**Exit:** the package imports, and the test suite runs with zero tests of the models or with tests that are marked as not yet implemented. No model math is copied in from XClone.

**Complexity:** ordinary package install. Memory negligible. No GPU.

### Stage 1.3. Simulation

Implement the four generators in §11.4. Each one is deterministic given the parent seed and its own child stream.

**Exit:** the same parent seed reproduces each generator's counts byte for byte on this CPU. A second process with that seed matches. Editing the draws of one generator does not change the arrays of the other three when the spawn order stays the one in §11.4. Proposition C is visible on `gen_v3_fixed_theta` means: doubling \(s\) and halving \(\rho\) preserves the mean vector. Enumeration of a fixed-\(\theta\) model reads only `gen_v2_fixed_theta` or `gen_v3_fixed_theta`.

**Resources, theoretical:** the standard size in §10.3, under 100 MB, well under one second to draw. Bottleneck: none if counts stay integer and no four-way tensor is formed. Lightweight alternative: the one-block draw used by Proposition C.

### Stage 1.4. Historical V1

Implement `v1_gibbs` and `v1_hillclimb`, the Statement 4.2 and 4.3 conditionals, and Hungarian matching at the corrected complexity.

**Exit:** §11.1 passes. DNA labels are not updated. The two samplers are different functions.

**Resources, theoretical:** §10.3. Checkpoint the RNG state and the iteration index if \(S\) is large. The verification problem does not need a checkpoint.

### Stage 1.5. Historical V2

Implement `v2_practical`, `v2_plugin`, and `v2_hard_elbo` for both instances in §11.2. Compare both objectives with the enumerated posterior by the permutation minimum in §11.5.

**Exit:** §11.2 passes, including the recorded and unthresholded total variation on V2-unequal at \(K=1\). The plugin is not described as the ELBO of the hard model. `v2_printed` with a free normal \(\gamma\) is implemented only as a streaming option on this same grid, or is left unbuilt and marked as specified but not standard. It is not required for exit if the hard ELBO and the plugin are both tested.

**Resources, theoretical:** 1024 hypotheses, under 1 MB, under one second. Bottleneck: implementing Adam or a \(10^6\)-draw Monte Carlo instead of the sum. Lightweight alternative: V2-equal, where every state has the same total, depth drops out, and the \(K=1\) posterior of \(Y\) is a product of categoricals. V2-unequal is the coupling measurement. It is not a case in which the factorized optimum and the posterior agree.

### Stage 1.6. Proposed V3

Implement the ELBO and the coordinate ascent in §6.3, the anchor flag in §6.4, and the numerical comparisons in §11.3.

**Exit:** §11.3 passes. A fit with `scale_anchor: none` cannot emit a whole-genome-duplication call. A fit with frozen \(s\) reports both halves of Proposition B: the multiplicative comparison, and the floored residual.

**Resources:** the §11.3 grid for acceptance. The standard \(200\times 200\) synthetic fit is allowed here only after a one-sweep memory reading under 2 GiB. **Theoretical** cost \(O(NMKT)\) per sweep. Bottleneck: estimating \(s_j\) from the cell total inside the ELBO, which reintroduces Proposition C and must not be the default. Lightweight alternative: the one-cell algebraic comparison of Proposition C.

### Stage 1.7. Validation

- Unit tests of §11.
- The scaling curve of §10.3, with measured time and peak resident set written next to the theoretical column. Do not replace the theoretical numbers. Report both.
- A product of an independent BAF categorical posterior and an independent depth categorical posterior, implemented inside ClonoPhase, as a baseline on the synthetic grids. This baseline is a software comparison. It is not the 2024 XClone program, and a win against it on matched data is not a biological result.
- No external caller is required for exit. If one is ever run, its output is a column in a table, not ground truth, and it brings no download.

**Exit:** tests pass, the scaling table exists, peak resident set on the standard grid is measured and is under 6 GiB, and the report separates measured numbers from §10.

### Stage 1.8. Release preparation

README, a minimal example that runs §11.3 from a seed, `pyproject.toml` metadata aimed at PyPI, and a GitHub-ready tree. The example's expected numbers are generated by the tests, not typed in from the diploma.

**Exit:** a clean environment installs the package and runs the example and the tests without a network fetch and without a GPU.

**Not in this stage:** a novelty claim, a Zenodo deposit, a bioRxiv draft. A manuscript, if the owner asks for one after the code exists, describes a reconstruction and cites the diploma as unpublished historical work. The seven-day novelty review is a later project with its own GO/NO-GO. This roadmap does not start it.

---

## 17. Approval checklist

Implementation should wait until these choices are accepted or replaced. They are extensions, collected here so a review can change them without rereading the derivations.

1. Reference inference is coordinate ascent for V2 and V3, and `v1_gibbs` for V1. Adam and the printed hill climb are named historical options, not the acceptance path.
2. `v2_practical` fixes \(\theta_t\) at the beta prior mean, not at the undefined ratio \(c_m/(c_m+c_p)\). `v1_gibbs` and `v1_hillclimb` initialize \(\Theta\) at the prior mean. The mode on the boundary \(\{0,1\}\) is not an initial value.
3. \(\varepsilon_\rho = 10^{-3}\), V1 defaults \(C=2\) and \(\varepsilon=0.01\), uniform priors, ELBO tolerance \(10^{-6}\). The reference start is the asymmetric logit draw in §5.5. `init_symmetric` is a diagnostic fixed point, for V2 and for V3.
4. V3 uses a mean-dispersion negative binomial, a frozen \(\phi\), and a library size that is an input. `size_factor_total` is not the default. The additive floor breaks exact biological doubling of the mean. Proposition C, the library-size confounding, remains an equality.
5. The hard V2 ELBO is verified by enumeration on V2-equal and on V2-unequal, 1024 configurations at \(K=2\). The tolerance \(10^{-6}\) at \(K=1\) applies only where the factorized family contains the posterior. The distance at \(K>1\) is the minimum over clone permutations (§11.5). The plugin is a separate function, and its gradient of \(J\) includes \(-\log(\tilde u/u)\). The historical \(10^6\)-draw Monte Carlo is not a standard experiment.
6. The mean-field switch counterexample in §7 is a guard against adding a switch latent. It is not a reason to reject \(q(Z)q(Y)\) for V2 or V3.
7. No novelty sentence enters the README, the example, or a manuscript of this phase.
8. Phasing stops on the relative increase of the observed-data log-likelihood \(\ell\). The printed comparison of \(Q(\Theta^{(t+1)}\mid\Theta^{(t+1)})\) with \(Q(\Theta^{(t)}\mid\Theta^{(t)})\) is not the rule, and neither is a difference of \(Q\) terms conditioned on different parameters.
9. `v1_gibbs` draws every catalogue beta, including a pair that no current label uses. That unused draw is the prior.
10. The four generators in §11.4 have separate child streams. Fixed-\(\theta\) enumeration does not read `gen_v2_random_theta`.
11. Label-invariant pairwise co-clustering (§11.6) is an additional evaluation metric. It does not replace configuration total variation or Hungarian assignment.
