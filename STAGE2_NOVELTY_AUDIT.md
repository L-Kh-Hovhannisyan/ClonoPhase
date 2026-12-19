# Stage 2 novelty audit

Date of this audit: 2026-12-17. Package version 0.1.2. Specification version 0.1.1.

This file is a feasibility decision. It is not a paper, a preprint, or a claim that ClonoPhase is a new caller. The original tree `the separate XClone tree` was not modified. No remote was created, nothing was uploaded, and `v2_printed` was not implemented.

## 1. Decision

**Overall recommendation: NO-GO.**

None of the four applied directions produced evidence of an original improvement with biological utility. Two directions were measured on data drawn from the ClonoPhase likelihood, with the drawing process as ground truth. In both, the reconstruction either matched a k-means baseline or did worse. The other two directions are already occupied by published methods, and no small public count matrix with independent ground truth fit the machine limit. A synthetic success would not have been enough to claim biological utility. The synthetic results here are negative, so they do not support a conditional go either.

| Direction | Decision | Why |
| --- | --- | --- |
| 1. False mirrored subclonal CNAs | NO-GO | Exact V3 posterior calls the allele flip as a second clone. V3 and k-means have the same false-clone rate. HCDSIM (2026) already measures this failure in real callers. |
| 2. Transfer of DNA clones to scRNA-seq cells | NO-GO | clonealign, cardelino, and TreeAlign already do this. No dataset with experimental clone labels was small enough and independent of another algorithm. |
| 3. Rare tumor clones | NO-GO | On a 1-of-24 synthetic minority cell at allele depth 15, V3 separated it in 1 of 8 seeds and k-means separated it in 8 of 8. Clonalscope and HCBench already study this problem. |
| 4. Whole-genome duplication versus depth and library size | NO-GO | With `scale_anchor="none"` the fit stores `wgd_call = null` and the message `whole-genome duplication is not identified`. Songbird (2026) already treats binned depth ratios as unable to identify WGD, using fragment geometry this package does not read. |

## 2. What was executed

Reconstruction fixes from the Stage 1 report are in version 0.1.2 and are summarized in section 3. The weak-signal V3 failure was compared with the exact posterior, 24 restarts, a simulator-state start, a symmetric start, a dispersion misspecification, a V3 fit to V2 counts, and a depth sweep. The raw record is `v3_failure_diagnosis.json`, produced by `examples/diagnose_v3_k2.py`.

The applied pilot is `examples/stage2_pilot.py`. It writes `stage2_pilot_results.json`. Draws use `numpy.random.SeedSequence(20261217)` for the mirror grid and `SeedSequence(20261218)` for the minority-cell grid. These streams are not the four generator children in SPEC §11.4. The likelihood is the fixed-theta negative-binomial model, so the mirror grid can be enumerated. Ground truth is the label design that drew the counts. No caller output is scored as truth.

Hardware used for the pilot: the process high-water mark was 185.328125 MiB and the virtual peak was 2467.32421875 MiB. Wall time was 24.31680690000212 seconds. `MemTotal` was 15393.5390625 MiB. The root filesystem had 250 GB available of 937 GB (`df -h` on 2026-12-17). No GPU was used. The 6 GiB process cap was not approached by resident memory.

## 3. Stage 1 closure

The three reconstruction items left open in `STAGE1_FINAL_REPORT.md` §13 are closed in code. The archived `stage1_measurements.json` was not regenerated, so its old effective-sample-size field and its old Proposition C field stay as historical measurements.

Proposition C in `examples/measure_stage1.py` now evaluates `log_nb_pmf` at means `1 * mu0 * 2` and `2 * mu0 * 1` separately. On counts `[0, 3, 10, 40]`, dispersion 0.1, and `mu0 = 10`, the pilot recomputed both vectors. The maximum absolute gap was 0.0.

A constant Gibbs series is reported as `ess_status="constant_chain"` with a non-finite effective sample size. An alternating series of 40 ones followed by 40 zeros has status `computed` and effective sample size 2.999062792877226. That value is a property of this series. It is not a mixing certificate for the V1 chain in the Stage 1 JSON.

The reference phasing start `theta = p = 1/2` is a fixed point on every count matrix. On the 8 by 6 count matrix in `tests/test_phasing.py`, the reference run stops after 1 iteration at log-likelihood -280.0314609462179. The optional start `initial_theta = 0.2` is an experiment, not a change of the reference rule. It takes 3 iterations, ends at log-likelihood -272.7149047825154, and has relative increases 0.16652974652567135, 3.6547775217048816e-06, and 1.2936548275925974e-08. The reference initialization was not moved off 1/2.

`v2_printed` remains specified and is not built.

## 4. Cause of the recorded V3 failure

The Stage 1 measurement is `gen_v3_fixed_theta` seed 3, fit seed 3, states `(2, 0)` and `(2, 1)`, allele depth 20, `mu0` 10, dispersion 0.1, 6 cells, 2 blocks, `K = 2`. Configuration total variation was 0.9385869284318676. Pairwise co-clustering mean absolute deviation was 0.4535453755014475. The optimization stopped at iteration 7 because the minimum relative increase was 8.351681962339886e-07. The fit objective was -53.90027932328008 and the enumerated ELBO was -53.900279323280074.

Recomputing the generator shows why that draw cannot identify clones. Seed 3 assigned both clones the state column `[[1, 1], [0, 0]]`. Seed 4 did the same. The other six seeds at this depth assigned different states to the two clones. The likelihood does not depend on labels when the two clones carry the same states, so the posterior cannot prefer clone-mates over other pairs.

The exact posterior on the seed-3 grid has 1024 atoms. Its entropy is 4.263087494804262 nats, against a uniform entropy of 6.931471805599453 nats. The largest atom is 0.014209936649716634. The simulator configuration has mass 0.028419873299433268. The exact mean co-clustering is 0.5435138750988173 on the 6 pairs that share a simulator label and 0.5435138758154985 on the 9 pairs that do not. Those two means are the same for this purpose: the posterior does not separate the clones.

Twenty-four fits (data seeds and fit seeds on a 4 by 6 grid, recorded in the JSON) have maximum adjusted Rand index 0. Nine of the 24 have co-clustering mean absolute deviation below 0.1. Their minimum is 0.04351387552882568, which is the gap between a uniform `1/K` co-clustering and the flat exact pairwise probabilities. The median deviation is 0.45355594817198425. Configuration total variation ranges from 0.0905640544003736 to 0.9387145240488255, with median 0.9386039136750342. The low-deviation fits are uninformative. The high-deviation fits are peaked and do not match the diffuse posterior. That peak is reverse-KL mode seeking. It is ordinary mean-field behavior, and it is not offered here as a method.

Starting from the simulator factors (probabilities floored at 1e-8 and renormalized) also ends at adjusted Rand index 0, configuration total variation 0.0905640544003736, and co-clustering deviation 0.04351387552882606, after 2 iterations. The symmetric start lands on the same flat point. Coordinate ascent leaves the simulator labels because those labels are not a stable mode once the states are identical.

The same optimizer recovers the clones when the states differ. In the depth sweep, seeds 3 and 4 are the adjusted-Rand failures at allele depths 10, 20, 40, and 80, which is the identical-state pair and does not change with depth. Seed 5 fails only at allele depth 5, where the states differ and the posterior is diffuse (median simulator mass 0.48784634141574446, median entropy 2.821382086348017). At allele depth 20 the median co-clustering deviation across eight seeds is 1.0165376433148296e-06 and the median simulator mass is 0.9989047036321015, with seeds 3 and 4 inside that median as the two failures.

A fit that uses dispersion 2 on data drawn at dispersion 0.1 has adjusted Rand index 0 and co-clustering deviation 0.4525995578863334. A V3 fit to the V2 multinomial draw at seed 3 has adjusted Rand index 0, 3 iterations, and objective -83.59553442384767. That draw was not enumerated under the V3 likelihood. Neither check produces a separate numerical failure. On the original grid the fit objective matches the enumerated ELBO.

Classification of the Stage 1 number:

- Poor initialization or a bad local optimum does not explain it. The simulator start and the symmetric start agree, and no restart reaches adjusted Rand index 1.
- Mean-field factorization explains the peaked restarts, which sit far from a diffuse posterior. It does not create the non-identification. The exact posterior is already non-identifying.
- Weak identifiability is the cause. The two clones were given the same copy-number states.
- The data were drawn from the likelihood that was fitted, so this particular failure is not misspecification of the observation model.
- No scalar bug is indicated. The objective matches the enumerated ELBO, and identified seeds are recovered.

No new inference algorithm is proposed.

## 5. Literature review

Papers below were checked against publisher or PubMed records, or against files fetched from those papers, in December 2026. Numbers are quoted only where the fetched text stated them.

### 5.1 False mirrored subclonal CNAs

**Biological problem.** A mirrored subclonal CNA is a reciprocal copy-number swap between homologous haplotypes across clones. CHISEL introduced the event class on breast-cancer single-cell genomes: Zaccaria and Raphael, *Nature Biotechnology* 39:207–214 (2021), DOI [10.1038/s41587-020-0661-6](https://doi.org/10.1038/s41587-020-0661-6). A false mirror is the same pattern produced by an unstable haplotype orientation rather than by two real clones. The two are not separable from allele counts alone if the opposite haplotype is also a legal copy-number state.

**Strongest current evidence.** Feng, Jiang, Peng, Jin, He, and Chen, *Genome Biology* (2026), published 23 November 2026, DOI [10.1186/s13059-026-04358-7](https://doi.org/10.1186/s13059-026-04358-7). HCDSIM simulates eleven haplotype- and clone-specific event types, including mirrored subclonal CNAs, and HCBench scores callers against that ground truth and, separately, scores concordance on real tumors. Code is MIT: [HCDSIM](https://github.com/BioThinkLab/HCDSIM), [HCBench](https://github.com/compbioclub/HCBench). The paper’s data-availability statement archives the code at DOI [10.5281/zenodo.23644106](https://doi.org/10.5281/zenodo.23644106) and DOI [10.5281/zenodo.23386948](https://doi.org/10.5281/zenodo.23386948).

Fetched results from that paper:

- Mirrored events were the hardest class. Of 271 ground-truth records in 44 regions, CHISEL recovered at most 18 at 5 Mb. Bin-level accuracy was at most 0.11 at 5 Mb and 0.13 at 100 kb.
- At 100 kb, CHISEL reported 53.7, 84.1, and 55.6 mirrored events per cell in TN1-ACT, TN3-ACT, and sc-ILMN-1. CNRein reported 0.10–1.68. The event regions barely overlapped between callers.
- SEACON ranked fourth or fifth on mirrored events. The benchmark constructed its haplotype-specific profiles with a global phasing step that assigns one orientation per bin to all cells, so opposite haplotypes in different subclones cannot be represented.
- On real tumors the callers did not agree on clone structure. HCBench-real measures concordance and fit to observed depth and allelic signal. Concordance is not accuracy.
- The accumulated-event scores are computed on the ground-truth bins an event spans. They do not by themselves count extra mirrored calls outside those bins. The per-cell event counts are the comparison that shows the excess calls.

**Other methods.** CNRein (Ivanovic and El-Kebir, *Genome Biology* 26:87, 7 April 2025, DOI [10.1186/s13059-025-03553-2](https://doi.org/10.1186/s13059-025-03553-2)) is an evolution-aware caller. Its input is a BAM file. On one 10x breast-cancer sample the paper reports phylogeny parsimony 397 for CNRein, 40,222 for SIGNALS, 8,506 for CHISEL, and 2,076 for Alleloscope. The GitHub repository states that the reinforcement-learning step follows GReinSS. Their timing note used a laptop with 96 GB of RAM. SEACON (*Bioinformatics* 40(8):btae506, 12 August 2024, DOI [10.1093/bioinformatics/btae506](https://doi.org/10.1093/bioinformatics/btae506); code [NabaviLab/SEACON](https://github.com/NabaviLab/SEACON), Zenodo [10.5281/zenodo.12727008](https://doi.org/10.5281/zenodo.12727008)) improves segmentation and ploidy choices and, in that paper’s own discussion, leaves haplotype-specific mirrored events as future work. Numbat (Gao et al., *Nature Biotechnology* 41:417–426, 2023, DOI [10.1038/s41587-022-01468-y](https://doi.org/10.1038/s41587-022-01468-y)) and CalicoST (Ma, Balaban, and Raphael, *Nature Methods* 21:2239–2247, 2024, DOI [10.1038/s41592-024-02438-9](https://doi.org/10.1038/s41592-024-02438-9)) already model haplotype phase for copy number, from expression and from spatial transcriptomics respectively. Alleloscope (Wu et al., *Nature Biotechnology* 39:1259–1269, 2021, DOI [10.1038/s41587-021-00911-w](https://doi.org/10.1038/s41587-021-00911-w)) estimates allele-specific copy number and describes multiallelic configurations that share a total. SIGNALS is the haplotype-specific HMM used in Funnell, O’Flanagan, Williams, and colleagues, *Nature* (2022), DOI [10.1038/s41586-022-05249-0](https://doi.org/10.1038/s41586-022-05249-0), with code archived at DOI [10.5281/zenodo.6642342](https://doi.org/10.5281/zenodo.6642342).

**What ClonoPhase can and cannot add.** V3 has a catalogue of `(maternal, paternal)` states and a fixed allele frequency per state. It has no per-cell phase-switch latent. For the prior-mean frequencies used by the package, the frequency of `(0, 2)` is one minus the frequency of `(2, 0)`, and the two states have the same floored amplification. An allele flip is then the same sampling distribution as the opposite state. Section 6 measures that identity. Reducing false mirrors would require a representation the reconstruction does not have, and the published callers above already target that representation. Adding one would be a different model, not a completion of V3.

**Data.** The hcCNA-bench deposit is Zenodo [10.5281/zenodo.21167429](https://doi.org/10.5281/zenodo.21167429), license CC-BY-4.0. The record API lists 30 files and 155,883,664,674 bytes. It was not downloaded. HCDSIM’s quick start also asks for `hg38.fa`, `wgsim`, `bwa`, and `samtools`. Those were not installed. HCBench’s `exp/` directory contains CHISEL and Alleloscope matrices of a few hundred kilobytes. The HCBench README describes real-data mode as a comparison of callers without ground truth. Those matrices were not used as truth.

**Acceptance rule used here.** Accept only if, on a phase-error design whose copy number is one state, the exact posterior keeps the cells in one clone and V3’s extra-clone rate is lower than k-means on the same counts. Reject if the exact posterior puts its mass on the false split, or if V3 does not beat k-means.

**Feasibility.** The enumerable grid in section 6 finishes in seconds and stays under 200 MiB resident. A reanalysis of the 156 GB bench or a CNRein-scale BAM run does not fit a 6 GiB process cap or a decision not to download that archive.

### 5.2 Transfer of DNA-defined clones to scRNA-seq cells

**Biological problem.** DNA and RNA are often measured on different cells from the same tumor. The task is to assign each expression profile to a clone whose copy number was inferred from DNA.

**Published methods.** clonealign (Campbell et al., *Genome Biology* 20:54, 2019, DOI [10.1186/s13059-019-1645-z](https://doi.org/10.1186/s13059-019-1645-z)) maps scRNA-seq cells to scDNA copy-number clones. cardelino (DOI [10.1038/s41592-020-0766-3](https://doi.org/10.1038/s41592-020-0766-3)) integrates somatic clonal structure with single-cell transcriptomes. TreeAlign (Shi, Williams, Satas, et al., *Nature Communications* 15:2482, 2024, DOI [10.1038/s41467-024-46710-0](https://doi.org/10.1038/s41467-024-46710-0)) assigns expression profiles to a scDNA phylogeny and models dosage and allelic imbalance. In the regime they report, with 60% of genes carrying dosage effects, 1,000 cells, and 500 genes, TreeAlign’s mean assignment accuracy was 91.1% and clonealign’s was 75.1%. A protocol is Shi, Zatzman, Shah, and McPherson, *Methods in Molecular Biology* 2932, first online 9 August 2025, DOI [10.1007/978-1-0716-4566-6_7](https://doi.org/10.1007/978-1-0716-4566-6_7). XClone (Rongting Huang, Xianjie Huang, Tong, Yan, Leung, Stegle, and Yuanhua Huang, *Nature Communications* 15:6684, 2024, DOI [10.1038/s41467-024-51026-0](https://doi.org/10.1038/s41467-024-51026-0)) calls allele-specific CNAs from scRNA-seq itself. The diploma V1 model is a BAF transfer from DNA labels to RNA cells. It is the object reconstructed in this package. It is not a new transfer method, and it is not the 2024 XClone program. The diploma author is not named in the source manuscript and is not identified with Rongting Huang.

**Data that was not downloaded.** TreeAlign’s initial-submission deposit, Zenodo [10.5281/zenodo.7517412](https://doi.org/10.5281/zenodo.7517412), is CC-BY-4.0 and contains `scdna_data.tar.gz` (76,243,027 bytes), `scrna_data.tar.gz` (373,993,693 bytes), and `treealign_data.tar.gz` (2,480,027 bytes). The record describes copy-number profiles, B-allele frequencies, trees computed with HDBSCAN, and TreeAlign assignments. Those labels are outputs of algorithms. This audit does not treat them as ground truth. The RNA archive is also larger than the small matrices requested for this pass.

**What ClonoPhase could add.** V1 can be compared with a nearest-centroid rule on BAF. That comparison reproduces the reconstructed model. It does not address expression, dosage, or phylogeny, which are the parts TreeAlign and clonealign already publish. No acceptance test was run, because a pass would be a reproduction and a public matrix with experimental clone labels was not available inside the download rules.

**Acceptance rule.** Accept only with a public count matrix whose clone labels come from the experimental design or from an orthogonal assay, and only if V1 improves precision, recall, and calibration over a BAF centroid baseline and over clonealign or TreeAlign on held-out cells. Reject if the comparison only reruns the diploma model or scores one caller against another caller.

### 5.3 Rare tumor clones

**Biological problem.** A clone present in a small fraction of cells is easy to absorb into the majority profile, and it is also easy to invent by splitting noise.

**Published methods.** Clonalscope (Wu, Rong, Sathe, et al., *Nature Methods* 22:1846–1856, 2025, DOI [10.1038/s41592-025-02773-5](https://doi.org/10.1038/s41592-025-02773-5)) detects subclones from copy-number profiles with a nested Chinese restaurant process and can take a bulk-DNA prior. Code: [seasoncloud/Clonalscope](https://github.com/seasoncloud/Clonalscope). HCBench already ranks callers on clone recovery across balanced, ancestral-dominant, and evolved-dominant mixtures, including settings where one clone is uncommon. Alleloscope is discussed there as a strong clone caller on several of those designs. This audit does not repeat a ranking that was not re-read from a table in this session. XClone’s abstract and figure 5 concern a minor clone in a recurrent astrocytoma, scored against other expression callers. Those expression labels are not DNA ground truth.

**What ClonoPhase could add.** Exact enumeration is limited to tiny grids (1,024 configurations at 6 cells, 2 blocks, 2 clones, and 2 states). A rare biological clone is a small fraction of hundreds or thousands of cells. Section 4 shows that the current coordinate ascent does not recover structure when the likelihood is flat. Section 6 measures a 1-of-24 minority cell directly.

**Acceptance rule.** Accept only if, at allele depth 15 with one minority cell out of 24, V3’s recall of that cell exceeds k-means by at least 0.25 and the adjusted Rand index is at least as high, on eight seeds. Reject otherwise. A win only at allele depth 60, where both methods already succeed, is not sufficient.

### 5.4 Whole-genome duplication versus depth and library size

**Biological problem.** Doubling every copy number multiplies read depth. A library-size or coverage change multiplies read depth as well. Allele ratios can stay near one half in a balanced duplication, so B-allele frequency does not name the ploidy.

**Published statements.** Songbird (Wesley et al., *Nucleic Acids Research* 54(18):gkag960, 2026, DOI [10.1093/nar/gkag960](https://doi.org/10.1093/nar/gkag960)) states that callers which use read-depth ratios in bins leave whole-genome duplication unidentifiable. Songbird estimates mean ploidy up to 6 from the geometry of Tn5 fragments in DLP+ data, not from a binned count matrix. Code: [GastroEsoLab/Songbird](https://github.com/GastroEsoLab/Songbird). XClone’s abstract says the expression model can potentially indicate whole-genome duplication. ClonoPhase does not reimplement either method.

**What the reconstruction already shows.** SPEC §5.6 and the Stage 1 measurements: multiplicative scaling of a floored amplification vector leaves the block frequencies unchanged, while the biological map `tau -> 2 tau` changes them. The measured frequency gap is 3.9952044761593086e-05. With `scale_anchor="none"`, V3 stores the message `whole-genome duplication is not identified` and `wgd_call` null. The pilot repeats that message on one mirror draw and records the amplification values: `rho(2, 0) = 1.001`, `rho(4, 0) = 2.001`, and `2 * rho(2, 0) = 2.002`. The biological double and twice the floored amplification differ by -0.0009999999999998899. Proposition C is a different identity: `(s, rho) = (1, 2)` and `(2, 1)` have the same negative-binomial mean. The recomputed log-likelihood gap on counts `[0, 3, 10, 40]` is 0.0. That identity is why library size and amplification are not separated by the mean. It is a property of the model, not a detector.

**Data.** Songbird needs fragment start and end coordinates. Those are BAM-scale inputs and were not downloaded. A binned count matrix cannot host the comparison Songbird makes.

**Acceptance rule.** Accept only if a fit on counts, without fragment coordinates, names a whole-genome duplication that was part of the experimental design and rejects a pure library-size rescaling of the same relative profile, with a predeclared false-call bound. Reject when `scale_anchor="none"` declines to call, or when the only separation is the additive-floor gap already measured in Stage 1.

## 6. Pilot

### 6.1 Protocol

Three enumerable designs, each with 6 cells and 2 blocks, allele depths 10 and 40, `mu0` equal to half the allele depth, dispersion 0.1, library size 1, and eight data seeds. The catalogue for the mirror designs is `(2, 0)` and `(0, 2)`. The positive control uses `(2, 0)` and `(2, 1)`.

- **True mirror.** Labels `[0, 0, 0, 1, 1, 1]`. Block 0 gives clone 0 state `(2, 0)` and clone 1 state `(0, 2)`. Block 1 reverses that assignment.
- **Phase error.** Every cell is drawn from `(2, 0)` on both blocks. Alleles of cells 3, 4, and 5 are then replaced by `depth - allele`. The biological copy number is one state. A second occupied clone is a false clone.
- **Copy-number difference.** Labels as in the true mirror. Clone 1 carries `(2, 1)` on both blocks. This is a control that the fitter can recover a state change that also changes total copy number.

K-means uses two clusters, ten initializations, and the data seed as `random_state`. Features are the allele fraction and `log1p` of the read depth, standardized inside the replicate. V3 is coordinate ascent at `K = 2` and at `K = 1`, fit seed 0, anchor `simulator_truth`. The exact posterior is enumerated for both values of `K`. Held-out cells are indices 2 and 5. The training fit is on the other four cells. The score is the average plug-in log likelihood of the held-out cells under the fitted state factors and a uniform clone weight. That plug-in is not the exact posterior predictive.

Pair precision, recall, and F1 use hard labels. A pair is a positive call when the two cells receive the same label. Extra-clone rate is the fraction of seeds whose hard labeling uses more labels than the biological design.

The minority-cell design has 24 cells, one of them in clone 1, four blocks, states `(2, 0)` and `(2, 1)` with clone 1 on the second state in every block, allele depths 15 and 60, and eight seeds. Enumeration was not run at this size. Recall is 1 when the minority cell’s hard label differs from the majority label among the other 23 cells.

An eight-seed initialization sweep refits one phase-error matrix (allele depth 40, data seed 0) from fit seeds 0 through 7.

### 6.2 Phase error and true mirror

At allele depth 40, on all eight phase-error seeds, V3 and k-means each have adjusted Rand index 0, pair precision 1, pair recall 0.4, and F1 0.5714285714285715. The extra-clone rate is 1 for both. The exact posterior puts mass 0.9999999999999981 on configurations that separate cells `{0, 1, 2}` from cells `{3, 4, 5}`, and mass 0 on configurations that use a single clone label. The median log-evidence gap, `K = 2` minus `K = 1`, is 1241.078024787817. The median held-out plug-in gap is 7.608420899144492, so the false second component also predicts the held-out flipped cell better than the one-clone model. The largest absolute gap between the V3 objective and the enumerated ELBO is 2.1316282072803006e-14.

The eight fit seeds on the depth-40 seed-0 phase-error matrix reach one objective, -56.03084778953661, adjusted Rand index 0, and an extra clone, with ELBO gap 1.4210854715202004e-14. The false clone is not an unlucky start.

The true mirror at allele depth 40 is recovered by both methods: adjusted Rand index 1, pair F1 1, extra-clone rate 0. Median evidence gap 1251.3380610139625. Exact biological co-clustering error 7.549516567451064e-16. ELBO gap at most 1.4210854715202004e-14.

Allele depth 10 gives the same pattern. Phase-error extra-clone rate is 1 for V3 and for k-means, with the same F1 0.5714285714285715. True-mirror adjusted Rand index is 1 for both. The median evidence gaps match numerically at this depth (311.95996985850434) because the prior-mean allele frequencies are close to 0 and 1, so many binomial draws sit on the boundary. At allele depth 40 the two medians differ.

The algebraic reason is the catalogue. With pseudocount 0.01, the prior-mean frequency of `(0, 2)` equals one minus the frequency of `(2, 0)`, and both states have amplification `1.001`. Flipping alleles does not change the negative-binomial mean. The phase-error sample is a draw from the opposite catalogue state. V3 has no leftover parameter that means “same copy number, flipped phase.”

The positive control is recovered at both depths. At allele depth 40, V3 and k-means have adjusted Rand index 1 and extra-clone rate 0. Median evidence gap 86.27860904515276. At allele depth 10 the evidence gap median is 20.74257575277145 and the adjusted Rand index is 1 for both. The held-out plug-in gap on the depth-40 control is unstable across seeds (values include gaps below 0.01 and two gaps near 15.6). The median is 0.0005345009084560814. That median is a weak score on two cells with a uniform clone weight. The full-data evidence and the adjusted Rand index are the results used for the decision.

Direction 1 fails its acceptance rule. The exact posterior calls the false clone, and V3 does not reduce the false-clone rate relative to k-means. The failure is the observation model, not a bug in coordinate ascent and not a local optimum.

### 6.3 Minority cell

At allele depth 15, V3’s median adjusted Rand index is 0 and its minority-cell recall is 0.125 (1 of 8 seeds). K-means has adjusted Rand index 1 and recall 1 on all 8 seeds. The V3 median pair F1 is 0.9565217391304348, which is the F1 of labeling all 24 cells with one clone: 253 true same-clone pairs out of 276 predicted same-clone pairs. At allele depth 60 both methods have adjusted Rand index 1 and recall 1.

Direction 3 fails its acceptance rule. At the depth where the methods disagree, the baseline is the one that finds the minority cell.

### 6.4 Whole-genome duplication check

On one true-mirror draw, `scale_anchor="none"` returns message `whole-genome duplication is not identified` and `wgd_call` null. Amplification values are those in section 5.4. Direction 4 fails its acceptance rule.

### 6.5 Runtime and memory

Sum of the recorded V3 fit times on the mirror grid is a few hundredths of a second per condition. The minority-cell fits sum to 0.05644298899642308 seconds at depth 15 and 0.09366837500419933 seconds at depth 60. The 24.3 second wall time is the enumeration, not the fit. Resident high-water mark 185.328125 MiB. Virtual peak 2467.32421875 MiB.

## 7. Why this is not a conditional go

A conditional go would need a measured advantage and a named public dataset that can test it under the 6 GiB cap. The measured comparisons have no advantage for ClonoPhase. The datasets that do have ground truth for mirrored events are the 155,883,664,674-byte hcCNA-bench archive and a simulator that needs a reference genome. CNRein’s own timing machine had 96 GB of RAM, and its input is BAM. Using CHISEL, Alleloscope, Numbat, or TreeAlign labels as a substitute for ground truth was declined.

The mean-field gap on the unidentified Stage 1 draw is real and is already described in the Stage 1 report. It is not a research program. The phase-error result shows the same qualitative split in the exact posterior, so a better approximation of that posterior would still call the false clone.

## 8. Limitations

- The pilot is synthetic. It uses the V3 likelihood and six or twenty-four cells. It does not estimate performance on a tumor.
- K-means is a statistical baseline. It is not CHISEL, CNRein, Numbat, or TreeAlign. Beating it was a minimum bar, and that bar was not cleared.
- The held-out plug-in uses the fitted factors as if they were a prior over states. On the copy-number control its median is not a reliable model-selection score. The decision uses the enumerated evidence and the adjusted Rand index.
- Pair F1 treats “same clone” as the positive class. On the phase-error design a perfect false split has recall 0.4 and F1 4/7 because only 6 of 15 pairs stay together.
- Seeds 3 and 4 of the Stage 1 generator are non-identifiable at every depth because the states are drawn before the counts. Reporting only the median adjusted Rand index would hide those two failures.
- Songbird’s fragment-geometry claim was not reimplemented, and XClone’s whole-genome-duplication indication was not rerun.
- HCDSIM’s numerical claims are taken from the paper text fetched for this audit. This session did not recompute CHISEL or CNRein.
- Package installation in a clean environment is recorded in section 9 after the wheel build. Until that section is filled from command output, the wheel check is not claimed.

## 9. Package verification

Built on 2026-12-17 with setuptools 72.1.0 and `python -m build` 1.5.0, using `python -m build --sdist --wheel --no-isolation`. The interpreter was Python 3.13.5. The 0.1.1 archives were removed before this build.

- Source distribution: `dist/clonophase-0.1.2.tar.gz`. It contains `STAGE2_NOVELTY_AUDIT.md`, `stage2_pilot_results.json`, `v3_failure_diagnosis.json`, `LICENSE`, `CHANGELOG.md`, `pyproject.toml`, the tests, and the examples.
- Wheel: `dist/clonophase-0.1.2-py3-none-any.whl`. It contains the `clonophase` modules, `LICENSE`, and package metadata. The audit travels in the source distribution.

A virtual environment was created at `/tmp/clonophase-clean` without `--system-site-packages`. The wheel installed there reports:

- `clonophase.__file__` = `/tmp/clonophase-clean/lib/python3.13/site-packages/clonophase/__init__.py`
- version `0.1.2`, spec version `0.1.1`
- metadata `License: Apache-2.0`, author `The ClonoPhase Authors`
- `clonophase.v2.V2_PRINTED_STATUS` = `specified but not a standard experiment`
- `fit_v2_printed` is not an attribute of `clonophase.v2`

That environment installed NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, and pytest 9.2.0. From `the repository root`, `/tmp/clonophase-clean/bin/python -m pytest -q --tb=line` collected 65 tests and exited 0.

This section was added after that run. The archives were rebuilt so the source distribution contains this text. The Python modules were unchanged, and the suite was not repeated after the documentation-only rebuild. Nothing was uploaded. `build/` and `src/clonophase.egg-info/` were removed after the rebuild.

## 10. Recommendation

**NO-GO.**

The reconstruction at version 0.1.2 is the deliverable. It is a checked implementation of the historical models and the approved corrections, with the Stage 1 failure explained and the four applied directions rejected. The next scientific step that would change this decision is a small public count matrix whose labels do not come from another caller, together with a model that can represent phase error separately from copy number. That model is not V3, and building it is outside this audit.
