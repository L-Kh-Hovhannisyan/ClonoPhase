# V1 applied novelty audit

Date of this audit: 2026-12-17. Package version 0.1.3. Specification version 0.1.2.

This file is a feasibility decision about DNA-to-RNA clonal assignment. It is not a paper and not a preprint. The Stage 2 decision in `STAGE2_NOVELTY_AUDIT.md` remains NO-GO for the evaluated V2 and V3 configurations. That decision is not reopened here. The original tree `the separate XClone tree` was not modified. Nothing was uploaded. `v2_printed` remains specified and is not built. The diploma author's name is not printed in the source manuscript and is not invented here. The diploma author is not Rongting Huang.

Raw measurements are `v1_applied_results.json`, written by `examples/v1_applied_experiment.py`. Median tables and figures are produced from that file by `examples/v1_applied_figures.py`. Downloaded matrices stay in `/tmp/clonophase-data` and are not part of the package.

## 1. Executive summary and research question

**Decision: NO-GO.**

The question is whether the reconstructed V1 BAF transfer, or the smallest statistically justified change to it, can assign RNA cells to DNA-defined clones in a way that is both useful and still unoccupied. A positive answer would need a measured gain over strong baselines on labels that were not produced by another caller, on a failure that clonealign, cardelino, TreeAlign, CCNMF, and scAlign do not already treat.

That gain was not found.

When segment allele frequencies are shared and informative, V1 does not beat a beta-binomial plug-in, a nearest centroid, a pooled binomial, or logistic regression. At RNA allele depth 1, DNA depth 30, and eight segments, the median accuracies on four seeds are 0.9625 for V1, 0.975 for the plug-in and the centroid, and 0.9875 for the pooled binomial and logistic regression. At RNA depth 20 every one of those five rules has median accuracy 1. Pooling fails when half of the segments have the opposite allele frequency: median accuracy 0.5125 against 1.0 for the per-segment plug-in and for V1. That is an argument for keeping segment-specific frequencies. It is the model V1 already has.

Severe allelic sparsity, at a keep probability of 0.05, drops every rule to median accuracy between 0.4625 and 0.625. Selecting the two informative segments out of eight raises V1 from 0.875 to 0.9125 and leaves the plug-in at 0.8875. The difference is one cell on a 40-cell draw. Frequency misspecification, including a reversed prior and a clone missing from RNA, does not move accuracy off 1.0 on the separated grid that was run. When the two clones have the same allele frequency, V1 has median accuracy 0.5 and adjusted Rand index −0.01856518817204301. An expression model that is given the simulation means has accuracy 1. That gap is the setting already occupied by dosage-based assignment.

The symmetric phasing start \(\theta = p = 1/2\) is stationary. The correlation start in package 0.1.3 leaves it. On the audit's alternating-switch simulation, correlation and a random start in \((0.05, 0.95)\) match the true orientation. This is an initialization repair inside the reconstructed EM. It is not a new clonal estimator.

No public matrix inspected here has allele depths, matched DNA and RNA cell identifiers, and clone labels that are independent of a caller. V1 was not scored on author clone calls, on CHISEL mirrored BAF, or on TreeAlign output. clonealign, TreeAlign, and cardelino were not executed. A claim of superiority over them would be false.

No new inference algorithm is proposed.

## 2. Literature review

Papers below were checked against publisher pages, PubMed, GEO or Zenodo records, or files fetched from those sources, in December 2026. A number taken from a paper is that paper's reported number. It was not recomputed here. Methods that only call copy number from RNA, or that only phase a genome, are listed as adjacent. They do not assign an independently sequenced RNA cell to a DNA clone.

The general ideas of transferring a DNA clone label, writing a Bayesian model, combining modalities, or reporting a posterior probability are published. They are not available as a novelty claim.

### 2.1 clonealign

Campbell, Steif, Laks, Zahn, Lai, McPherson, and colleagues, *Genome Biology* 20:54 (2019), DOI [10.1186/s13059-019-1645-z](https://doi.org/10.1186/s13059-019-1645-z). The article number 54 is the citation used in `STAGE2_NOVELTY_AUDIT.md` and in the reference list of the 2025 TreeAlign protocol.

clonealign assigns scRNA-seq cells to clones defined from low-coverage scDNA-seq. The clones are groups with similar copy number, obtained by cutting a phylogeny or by a dimension reduction. The observation model assumes that a gene's expression moves with its copy number, the relationship used in bulk DNA–RNA studies and in earlier single-cell assays. Inference is a variational ELBO optimized with Adam in TensorFlow. The public implementation is [kieranrcampbell/clonealign](https://github.com/kieranrcampbell/clonealign). Version 2 replaces the earlier likelihood with a multinomial likelihood and selects among restarts. The input is a cell-by-gene count matrix and a gene-by-clone copy-number matrix. Allele counts are not required. The authors describe the method as useful when the DNA coverage is too shallow for an SNV analysis.

Documented limitation. If two clones have the same copy number on the genes that are expressed, the dosage likelihood does not separate them. The model has nothing to say about a copy-number-quiet genome. A later paper from the same problem, TreeAlign, reports that in its own simulation with 60% of genes carrying dosage effects, 1,000 cells, and 500 genes, clonealign's mean assignment accuracy was 75.1% and TreeAlign's was 91.1%. Those are TreeAlign's numbers, not a number recomputed here.

clonealign was not installed and was not run. Installing it would pull TensorFlow, which this reconstruction does not use.

### 2.2 cardelino

McCarthy, Rostom, Huang, Kunz, Danecek, Bonder, Hagai, Lyu, the HipSci Consortium, Wang, Gaffney, Simons, Stegle, and Teichmann, *Nature Methods* (2020), DOI [10.1038/s41592-020-0766-3](https://doi.org/10.1038/s41592-020-0766-3). Published 16 March 2020.

cardelino assigns single-cell transcriptomes to clones of a tree inferred from bulk exome sequencing. The observations are alleles of somatic variants that are actually expressed in the cell. The likelihood is a beta-binomial that accounts for dropout and for allelic imbalance. The tree is treated as imperfect. The paper applies the model to a published cancer dataset and to 32 fibroblast lines. The Bioconductor package `cardelino` is GPL-3. The development repository is [single-cell-genetics/cardelino](https://github.com/single-cell-genetics/cardelino).

Documented limitation. A variant that is not expressed contributes no cell-to-clone information. The assignment cannot be better than the expressed sites and the supplied tree. This is allele transfer from a bulk tree, which is the same family as V1, with a beta-binomial likelihood already in print.

`cardelino` was not installed and was not run. R is present on this machine. The package is not.

### 2.3 TreeAlign

Shi, Williams, Satas, Weiner, McPherson, and Shah, *Nature Communications* 15:2482 (2024), DOI [10.1038/s41467-024-46710-0](https://doi.org/10.1038/s41467-024-46710-0). Published 20 March 2024.

TreeAlign maps independently sampled scRNA profiles onto a phylogeny inferred from scDNA. It does not require the clones to be cut before assignment. The model has a dosage term for total copy number and an allelic-imbalance term. In the simulation regime quoted above, mean accuracy was 91.1% against clonealign's 75.1%. A protocol with the same assignment problem is Shi, Zatzman, Shah, and McPherson, *Methods in Molecular Biology* 2932:137–152, first online 9 August 2025, DOI [10.1007/978-1-0716-4566-6_7](https://doi.org/10.1007/978-1-0716-4566-6_7).

The initial-submission deposit is Zenodo [10.5281/zenodo.7517412](https://doi.org/10.5281/zenodo.7517412), CC-BY-4.0. It contains `scdna_data.tar.gz` (76,243,027 bytes), `scrna_data.tar.gz` (373,993,693 bytes), and `treealign_data.tar.gz` (2,480,027 bytes). The RNA archive was not downloaded. The other two were. Their contents are inventoried in section 3. The clone identifiers in `treealign_data.tar.gz` are TreeAlign outputs. The BAF files in `scdna_data.tar.gz` are DNA frequencies without depths, and the trees are inferred. Neither file is ground truth for V1.

TreeAlign was not installed and was not run.

### 2.4 CCNMF

Bai, Duren, Wan, and Xia, *NAR Genomics and Bioinformatics* 6(1):lqae017, DOI [10.1093/nargab/lqae017](https://doi.org/10.1093/nargab/lqae017). PubMed records the issue date as 13 February 2024. Crossref records an issued date of 5 January 2024. PMID 38486887.

CCNMF factorizes a scDNA copy-number matrix and a scRNA expression matrix together. A coupling matrix links copy number to expression through their concordance. Clone structure is inferred in both modalities rather than taken as a fixed DNA label. The paper's applications are an ovarian cancer cell-line mixture, the gastric cell line NCI-N87, and a primary gastric cancer. Code is at [labxscut/CCNMF](https://github.com/labxscut/CCNMF) and [XQBai/CCNMF](https://github.com/XQBai/CCNMF), with an archive at Zenodo [10.5281/zenodo.10570125](https://doi.org/10.5281/zenodo.10570125). That archive was not downloaded. Reported ARI values were not recomputed. Cell-line mixture identity is experimental. Assignments inside one cell line, and assignments in the primary tumor, are not independent genetic ground truth.

CCNMF was not run.

### 2.5 scAlign (2025) and SCATrEx

Two different programs use the name scAlign. Johansen and Quon, *Genome Biology* (2019), DOI [10.1186/s13059-019-1766-4](https://doi.org/10.1186/s13059-019-1766-4), align scRNA-seq datasets to each other. That paper is not a DNA-to-RNA clone method.

Bai, Lau, Sathe, Grimes, Almeda-Nostine, and Ji, *NAR Genomics and Bioinformatics* 7(4):lqaf138, published online 31 October 2025, DOI [10.1093/nargab/lqaf138](https://doi.org/10.1093/nargab/lqaf138), PMID 41179709. This scAlign builds subclones from scDNA aneuploidy and arm imbalance, then projects G0/G1 epithelial scRNA cells onto those subclones by gene dosage. The repository is [XQBai/scAlign](https://github.com/XQBai/scAlign). Code is archived at Zenodo [10.5281/zenodo.15840962](https://doi.org/10.5281/zenodo.15840962). In one comparison printed in the paper, scAlign and clonealign reached ARI 0.85 and 0.86. That comparison was not rerun. The method is another dosage projection onto DNA copy-number clones.

SCATrEx (Ferreira, Kuipers, and Beerenwinkel) is a preprint, DOI [10.1101/2021.11.04.467244](https://doi.org/10.1101/2021.11.04.467244), code [cbg-ethz/SCATrEx](https://github.com/cbg-ethz/SCATrEx). It maps scRNA profiles onto a copy-number tree and adds expression changes that are not explained by the observed copy number. The implementation uses JAX, and the authors recommend a GPU. A journal version was not identified in this pass. It was not run. The reconstruction forbids JAX.

### 2.6 RNA-only and haplotype callers

These methods do not transfer a DNA clone label onto a different cell's transcriptome. They are listed so that a later claim does not rediscover them.

- XClone: Rongting Huang, Xianjie Huang, Tong, Yan, Leung, Stegle, and Yuanhua Huang, *Nature Communications* 15:6684 (2024), DOI [10.1038/s41467-024-51026-0](https://doi.org/10.1038/s41467-024-51026-0). Allele-specific copy number from scRNA-seq. This is not the diploma V1 model, and the package does not wrap it.
- Numbat: Gao and colleagues, *Nature Biotechnology* 41:417–426 (2023), DOI [10.1038/s41587-022-01468-y](https://doi.org/10.1038/s41587-022-01468-y). Haplotype-aware copy number from expression, alleles, and population phasing.
- CalicoST: Ma, Balaban, and Raphael, *Nature Methods* 21:2239–2247 (2024), DOI [10.1038/s41592-024-02438-9](https://doi.org/10.1038/s41592-024-02438-9). Haplotype-aware copy number from spatial transcriptomics.
- CHISEL: Zaccaria and Raphael, *Nature Biotechnology* 39:207–214 (2021), DOI [10.1038/s41587-020-0661-6](https://doi.org/10.1038/s41587-020-0661-6). Allele-specific copy number from single-cell DNA, including mirrored subclonal events.
- Alleloscope: Wu and colleagues, *Nature Biotechnology* 39:1259–1269 (2021), DOI [10.1038/s41587-021-00911-w](https://doi.org/10.1038/s41587-021-00911-w).
- SIGNALS, used in Funnell, O'Flanagan, Williams, and colleagues, *Nature* (2022), DOI [10.1038/s41586-022-05249-0](https://doi.org/10.1038/s41586-022-05249-0).
- SEACON: *Bioinformatics* 40(8):btae506 (2024), DOI [10.1093/bioinformatics/btae506](https://doi.org/10.1093/bioinformatics/btae506).
- CNRein: Ivanovic and El-Kebir, *Genome Biology* 26:87 (2025), DOI [10.1186/s13059-025-03553-2](https://doi.org/10.1186/s13059-025-03553-2). Input is a BAM. The paper's timing note used a machine with 96 GB of RAM.
- Clonalscope and HCDSIM, cited in the Stage 2 audit, address rare clones and haplotype-specific event benchmarks. The HCDSIM data archive at Zenodo [10.5281/zenodo.21167429](https://doi.org/10.5281/zenodo.21167429) is 155,883,664,674 bytes and was not downloaded.

### 2.7 What the diploma already reported

The unpublished manuscript `manuscript-2-110.pdf`, formal supervisor Yuanhua Huang, records a negative RNA result. On pages 93–94, figures 5.16 and 5.17, the STP-Nuclei scRNA sample remains too sparse at a scale of tens of megabases, and at 10 Mb the allelic-imbalance structure is not visible. The STP-G&T RNA sample is less sparse, and the imbalance is still not visible. The text then turns to a read-depth ratio and to InferCNV loss/gain calls. The same pages cite CaSpER as having met a similar sparsity problem. V1 in this package is the reconstruction of the BAF-transfer model that the manuscript set aside for that reason.

### 2.8 Occupied failure modes

The failures that a new V1 paper would have to own are already described.

- Sparse expressed alleles. cardelino's likelihood exists because most sites in a cell have no alternative-allele read. The diploma records the same fact for megabase BAF.
- Dosage without a distinguishing copy-number change. clonealign, TreeAlign, CCNMF, the 2025 scAlign, and SCATrEx all depend on expression moving with copy number, or they add a residual expression cluster when it does not. Identical genetics with different expression is their target, not an open gap.
- Clones that share a copy-number profile and also share an expression state are not separable by any of these likelihoods. A method that reports uncertainty in that case restates the likelihood.
- Independent sampling of the two modalities, with different clone frequencies, is the design clonealign and TreeAlign were written for. A prior on frequencies is already part of those models.
- Mirrored BAF and missing haplotype orientation are treated by CHISEL, Numbat, CalicoST, and the Stage 2 audit. V1 has no per-window phase-switch latent. The phasing EM in this package is a separate preprocessing step.

## 3. Dataset inventory

A label is recorded in one of four grades. **Experimental identity** means the experimental design named the cell, as in a known cell line or a nucleus from which both libraries were taken. **Orthogonal genetics** means a clone call from an assay that is not the matrix being scored. **Inferred DNA label** means a clone call produced by a model on the DNA. **Simulated label** means the label that drew the counts. Inferred labels are not ground truth. Simulated labels test a likelihood. They do not establish biological utility.

### 3.1 scONE-seq, GEO GSE185269

Yu, Wang, Mu, Tam, Loi, Chan, and colleagues, *Science Advances* 9(1):eabp8901, DOI [10.1126/sciadv.abp8901](https://doi.org/10.1126/sciadv.abp8901). PMID 36598983. The GEO series is public. The FTP supplementary directory was listed on 2026-12-17. Processed files and the sizes printed by that index:

| File | Index size | Downloaded |
| --- | --- | --- |
| 10x GBM UMI counts | 21M | no |
| 10x GBM annotation | 124K | no |
| Bulk WGS normalized / raw | 1.0M / 215K | no |
| Smart-seq2 HCT116 / PBMC | 4.0M / 2.7M | no |
| scONE HCT116 nuclei / whole RNA | 2.8M / 2.7M | no |
| Cell-line RNA counts | 16M | no |
| Cell-line scWGS normalized counts | 6.1M | yes, 6,350,639 bytes |
| GBM RNA counts | 15M | no |
| GBM annotation | 9.7K | yes, 9,940 bytes |
| GBM scWGS mBAF | 1.3M | yes, 1,382,177 bytes |
| GBM scWGS normalized counts | 24M | no |
| PBMC RNA counts | 7.9M | no |

The processing code at GitHub `0YuLei0/scONE-seq-data-processing` and Zenodo [10.5281/zenodo.6796059](https://doi.org/10.5281/zenodo.6796059) is a code archive of about 5.7 MB. It is not a count matrix. The paper used CHISEL for allele-specific copy number. An allele-depth matrix is not in the GEO supplementary directory.

**GBM annotation.** 1,422 rows. Columns `cellid`, `Batch`, `Neftel_type`, `Clone_type`. `Clone_type` counts: GBM clone 1, 17; GBM clone 2, 20; GBM clone 3, 432; Normal cell, 586; NA, 367. `Neftel_type` counts: AC-like 255, oligodendrocyte 233, glutamatergic 133, astrocyte 128, NPC-like 121, OPC-like 116, microglia 95, GABAergic 79, MES-like 50, NA 212. The spelling `GABAerigic` is the file's spelling.

Crosstab of the authors' fields, restricted to the pairs that occur:

| Clone_type | Neftel_type | Cells |
| --- | --- | --- |
| GBM clone 1 | Astrocyte, NA, Oligodendrocyte | 14, 2, 1 |
| GBM clone 2 | AC-like, MES-like, NA, NPC-like, OPC-like | 14, 1, 3, 1, 1 |
| GBM clone 3 | AC-like, NPC-like, OPC-like, NA, MES-like, Astrocyte, Microglia | 157, 90, 83, 71, 29, 1, 1 |
| NA | AC-like 84, oligodendrocyte 73, astrocyte 40, microglia 38, glutamatergic 32, OPC-like 32, NPC-like 30, MES-like 19, GABAergic 19 | 367 |
| Normal cell | Oligodendrocyte 159, NA 136, glutamatergic 101, astrocyte 73, GABAergic 60, microglia 56, MES-like 1 | 586 |

Same-nucleus pairing is a property of scONE-seq, so a barcode can join a DNA library and an RNA library from one nucleus. That pairing is experimental identity of the nucleus. The clone field is an inferred DNA label. Clone 3 covers several transcriptional states. Clone 1 is mostly an astrocyte state. This table is the authors' own genome-versus-transcriptome crosstab. It is not a score for V1.

**GBM mBAF.** After accounting for a leading row index that the header does not have, the matrix is 544 bins by 1,055 cells. All 1,055 cell identifiers occur in the annotation. Values run from 0 to 0.5, median 0.083333333333, with no missing entries. The fraction of exact zeros is 0.051618692500696964. No entry exceeds 0.5. The per-cell fraction of positive bins has median 0.9558823529411765, minimum 0.8455882352941176, and maximum 0.9944852941176471. Feature names begin with `chisel_`. The first data row is a 5 Mb bin. This is a mirrored BAF folded at one half, without a depth. V1's binomial likelihood needs a depth and an oriented allele count. Inventing those values would manufacture the likelihood. V1 was not run on this matrix.

**Cell-line normalized scWGS.** 5,393 bins by 212 cells. Column prefixes are NPC 137, HCT 49, and HUVEC 26. Those prefixes are experimental cell-line identity. The entries are normalized total counts, not allele counts. Three distinct lines are not subclones of one tumor. V1 was not run.

Compatibility with ClonoPhase: the public processed files do not contain the pair `(allele count, depth)` on matched cells. The 15 MB GBM RNA file and the 16 MB cell-line RNA file were left undownloaded because the matching allele-depth matrix is absent.

### 3.2 TreeAlign Zenodo 10.5281/zenodo.7517412

License CC-BY-4.0. Local byte sizes match the Stage 2 record: DNA archive 76,243,027 bytes, assignment archive 2,480,027 bytes. The RNA archive of 373,993,693 bytes was not downloaded.

`treealign_data.tar.gz` contains 109 files. They are TreeAlign outputs: clone-assignment tables, allele-assignment probabilities, and gene-type scores. The SA535 assignment header is `cell_id, clone_id`, with values such as `node_0` and 10x barcodes. These labels are inferred. V1 was not scored against them.

`scdna_data.tar.gz` contains 119 files: 56 `cnv.csv`, 35 Newick trees, and 27 `snp_baf.csv`. `SA609_snp_baf.csv` has 4,849 SNP rows and 1,824 cells (1,825 comma-separated fields, the first of which is the SNP identifier). Values lie in \([0, 1]\). There are 4,185,726 exact zeros and 4,658,850 nonzero entries, so the zero fraction is 0.4732534380393136. The first nonzero value inspected is 0.5. This is a DNA BAF matrix without a depth. Clone membership would have to be read from an inferred tree. V1 was not run.

### 3.3 Hybrid BAG-seq

Li, Alexander, Kendall, Andrews, Rose, Orjuela, and colleagues, *Genome Biology* (2025), published 27 September 2025, DOI [10.1186/s13059-025-03790-5](https://doi.org/10.1186/s13059-025-03790-5). The CSHL copy uses article number 314. The assay profiles DNA and RNA from the same nucleus. The paper reports 65,499 nuclei from five uterine-cancer patients, and it reports that one genetic clone can share or split expression states. The pairing of the two libraries is experimental. The cluster labels are computational.

Raw reads are SRA PRJNA773107 and were not downloaded. Zenodo [10.5281/zenodo.17048209](https://doi.org/10.5281/zenodo.17048209) is the `bag-pipe` code archive, 9,723,218 bytes, MIT. Zenodo [10.5281/zenodo.17051405](https://doi.org/10.5281/zenodo.17051405) is the `DNA_RNA` code archive, 16,010 bytes, MIT. Neither record contains a count matrix. A CSHL-hosted copy of the article is marked CC BY-NC-ND. The journal HTML license was not confirmed. No matrix compatible with V1 was obtained.

### 3.4 G&T-seq and Gtag&T-seq

Macaulay, Haerty, Kumar, Li, Hu, Teng, and colleagues, *Nature Methods* 12(6):519–522 (2015), published online 27 April 2015, DOI [10.1038/nmeth.3370](https://doi.org/10.1038/nmeth.3370). G&T-seq separates genomic DNA and full-length mRNA from the same cell. The paper's accession note places human data in EGA EGAS00001001204 and mouse data in ArrayExpress E-ERAD-381. ENA PRJEB9051 is the mouse 8-cell embryo study. Human reads are controlled. The mouse archive is raw sequencing. Neither an allele-depth matrix nor a clone label was downloaded.

Theunis, Vanuytven, Claes, Geurts, Rambow, Brown, and colleagues, *Nucleic Acids Research* 53(6), DOI [10.1093/nar/gkaf173](https://doi.org/10.1093/nar/gkaf173). Crossref dates the record 20 March 2025. Gtag&T-seq measures the genome and the transcriptome of the same cell without whole-genome amplification. The melanoma PDX data are EGA EGAS00001007043 / EGAD00001010096. Access is controlled. The data were not downloaded and the method was not run. A preprint of the same study is DOI [10.1101/2023.01.13.521174](https://doi.org/10.1101/2023.01.13.521174). Numerical claims that appear only in the preprint are not repeated here.

### 3.5 scTrio-seq

Hou, Guo, Cao, Li, Hu, Zhu, and colleagues, *Cell Research* 26(3):304–319 (2016), DOI [10.1038/cr.2016.23](https://doi.org/10.1038/cr.2016.23). scTrio-seq reads copy number, DNA methylation, and the transcriptome from one cell. The public SRA runs linked from GEO are individual libraries. One example, SRX1531585, is reduced-representation bisulfite sequencing of a HepG2 cell, 7.4 gigabases. That is not an allele-by-cell matrix. The 2018 colorectal scTrio-seq2 cohort is GEO GSE97693, with bulk WGS in EGA EGAS00001003242. The GEO statement describes RNA-seq and bisulfite-seq. Those archives were not downloaded. No processed AD/DP matrix with an independent clone label was identified at a size that fits this pass.

### 3.6 What was not used, and why

| Dataset | Smallest relevant public object | Why V1 was not scored |
| --- | --- | --- |
| scONE GBM mBAF | 1.4 MB, 544 by 1,055 | Mirrored BAF, no depth, CHISEL feature names, inferred clones |
| scONE cell-line scWGS | 6.1 MB, 5,393 by 212 | Total counts. Line identity is real and is not a subclone |
| TreeAlign assignments | 2.4 MB, 109 output tables | Caller output |
| TreeAlign scDNA BAF | 73 MB compressed; SA609 is 4,849 by 1,824 | BAF without depth; tree is inferred |
| TreeAlign scRNA | 373,993,693 bytes | Not downloaded. Labels would still be inferred |
| BAG-seq | Zenodo records are code | No count matrix in the records that were opened |
| Gtag&T-seq | EGA controlled | Not downloadable here |
| G&T-seq human | EGA controlled | Raw or controlled, no ready allele matrix |
| scTrio-seq | SRA libraries, multi-gigabase runs | No processed allele matrix identified |
| CCNMF archive | Zenodo 10.5281/zenodo.10570125 | Not downloaded. Primary tumor access is not a public count matrix with orthogonal labels |
| HCDSIM bench | 155,883,664,674 bytes | Not downloaded. Outside the memory cap once unpacked |

Computational requirement for the files that were parsed: peak resident memory of the experiment process is given in section 9 and is about 179 MiB. Parsing the SA609 BAF and the scONE matrices stayed inside the same machine limit. No GPU was used.

## 4. Experimental protocols

### 4.1 What was held fixed

V1, V2, and V3 updates were not changed by the experiment. `examples/v1_applied_experiment.py` imports the package and writes a JSON file. Draws use `numpy.random.SeedSequence(20261219)` split into five children. These streams are not the four generator children in SPEC §11.4. The script checks its own metric helper before the grid: accuracy 0.75 on a four-cell example, class-0 recall 0.5, class-1 precision \(2/3\), frequency \(L_1\) 0.5, and Hungarian accuracy 1 after a label swap.

Clone indices are the DNA label indices. RNA labels are used only for scoring. Supervised rules are not Hungarian-matched. Hungarian accuracy is stored only for the unsupervised dosage fits. A frequency vector is floored at \(10^{-8}\) and renormalized, so a designed frequency of \((1, 0)\) is not a hard zero.

V1 Gibbs uses 500 sweeps, not the package default of 2,000. The chain accepts every proposal, as specified. \(\theta\) starts at the prior mean. Statement 4.2 is the RNA categorical conditional. DNA counts enter only through the current \(\theta\) and the clone frequencies. A constant chain is stored as `ess_status = "constant_chain"` with a null effective sample size.

States used by the plug-in and by V1 are \((2, 0)\) and \((0, 2)\). With concentration 2 and \(\epsilon = 0.01\), the beta prior of \((2, 0)\) is \((\alpha, \beta) = (2, 1)\), mean \(2/3\). The prior of \((0, 2)\) is \((1, 1.01)\), mean \(1/1.01\).

### 4.2 Baselines that were run

All of these were written inside the experiment script. They are not package estimators.

- **Plug-in.** For each segment and each copy-number state, the beta posterior mean is computed from the DNA cells whose assigned state is that state. RNA cell probabilities are the categorical likelihood in Statement 4.2 at those means, multiplied by the supplied frequencies.
- **Nearest centroid.** The centroid of a clone is the DNA allele fraction of that clone on each segment, or \(1/2\) if the clone has no depth. RNA probabilities use the same categorical likelihood with one state per clone.
- **Pooled binomial.** Allele counts are summed across segments inside each DNA clone. Each RNA cell is scored by a single binomial likelihood at that pooled fraction.
- **Logistic regression.** `sklearn.linear_model.LogisticRegression` is fit on DNA cells. Features are per-segment allele fractions. RNA cells are predicted from the same features. DNA labels are the training labels. RNA labels are not seen.
- **V1 Gibbs.** The package sampler, 500 sweeps, scored by the posterior mode.
- **Dosage EM and product EM.** A Gaussian expression model with slope fixed at 1 and a gene intercept. Sigma is the simulation value. The product adds the plug-in BAF log score. The JSON records the sentence: "This is an oracle-scale dosage model, not clonealign and not TreeAlign."
- **Agreement filter.** The fraction of cells on which the plug-in and the dosage EM agree, and the accuracy inside that subset. It is a report of concordance. It is not an estimator.
- **Oracle expression.** Used only in the identical-genetics grid. Class means are the simulation means 0 and 2, and sigma is 0.4.

### 4.3 Baselines that were not run

R is installed. `clonealign`, `TreeAlign`, and `cardelino` are not. clonealign's published implementation depends on TensorFlow. TreeAlign's RNA inputs in the public deposit are either caller outputs or a 374 MB archive whose labels are inferred. A fair comparison would need the same allele or count matrix, the same DNA clone profiles, and labels that none of the methods produced. That matrix was not in hand. No superiority over clonealign, TreeAlign, cardelino, CCNMF, or scAlign is claimed.

### 4.4 Grids

Hypothesis A. Eight segments, 40 DNA cells, 40 RNA cells, frequencies \((1/2, 1/2)\), four seeds. Shared \(\theta \in \{0.8, 0.2\}\), and a second draw in which the second half of the segments uses \(\theta \in \{0.2, 0.8\}\). Depth and keep-probability pairs: \((30, 1, 1)\), \((30, 2, 1)\), \((30, 5, 1)\), \((30, 20, 1)\), \((30, 2, 0.25)\), \((30, 2, 0.05)\), \((2, 2, 1)\), \((30, 1, 0.25)\). A further four seeds keep two segments at the shared \(\theta\) and replace the other six with binomial noise at success probability \(1/2\), still under the state map \((2, 0)\) versus \((0, 2)\). The comparison is all eight segments against the two segments with the largest DNA clone difference.

Hypothesis B. Six segments, \(\theta \in \{0.85, 0.15\}\), 30 DNA cells, 40 RNA cells, DNA depth 30. Twelve genes. Genes 0–5 have copy number 2 in clone 0 and 1 in clone 1. Genes 6–11 have copy number 2 in both. Expression is Gaussian on the \(\log_2\) dosage with an intercept drawn from \(N(0, 0.2)\). RNA depth is 1, 5, or 20. Sigma is 0.25, 1, or 2.5. Four seeds. V1 is not in this grid. The plug-in is.

Hypothesis C. Six segments, \(\theta \in \{0.8, 0.2\}\), 80 DNA cells, 40 RNA cells, DNA depth 20, RNA depth 10, four seeds. Scenarios are matched frequencies \((0.9, 0.1)\), reversed RNA frequencies \((0.1, 0.9)\), RNA balanced at \((0.5, 0.5)\), and RNA missing the rare clone at \((1, 0)\). Frequency inputs are uniform, the DNA empirical frequency, and the RNA design frequency. Only the plug-in and V1 are scored.

Hypothesis D. Separations \(0.02\), \(0.1\), and \(0.3\) around \(1/2\), eight segments, 40 DNA and 40 RNA cells, DNA depth 30, RNA depth 10, six seeds. The identical-genetics grid uses \(\theta = 1/2\) for both clones, four segments, 20 DNA and 40 RNA cells, depth 20, and the oracle expression model above. Six seeds.

Hypothesis E. Twelve windows, true switch probabilities alternating \(0.95\) and \(0.05\), clone allele frequencies \(0.85\) and \(0.15\), 36 DNA and 36 RNA cells, DNA depth 15, RNA depth 2, 10, or 30, extra RNA window flips at rate 0 or \(0.25\), six seeds. Orientations are the symmetric EM start, the correlation start, a random start, the true switches, and a deliberately unphased vector of all \(0.95\). After orientation, counts are summed and each RNA cell gets a two-clone binomial score. The same block records the 8 by 6 reference matrix from `tests/test_phasing.py` at seed 0.

### 4.5 Metrics

Accuracy, per-class precision and recall, macro-F1, adjusted Rand index, rare-class precision and recall, frequency \(L_1\), Brier score, a five-bin expected calibration error, and the fraction of posterior maxima at least 0.99. The rare class is the present class with the smallest support. If a class is absent, it is not the rare class. Runtime is `time.perf_counter` around each fit. Process high-water mark is `ru_maxrss`. Python allocations use `tracemalloc`.

Stored summaries are medians across seeds. Each metric is medianed separately. A median accuracy and a median macro-F1 on the same row need not come from the same seed. Macro-F1 is omitted from a seed when a class has precision and recall summing to zero, which is what a global label swap produces. The median of the remaining F1 values can then look perfect while the median accuracy does not. Accuracy is the number reported for those rows.

## 5. Baseline performance

The tables in this section are medians. Full grids are `figures/depth_medians.csv`, `figures/sparsity_medians.csv`, `figures/selection_medians.csv`, `figures/joint_medians.csv`, `figures/separation_medians.csv`, and `figures/phasing_medians.csv`.

Shared \(\theta\), DNA depth 30, keep probability 1, four seeds, 40 RNA cells:

| RNA depth | Plug-in | Centroid | Pooled | Logistic | V1 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.9750 | 0.9750 | 0.9875 | 0.9875 | 0.9625 |
| 2 | 1 | 1 | 0.9875 | 0.9875 | 1 |
| 5 | 1 | 1 | 1 | 1 | 1 |
| 20 | 1 | 1 | 1 | 1 | 1 |

At depth 1 the macro-F1 values are 0.973906639315385 for the plug-in and the centroid, 0.9864773495605139 for the pooled binomial and logistic regression, and 0.9614146929189098 for V1. Adjusted Rand indices are 0.8998537075118013, 0.9498714652956298, and 0.8523971164400654 in that same grouping. Brier scores are about 0.0436 for the plug-in, the centroid, and V1, 0.041631172540225185 for the pooled binomial, and 0.13822495651768035 for logistic regression. Logistic regression is slightly more accurate here and substantially worse calibrated.

At depth 20, accuracy, macro-F1, adjusted Rand index, and rare-class recall are 1 for all five rules. Brier scores for the plug-in, centroid, and pooled binomial are on the order of \(10^{-93}\). V1's Brier score is 0. Logistic regression's Brier score is 0.018416152464709793 and its expected calibration error is 0.09288080047233205. The classifier is certain in its hard label and less extreme in its probability.

Opposite halves, DNA depth 30, RNA depth 20: plug-in accuracy 1, V1 accuracy 1, pooled binomial accuracy 0.5125 and macro-F1 0.5123514696685428. The pooled fraction cancels a clone difference that reverses across the genome. Per-segment models do not.

![Median accuracy against RNA allele depth](figures/accuracy_by_depth.png)

These comparisons use the same allele counts. The plug-in and V1 also receive the true segment-to-state map. Logistic regression does not. On the shared-depth-1 row, the classifier still matches or exceeds V1.

## 6. Empirically identified failure modes

### 6.1 Stationary phasing start

On the 8 by 6 count matrix in `tests/test_phasing.py`, seed 0:

| Start | Iterations | Final observed-data log-likelihood |
| --- | --- | --- |
| Symmetric, \(\theta = p = 1/2\) | 1 | −280.0314609462179 |
| Correlation | 4 | −262.9935101941682 |

The correlation path starts at −270.96146311212294. Relative increases are 0.028504155924765844, 0.0009126542306808307, 1.556343195664888e-05, and 3.299008295023878e-07. The stop tolerance is \(10^{-6}\) on the relative increase of the closed-form observed-data log-likelihood, with denominator \(\max(1, |\ell|)\).

The symmetric parameter is stationary on every count matrix. Every logit is zero, the printed switch update does not move, and the haplotype update returns \(1/2\). Package 0.1.2 used that start. Package 0.1.3 keeps it as `init="symmetric"` and uses `init="correlation"` by default. `examples/measure_stage1.py` and `examples/stage2_pilot.py` still pass `init="symmetric"`. Those archived JSON files were not regenerated.

On the twelve-window simulation at RNA depth 10 and no extra flip, six seeds, median accuracy is 0.4722222222222222 for the symmetric start and for the deliberately unphased orientation. Correlation, random, and the true switches have median accuracy 1, macro-F1 1, and the same Brier score 3.0927643682996803e-96. Median final log-likelihood is −4491.593730028446 for the symmetric EM and −2742.424935149562 for correlation and random. Both of those fits stop at a median of 2 iterations.

At RNA depth 30 and an extra flip rate of 0.25, the six symmetric-start accuracies are 0, 1, 0, 1, 0.5833333333333334, and 0. The median is 0.2916666666666667. Accuracy 0 is a global haplotype flip: every cell is assigned to the other clone, and both classes then have precision 0 and recall 0, so macro-F1 is undefined. The median of the three defined macro-F1 values is 1 and must not be read as success. Correlation and random have accuracy 1 on all six seeds at every depth and flip rate in the grid. The figure uses the depth-10, no-flip slice, where the median is not affected by this undefined-F1 issue.

![Phasing initialization at RNA depth 10](figures/phasing_initialization.png)

During the experiment the unclipped switch update emitted 28 `RuntimeWarning: overflow encountered in exp` messages at `phasing.py` line 91. The process exited 0. A large positive logit saturates the logistic update at the clip \(10^{-12}\). The warning is a numerical report of that saturation. The update was not rewritten.

### 6.2 Sparse allelic observations

DNA depth 30. Median accuracy:

| Signal | RNA depth | Keep | Plug-in | Pooled | Logistic | V1 |
| --- | --- | --- | --- | --- | --- | --- |
| Shared | 1 | 0.25 | 0.7875 | 0.7625 | 0.7625 | 0.8000 |
| Shared | 2 | 0.25 | 0.8250 | 0.8125 | 0.8250 | 0.8125 |
| Shared | 2 | 0.05 | 0.6000 | 0.5875 | 0.5875 | 0.5625 |
| Opposite | 1 | 0.25 | 0.8250 | 0.4875 | 0.8375 | 0.8500 |
| Opposite | 2 | 0.25 | 0.8875 | 0.5625 | 0.8250 | 0.8625 |
| Opposite | 2 | 0.05 | 0.6125 | 0.4625 | 0.6250 | 0.5875 |

At keep probability 0.05, adjusted Rand indices are below 0.04 for every rule. Rare-class recall for the shared, depth-2, keep-0.05 plug-in is 0.8197368421052631, while accuracy is 0.6000 and macro-F1 is 0.5250. The rare class can be recovered while the other class is not. No rule reconstructs the clones.

Informative-segment selection, DNA depth 30, RNA depth 2, four seeds:

| Segments | Plug-in | Centroid | Pooled | Logistic | V1 |
| --- | --- | --- | --- | --- | --- |
| All 8 | 0.8875 | 0.8875 | 0.6875 | 0.8875 | 0.8750 |
| Top 2 | 0.8875 | 0.8875 | 0.8875 | 0.9000 | 0.9125 |

Dropping the six balanced segments repairs the pooled binomial, from 0.6875 to 0.8875. It changes V1 by 0.0375, which is 1.5 cells on a 40-cell median, and it does not change the plug-in. The top-2 V1 macro-F1 is 0.9118939235218305, adjusted Rand index 0.6781023786312277, rare precision 0.9166666666666666, rare recall 0.9222222222222223, frequency \(L_1\) 0.05, Brier score 0.13371109375. The plug-in on the same two segments has macro-F1 0.8859955536336908 and adjusted Rand index 0.5911096731624099. The noise segments were still given states \((2, 0)\) and \((0, 2)\). Their true success probability was \(1/2\), and the DNA depth of 30 pulls the posterior mean toward the data. The prior is not a flat null, and it is also not the source of the gap.

### 6.3 Joint BAF and expression

Median accuracy. Dosage and product fits use the simulation sigma and a slope fixed at 1. Hungarian accuracy equals the unpermuted accuracy on every stored dosage and product row, so the label alignment is not hiding a swap.

| RNA depth | Sigma | Plug-in | Dosage EM | Product EM |
| --- | --- | --- | --- | --- |
| 1 | 0.25 | 0.9625 | 1 | 1 |
| 1 | 1 | 1 | 0.9250 | 0.9875 |
| 1 | 2.5 | 0.9625 | 0.7375 | 1 |
| 5 | 0.25 | 1 | 1 | 1 |
| 5 | 1 | 1 | 0.8875 | 1 |
| 5 | 2.5 | 1 | 0.6750 | 1 |
| 20 | 0.25 | 1 | 1 | 1 |
| 20 | 1 | 1 | 0.8875 | 1 |
| 20 | 2.5 | 1 | 0.6375 | 1 |

At RNA depth 5 and sigma 1, the dosage adjusted Rand index is 0.5912944219370495 and the macro-F1 is 0.8844246031746033. The product and the plug-in are at 1. Expression alone is worse than alleles once the Gaussian noise is comparable to the \(\log_2(1/2)\) dosage step. The product reaches accuracy 1 because it is given both the allele score and the simulation noise scale. Where the plug-in is already at 1, the product cannot improve accuracy. Where the plug-in is at 0.9625 and sigma is 0.25, the dosage model is perfect on its own. The product does not demonstrate a gap that clonealign and TreeAlign left open. It demonstrates an oracle combination on data drawn from the combination.

The agreement filter, which is not a method, has median accuracy 1 on the cells where the plug-in and the dosage EM agree. Median coverage falls as sigma grows: 0.9625, 0.925, and 0.7125 at RNA depth 1 for sigma 0.25, 1, and 2.5. At depth 20 and sigma 2.5 the median coverage is 0.6375. Concordance selects the easy cells. It does not assign the rest.

![Expression noise at RNA allele depth 1](figures/joint_depth1.png)

### 6.4 Different clone proportions

Every scenario and every frequency source, four seeds, plug-in and V1: median accuracy 1, rare-class precision 1, rare-class recall 1, frequency \(L_1\) 0. The grid has DNA depth 20, RNA depth 10, and \(\theta\) separated by 0.6. The likelihood dominates the prior, including a reversed prior and the clipped \((1, 0)\) prior.

On `rna_missing_rare` the RNA draw contains only clone 0. The metric's rare class is then the only present class. Rare recall of 1 means that class was recovered. It does not mean a clone absent from the RNA was discovered. Frequency \(L_1\) of 0 means the fit did not place RNA cells into the missing clone. That is the allele likelihood rejecting a clone for which no RNA cell has the matching BAF. A harder, weakly separated grid was not run after this result.

### 6.5 Conflicting genetic and transcriptional evidence

Allele-frequency separation from \(1/2\), six seeds, DNA depth 30, RNA depth 10:

| Separation | Plug-in accuracy | V1 accuracy | Logistic accuracy | Plug-in ARI |
| --- | --- | --- | --- | --- |
| 0.02 | 0.55 | 0.575 | 0.575 | −0.013420169725675942 |
| 0.1 | 0.975 | 0.975 | 0.95 | 0.899996055071206 |
| 0.3 | 1 | 1 | 1 | 1 |

Macro-F1 at separation 0.02 is 0.549718574108818 for the plug-in, 0.574498746867168 for V1, and 0.5513392857142858 for logistic regression. Brier scores are all near 0.49. The clones are not identified. At separation 0.1, V1 and the plug-in match. Logistic regression is slightly worse. At separation 0.3 everyone is perfect, and logistic regression remains the least sharp probability (Brier 0.025726808280399013 against a plug-in Brier of \(4.96 \times 10^{-40}\)).

![Accuracy against allele-frequency separation](figures/separation.png)

Identical genetics, \(\theta = 1/2\) in both clones, six seeds. Stored medians: plug-in accuracy 0.575 and adjusted Rand index 0; V1 accuracy 0.5 and adjusted Rand index −0.01856518817204301; oracle expression accuracy 1 and adjusted Rand index 1. V1 has no expression term, so identical allele frequencies leave it at chance. The oracle expression model is given the class means. It is not an estimator that could be applied to a tumor.

### 6.6 Gibbs concentration

Across the 64 hypothesis-A V1 runs, 54 chains are `constant_chain` and 10 are `computed`. On the computed chains the effective sample size has minimum 144.31749849669274, median 236.82048376750242, and maximum 313.56850971562005. A constant chain is a sampler that has locked onto one labeling. The effective sample size is then undefined. The package reports that status instead of treating the chain length as evidence of mixing. Median V1 wall time on those 64 runs is 1.718564991500898 seconds, and the maximum is 1.7678158290000283 seconds, at 500 sweeps.

## 7. Proposed methodological improvements

No new estimator is justified.

The correlation initialization is already the reference start in version 0.1.3. It orients windows by covariance with an anchor and sets haplotype proportions to the M-step at that orientation. Section 8 records the formula because the task required the stationary start to be fixed and checked. The fix is an engineering correction of a fixed point. A global flip of \((\theta, p)\) leaves the likelihood unchanged, so the anchor only selects one of the two representatives. Publishing that selection as a clonal method would restate EM initialization.

Informative-segment selection is a filter on the DNA clone difference. On this grid it repairs pooling and moves V1 by about one cell relative to the plug-in. A paper about SNP selection would need a gain on independently labeled cells and a comparison with the variant filters cardelino and TreeAlign already use.

The product of a BAF score and a dosage score improves accuracy only in the oracle simulation, and only relative to whichever single source is weak. clonealign, TreeAlign, CCNMF, and the 2025 scAlign already combine copy number with expression. An agreement filter that abstains when the sources disagree raises accuracy on the retained cells by discarding the cells where the sources conflict. Coverage falls to 0.6375 in the noisiest high-depth cell of the grid. Abstention is not an assignment.

Nothing in the measured grids identifies a failure that is both real and unoccupied.

## 8. Mathematical formulation and implementation

This section records the objects that were already in the package or in the experiment script. It does not define a new objective.

### 8.1 V1 assignment

For RNA cell \(j\), clone \(k\), and segment \(i\), with allele count \(A_{ij}\), depth \(D_{ij}\), and clone frequency \(f_k\), the plug-in uses

\[
p(z_j = k \mid A_j, D_j)
\propto
f_k \prod_i \mathrm{Binomial}(A_{ij}; D_{ij}, \hat\theta_{i, t(i, k)}).
\]

\(\hat\theta_{i, t}\) is the beta posterior mean from DNA cells assigned to state \(t\) on segment \(i\). The state map \(t(i, k)\) is the simulation's copy-number state. V1 Gibbs targets the joint posterior of labels, frequencies, and \(\theta\) under the same binomial likelihood and the beta prior in section 4.1. The RNA conditional is Statement 4.2 of `SPEC.md`. DNA counts do not enter that conditional. They enter the full conditional of \(\theta\).

The experiment's pooled binomial replaces the product over segments with one binomial on the summed counts. That model is misspecified when \(\theta_{i, k}\) changes sign across \(i\) relative to \(1/2\). Section 6.2 is that misspecification, measured.

### 8.2 Phasing EM and the correlation start

Windows are indexed by \(w\) and cells by \(c\). Counts of the two alleles are \(a_{wc}\) and \(b_{wc}\), with depth \(d_{wc} = a_{wc} + b_{wc}\) and difference \(\delta_{wc} = a_{wc} - b_{wc}\). A switch probability \(p_w\) near 1 keeps the window's allele orientation. A value near 0 flips it. Cell haplotype proportions are \(\theta_c\).

The point \(\theta_c = p_w = 1/2\) is stationary: the coefficient of every count in the switch logit is \(\log \theta_c - \log(1 - \theta_c) = 0\), so the printed Bernoulli update returns \(p_w\), and the M-step for \(\theta_c\) then returns \(1/2\).

The correlation start chooses the anchor window

\[
w^\star = \arg\max_w \sum_c |\delta_{wc}|,
\]

with the smallest index winning a tie. Window \(w\) stays aligned with the anchor when \(\sum_c \delta_{wc}\delta_{w^\star c} \ge 0\), and it is flipped otherwise. The shared weight is

\[
\omega = \frac12 + \frac12 \frac{\sum_{w,c} |\delta_{wc}|}{\sum_{w,c} d_{wc}}
\]

when the total depth is positive, and \(\omega = 1/2\) otherwise. Any nonzero difference gives \(\omega > 1/2\). Aligned windows start at \(p_w = \omega\). Flipped windows start at \(p_w = 1 - \omega\). Then \(\theta\) is the M-step at those responsibilities: the maternal count is \(p_w a_{wc} + (1 - p_w) b_{wc}\), summed over windows and divided by the cell depth. Values are clipped to \([10^{-12}, 1 - 10^{-12}]\).

`init="random"` draws each coordinate from \(\mathrm{Uniform}(0.05, 0.95)\) with `numpy.random.Generator(seed)`. If every coordinate lies within \(10^{-8}\) of \(1/2\), the first switch coordinate is set to 0.9. Passing `initial_theta` or `initial_switch` overrides the named start and is recorded as `supplied`.

The observed-data log-likelihood is unchanged by the global map \((\theta, p) \mapsto (1 - \theta, 1 - p)\). The anchor picks one representative. It does not identify a parental haplotype in a biological sample.

The unclipped EM raises if the complete-data surrogate \(Q\) or the observed-data \(\ell\) decreases by more than \(10^{-8}\). The historical clipped option `phasing_em_clipped` uses the bound \(C = 100\) and records decreases. The experiment called the unclipped EM.

### 8.3 Dosage product used only as a control

For gene \(g\), cell \(j\), and clone \(k\), with copy number \(c_{gk}\) and known sigma \(\sigma\),

\[
\mu_{gk} = \alpha_g + \log_2(\max(c_{gk}, 0.5) / 2),
\]

and the expression score is a Gaussian log-density summed over genes. The intercept \(\alpha_g\) is refit for 25 iterations at slope 1. The product adds the plug-in BAF log probability before the softmax. Sigma is not estimated. This control is not in `src/clonophase`.

## 9. Actual experimental results

One process produced the JSON. Wall time was 253.3094654359993 seconds. `ru_maxrss` was 183,508 KiB, about 179 MiB. `tracemalloc` peak was 2,157,744 bytes. The machine's `MemTotal` at the Stage 2 audit was about 15.4 GiB. The 6 GiB process cap was not approached. No GPU memory was allocated by this run.

Package version in the file is 0.1.3. Specification version is 0.1.2. Seed sequence is 20261219. `spec_streams` is false. Sweep count is 500.

`python -m pytest -q`, run from `the repository root` after the phasing change and after adding the figure script, exited 0. The figure script does not import into the tests. A targeted run of `tests/test_phasing.py`, `tests/test_package.py`, and `tests/test_example.py` also exited 0. Those tests cover the symmetric fixed point, the correlation start on the informative 8 by 6 matrix, the balanced matrix that remains at weight \(1/2\), and the reproducible random start.

The Stage 1 and Stage 2 JSON files were not overwritten. `dist/` still contains the 0.1.2 wheel and sdist built earlier on 2026-12-17. They do not contain version 0.1.3. They were not rebuilt.

Hypothesis-level results are the medians in sections 5 and 6. Repeating every cell of the CSV files here would only duplicate `figures/*.csv`. The result that decides the audit is the pattern: V1 tracks the per-segment plug-in, loses slightly to pooling and to logistic regression when segments agree, matches them when the signal is strong, and falls to chance when allele frequencies do not differ. The oracle expression term succeeds where alleles are identical. That success uses the simulation means.

## 10. Biological interpretation

The scONE annotation is the one biological table that was computed in this pass. Under the authors' labels, GBM clone 3 (432 cells) is spread across AC-like, NPC-like, OPC-like, MES-like, and unlabeled states. GBM clone 1 (17 cells) is mostly called astrocyte. A nucleus-matched technology can therefore show one inferred genotype sitting in several transcriptional states, and a transcriptional state sitting in more than one genotype column. BAG-seq reports the same biological fact for uterine cancer: a genetic clone can share or split an expression state. The diploma records the practical consequence for BAF. At 10 Mb the RNA allelic imbalance of the STP samples is not visible, including in the less sparse G&T RNA.

Those observations explain the synthetic grids without adding a method. Alleles assign a cell only when the clones differ in allele frequency and the RNA library observes those sites. Expression assigns a cell only when the clones differ in expression. The two signals can disagree, and both published assays and the scONE crosstab already show that disagreement. A model that multiplies the two likelihoods is appropriate when both are measured and both are informative. It is also the model class of TreeAlign. A model that trusts one of them when they conflict has to say which assay is the clone definition. V1's definition is the DNA allele frequency. On that definition, identical genetics are not a classification error. They are a flat likelihood.

The cell-line prefixes in the scONE scWGS file are experimental identities of HCT116, HUVEC, and NPC cultures. They answer a different question, whether three lines can be told apart. They do not provide subclonal allele counts.

## 11. Ablation and robustness

The grids are the ablations. Each one removes or corrupts one piece of information.

- Depth. Shared informative \(\theta\) is recovered by every per-segment rule once RNA depth reaches 2, and by all five rules at depth 5 and 20. Depth 1 leaves a few errors. V1 is not the best of them.
- Missing sites. Keep probability 0.25 leaves median accuracy around 0.8. Keep probability 0.05 leaves it around 0.6 or lower. Selection of two segments repairs pooling and does not create a V1-specific gain.
- Sign reversals across segments. Pooling falls to median accuracy near 0.5 at every depth. Per-segment rules do not. This ablation rejects pooling. It supports the likelihood V1 already uses.
- Frequency shift. Matched, reversed, balanced, and missing-clone RNA compositions are all assigned perfectly at the separated \(\theta\) of this grid. The prior is not the operative part of the estimator.
- Separation. A gap of 0.04 between the two allele frequencies is chance. A gap of 0.2 is enough for median accuracy 0.975. A gap of 0.6 is perfect.
- Haplotype orientation. A wrong global orientation swaps every clone label and produces accuracy 0. The symmetric start does this on three of six seeds in the hardest flip cell of hypothesis E. Correlation does not, on this simulation.
- Expression noise. Dosage-only accuracy falls from 1 to about 0.64–0.74 as sigma goes from 0.25 to 2.5. Alleles at depth 5 and above stay at 1. The product stays at 1 by using the alleles.
- Seeds. Four seeds on the depth grid and six on the separation and phasing grids. The medians are stable enough to see chance, a partial recovery, and a perfect recovery. They are not a confidence interval for a tumor.

Downsampling in hypothesis A is the keep-probability mask, applied independently to every segment of every RNA cell. Modality imbalance is hypothesis C. Both were run. Neither produced a V1 advantage.

## 12. Negative results and unresolved limitations

Negative results, stated at the same level of detail as the accuracies above:

- V1 does not improve accuracy, macro-F1, or adjusted Rand index over the plug-in on the shared-\(\theta\) depth sweep.
- V1 does not improve calibration over the plug-in in a way that changes a decision. At depth 20 both are effectively certain. Logistic regression is the poorly calibrated rule despite perfect hard labels.
- Frequency errors do not hurt, so there is no measured defect for a better frequency model to repair.
- Identical genetics defeat V1 and are solved by an oracle that a user cannot have.
- Real matrices that fit the download limit do not have depths and independent clone labels together.
- clonealign, TreeAlign, and cardelino were not run.
- The 28 exponential overflows were not patched.
- Gibbs often returns a constant chain. That is reported. It is not evidence that 500 sweeps have mixed.
- `dist/` is still version 0.1.2.
- The Stage 2 NO-GO for mirrored copy-number splits, rare-clone detection, and whole-genome duplication is untouched. This audit does not weaken it.

Unresolved, and not solved by another synthetic grid:

- A public allele-depth matrix with experimental or orthogonal clone labels, small enough for a 6 GiB CPU process, was not found in the files that were opened.
- Gtag&T-seq and the human G&T-seq reads need EGA approval.
- BAG-seq's processed matrices, if they exist outside the two code archives, were not located.
- Whether a non-oracle dosage model beats TreeAlign on a labeled cohort is a question for those authors' data. It is not a question this V1 reconstruction can answer without those labels.
- The correlation start selects one global flip. On a real sample the parental label is still arbitrary. Accuracy against a clone index is only defined after that choice. The simulation's clone 0 was the high-\(\theta\) clone, and the correlation start matched it. That match is a property of this draw and of the anchor rule.

## 13. Originality

| Idea | Status |
| --- | --- |
| Assign RNA cells to DNA clones by BAF | Diploma V1, and cardelino for expressed variants |
| Assign RNA cells to DNA clones by dosage | clonealign, TreeAlign, CCNMF, scAlign (2025), SCATrEx |
| Beta-binomial or binomial allele likelihood | cardelino, TreeAlign, V1 |
| Uncertainty from a posterior | All of the Bayesian methods above |
| Segment-specific rather than pooled allele frequency | Required by the opposite-half ablation. Already the V1 likelihood |
| Drop uninformative segments | Standard filtering. Against the plug-in on the same two segments, the median gain is one cell in 40 |
| Multiply BAF and expression scores | Occupied by TreeAlign's joint model. The experiment used an oracle sigma |
| Different clone frequencies in DNA and RNA | The design clonealign and TreeAlign are written for. No defect appeared on the separated grid |
| EM initialization off a stationary point | Engineering repair in version 0.1.3. Verified. Not a clonal result |
| Score one caller against another caller's labels | Declined. Those labels are not ground truth |

A combination of the plug-in and the dosage EM is an engineering assembly of two existing scores. The script keeps it outside `src/clonophase` for that reason. It is not offered as a contribution.

## 14. Recommendations

Stop the search for a new V1 estimator on simulations drawn from the V1 likelihood. Further synthetic sweeps will reproduce sections 5 and 6.

Keep version 0.1.3 as the reconstruction. Use `init="correlation"` for new phasing runs. Keep `init="symmetric"` available and labeled. Do not regenerate `stage1_measurements.json` or `stage2_pilot_results.json`.

A later project would start from data, not from a new formula. The minimum dataset is a processed allele-count matrix with depths, DNA and RNA identifiers that refer to the same cells or to an explicitly unpaired design, and clone labels from the experimental design or from an assay that is not the model under test. Gtag&T-seq under an EGA agreement, or a BAG-seq count matrix if one is released, are the candidates identified here. Until one of those is in hand, do not write a manuscript and do not add an estimator.

Do not install TensorFlow or JAX in this tree in order to wrap clonealign, TreeAlign, or SCATrEx. A comparison that cannot be run under the CPU and memory rules of the reconstruction is not evidence.

Leave the XClone repository unchanged.

## 15. Verdict

**NO-GO.**

The Stage 2 NO-GO stands for the evaluated V2 and V3 configurations. This audit adds a NO-GO for a new DNA-to-RNA method built on V1. The correlation phasing start is a verified correction of a stationary point and remains part of the reconstruction. It is not a reason to continue toward a paper.

A conditional go would require, on one public matrix with independent labels, a gain in accuracy, macro-F1, and calibration over the per-segment plug-in and over a published assigner fit to the same inputs. The present evidence goes the other way on the simulation, and the public files that were small enough to read do not carry those labels.
