<div align="center">

# GINC

**Refining uncertain imputed alleles by blending a haplotype-copying decode**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)
![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-ee4c2c.svg)
![CPU or CUDA](https://img.shields.io/badge/runs%20on-CPU%20%7C%20CUDA-555.svg)

Code for *GINC: refining uncertain imputed alleles by blending a haplotype-copying decode*<br>
Van Nhan Ta, Kim Khoa Nguyen and Thi Hong Minh Nguyen.  Manuscript in preparation for *Bioinformatics*.

</div>

---

GINC runs **after** classical phasing and imputation. For each target haplotype it selects donor haplotypes from the reference panel, decodes the expected copied allele under a Li-Stephens copying model whose emission scores the typed chip alleles, and blends that allele into the tool-imputed callset on the cells the tool reports as uncertain. Typed chip genotypes and all other cells are left unchanged.

GINC reads only the chip, the panel and standard VCF fields, so it works on callsets from **Beagle 5.5**, **IMPUTE5** and **Minimac4** without change.

<p align="center">
  <img src="assets/ginc_overview.png" width="100%" alt="GINC pipeline: (a) donor selection from the reference panel, (b) optional masked language model, (c) Li-Stephens decode over the donors, (d) softblend of the decoded allele into the tool-imputed callset on the refine set Q.">
  <br>
  <sub><b>The GINC pipeline</b> for one target haplotype. (a) Donors are chosen by agreement with the chip, plus carriers of rare alleles. (b) An optional masked language model, off by default. (c) Forward-backward over the donors gives the Prefer-DS allele. (d) Softblend mixes it into the tool-imputed callset on the refine set <i>Q</i> only.</sub>
</p>

## Highlights

- Rare-variant accuracy (site-mean dosage R² against whole-genome sequencing truth) **increased in 31 of 36 callsets**, from four genomic windows and nine phasing and imputation pairs.
- In the three callsets with the lowest baseline, it rose by an absolute **5.4 to 6.3 percentage points** for rare variants (MAF ≤ 1%) and **6.7 to 7.2 points** for ultra-rare variants (MAF ≤ 0.1%).
- Elsewhere the change was small: at most **+0.8** and at worst **−0.2** points.
- The decode depends only on the chip and the panel, so it is computed **once per experiment** and reused for every imputer and phaser.

## Contents

- [Installation](#installation)
- [Quick check on CPU](#quick-check-on-cpu)
- [Running GINC on your callset](#running-ginc-on-your-callset)
- [Reproducing the paper](#reproducing-the-paper)
- [Results at a glance](#results-at-a-glance)
- [Optional masked language model](#optional-masked-language-model)
- [Repository layout](#repository-layout)
- [Citation](#citation)

## Installation

Requirements: Linux, Python 3.10 and [bcftools](https://samtools.github.io/bcftools/) 1.16 or later on `PATH`. A CUDA GPU is optional; the paper runs used one NVIDIA H100.

```bash
git clone https://github.com/nhanta/GINC.git && cd GINC
python3 -m venv ginc_env && source ginc_env/bin/activate
pip install -r requirements.txt          # use a CUDA build of PyTorch for GPU runs
```

For GPU runs, build the CUDA forward-backward kernel that the paper runs used. Without it, GINC falls back to a PyTorch implementation.

```bash
cd src/hmm_cuda && python setup.py build_ext --inplace && cd ../..
```

## Quick check on CPU

> [!TIP]
> About **10 minutes** and **3 GB** of memory on 4 CPU cores. No GPU and no downloads are needed.

`examples/expB_mini` is a 400 kb slice of Experiment B (chr7:101,548,413–101,948,412): 100 HGDP target samples, the full 1000 Genomes panel, the Beagle 5.5/Beagle callset and WGS truth. It runs the whole method on CPU and scores GINC and the Beagle baseline against the truth:

```bash
bash examples/expB_mini/run_example.sh
```

Expected output (`examples/expB_mini/out/summary.txt`), identical on every run:

```text
bin                         sites  baseline R2 %  GINC R2 %  delta R2 (pp)
rare (MAF <= 1%)              781          25.12      32.24         +7.120
all scored sites             1836          55.20      59.08         +3.878
```

The VCF body of `out/data/ginc/HGDP_chr7_mini.imputed.imputed.vcf.gz` has md5 `309270240e3693d35dc3bf3ab7934d77` (`zcat … | grep -v '^#' | md5sum`). With only 100 samples no site falls in the ultra-rare bin. `examples/expB_mini/make_data.sh` records how the slice was cut.

## Running GINC on your callset

`src/run_ginc.sh` refines one callset with the settings of the paper (`src/ginc_core_settings.env`, no MLM):

```bash
CHIP=target_chip.vcf.gz          # target on the panel sites, untyped loci missing
PANEL=reference_panel.vcf.gz     # phased reference haplotypes on the same sites
TOOL_VCF=tool_imputed.vcf.gz     # callset of Beagle, IMPUTE5 or Minimac4 (with DS/AP/HDS/GP)
MAP=genetic_map.txt              # chr, position, cM, rate on the panel sites
IMPUTER=beagle PHASER=beagle OUT=out/ \
bash src/run_ginc.sh
```

| Variable | Meaning | Default |
|---|---|---|
| `IMPUTER` | `beagle`, `impute` or `minimac` | required |
| `PHASER` | `beagle`, `eagle` or `shapeit` | required |
| `CHUNK` | panel sites per genomic chunk | `20000` |
| `SAVE_DECODE=1` | keep the donor sets and decoded alleles for reuse | off |
| `DECODE_FROM=<dir>` | reuse the decode of an earlier run | off |

The result is `OUT/data/ginc/<name>.imputed.vcf.gz`. GINC uses all visible GPUs; set `CUDA_VISIBLE_DEVICES=""` and `GINC_NUM_GPUS=0` to run on CPU.

As in the paper, decode once on the Beagle-phased callset and reuse it for the other imputer and phaser pairs:

```bash
SAVE_DECODE=1 IMPUTER=beagle PHASER=beagle OUT=runs/beagle_beagle ... bash src/run_ginc.sh
DECODE_FROM=runs/beagle_beagle IMPUTER=impute PHASER=eagle OUT=runs/impute_eagle ... bash src/run_ginc.sh
```

## Reproducing the paper

All experiments use the 1000 Genomes Project Phase 3 panel and the Illumina Omni2.5-8 site list (GRCh38).

| Experiment | Target | Window (GRCh38) | `CHUNK` | Access |
|:---:|---|---|---:|---|
| **A** | 1KGP Phase 3, half of the samples (the other half is the panel) | chr6:25,726,062–27,873,511 | 26000 | public |
| **B** | gnomAD v3.1.2 HGDP+1KG, 1KGP samples removed | chr7:101,548,413–105,629,677 | 20000 | public |
| **C** | GenomeAsia 100K pilot | chr19:240,677–1,432,169 | 25000 | [controlled](https://genomeasia100k.org) |
| **D** | GenomeAsia 100K pilot | chr20:53,567,150–54,378,720 | 20000 | controlled |

1. **Preprocessing.** `src/preprocessing/README.md` gives the commands that extract each window, keep the Omni2.5-8 sites as the typed chip, align the chip to the panel sites (untyped sites set to missing) and interpolate the genetic map. Quality control is described in Supplementary Section S3.
2. **Classical phasing and imputation.** `src/other_tools/` runs Beagle 5.5, Eagle 2.4.1 and SHAPEIT5 v5.1.1 for phasing and Beagle 5.5, IMPUTE5 v1.2.0 and Minimac4 v1.6 for imputation, giving nine callsets per experiment. The tool binaries are not distributed; its README lists the versions and download links.
3. **GINC.** For each experiment, run `src/run_ginc.sh` with `SAVE_DECODE=1` on the Beagle 5.5/Beagle callset, then with `DECODE_FROM` on the other eight callsets, using `CHUNK` from the table.
4. **Scoring.** Score each GINC callset and its baseline against the unmasked WGS callset of the window, then take the site-mean change of dosage R² by WGS MAF bin:

```bash
export GINC_BENCH_DEVICE=numpy GINC_BENCH_METRIC_BASIS=dosage GINC_EVAL_BP_WINDOWS=chr7:101548413-105629677
(cd src && bash evaluation.sh -wgs_vcf wgs.vcf.gz -ginc_vcf ../out/data/ginc/NAME.imputed.vcf.gz)
(cd src && bash evaluation.sh -wgs_vcf wgs.vcf.gz -ginc_vcf ../baseline/NAME.vcf.gz)
python3 examples/expB_mini/summarize.py baseline/NAME.vcf.gz_per_variant_results.txt \
    out/data/ginc/NAME.imputed.vcf.gz_per_variant_results.txt
```

The softblend weight of each callset follows from the chip, the panel and the tool VCF (Supplementary Algorithm S1); the values applied in the paper are in Supplementary Table S7.

<details>
<summary><b>Verification of this repository against the paper</b> (click to expand)</summary>
<br>

We reran `src/run_ginc.sh` from this repository on the full inputs of the paper (one NVIDIA H100) and compared the output with the callsets behind the paper tables:

| Experiment, imputer/phaser | Result |
|---|---|
| A, Beagle 5.5/Beagle | VCF body identical to the paper callset |
| B, Beagle 5.5/Beagle | VCF bytes differ (GPU nondeterminism across the three chunks); rare / ultra-rare / all-site ΔR² +6.331 / +7.236 / +4.832 pp, as in the paper |
| C, IMPUTE5/Beagle | ΔR² +0.755 / +1.510 / +0.345 pp against +0.754 / +1.495 / +0.345 in the paper (the paper run reused an earlier donor-selection cache) |
| D, IMPUTE5/Beagle | VCF body identical |
| D, Beagle 5.5/Beagle with `SAVE_DECODE=1`, then IMPUTE5/Eagle with `DECODE_FROM` | both VCF bodies identical |

Peak memory was 22–47 GB for A, C and D and 136 GB for B; wall time was 13–26 min for A, C and D and 2 h for B.

</details>

## Results at a glance

Change in rare-variant dosage R² (percentage points, MAF ≤ 1%) after GINC, for each imputer/phaser pair. Positive means GINC improved the callset.

| Imputer / phaser | A (1KGP, extended MHC) | B (HGDP, chr7) | C (GenomeAsia, chr19) | D (GenomeAsia, chr20) |
|---|---:|---:|---:|---:|
| Beagle 5.5 / Beagle | +0.69 | **+6.33** | +0.15 | +0.23 |
| Beagle 5.5 / Eagle | +0.76 | +0.27 | +0.34 | +0.31 |
| Beagle 5.5 / SHAPEIT | +0.73 | +0.47 | +0.23 | +0.29 |
| IMPUTE5 / Beagle | +0.23 | **+6.31** | +0.75 | +0.79 |
| IMPUTE5 / Eagle | +0.34 | +0.27 | +0.64 | +0.69 |
| IMPUTE5 / SHAPEIT | +0.25 | +0.23 | +0.65 | +0.75 |
| Minimac4 / Beagle | −0.15 | **+5.42** | +0.06 | −0.07 |
| Minimac4 / Eagle | −0.16 | +0.20 | +0.27 | +0.08 |
| Minimac4 / SHAPEIT | −0.14 | +0.17 | +0.06 | −0.09 |

Per-bin tables with bootstrap intervals are in `results/exp_{a,b,c,d}/tables/` and `results/paper_summary/tables/`.

## Optional masked language model

The MLM of Section 2.4 is **off in every main result**. It is trained on the reference panel only (`src/run_mlm_phase1.sh pretrain`, settings in Supplementary Table S1) and enters the decode through a fixed-σ Gaussian emission at untyped loci. The runs of Section 4.5 are defined in `src/paper_boost60/prepare_hybrid_shadow.sh` (arms `a2_*`).

## Repository layout

```text
src/run_ginc.sh              refine one callset (entry point)
src/ginc_core_settings.env   settings of the paper
src/ginc/                    Python code (donor selection, Li-Stephens decode, softblend export, scoring)
src/hmm_cuda/                optional CUDA forward-backward kernel
src/*.sh                     launchers called by run_ginc.sh, and evaluation.sh
src/preprocessing/           window extraction, chip masking, genetic maps
src/other_tools/             classical phasing and imputation
src/paper_boost60/           scripts of the paper's ablation, diagnostics and MLM runs
src/visualization/           scripts that draw the paper figures
examples/expB_mini/          CPU example with expected output
results/                     result tables of Experiments A to D
```

## Citation

The manuscript is in preparation. Until it is published, please cite:

```bibtex
@misc{ta_ginc_2026,
  author = {Ta, Van Nhan and Nguyen, Kim Khoa and Nguyen, Thi Hong Minh},
  title  = {{GINC}: refining uncertain imputed alleles by blending a haplotype-copying decode},
  year   = {2026},
  note   = {Submitted to Bioinformatics. Code: https://github.com/nhanta/GINC}
}
```

## License

Released under the [MIT License](LICENSE). The data of Experiments C and D are under controlled access from the GenomeAsia 100K consortium and are not distributed here.
