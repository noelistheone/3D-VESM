# 3D-VESM

**SE(3)-Invariant Multimodal Structural Fusion for Protein Variant Effect Prediction**

3D-VESM integrates protein 3D structure into pretrained evolutionary variant effect models (VESM / ESM-2 across `35M`, `150M`, `650M`, and `3B` parameter scales) through three lightweight, zero-initialized modules:

1. **Multi-Expert 3D Bridge (`MultiExpert3DBridge`)**: fuses normalized hidden representations and 20-way substitution profiles + site moments from three complementary structural experts (`ProSST-2048` L11, `SaProt-650M` L31, `SaProt-1.3B` L61) with temperature-smoothed gating.
2. **Upper-Layer SE(3) Spatial Cross-Attention Adapters (`GeoCrossAdapter`)**: injects a batched `k=16` (`14 A` cutoff) `C-beta` spatial k-NN graph with Gaussian RBFs, backbone/sidechain orientation dot products, sequence-separation encodings, and `pLDDT` confidence log-priors into the top transformer layers.
3. **Structure-Conditioned Calibrated Readout (`GeoCalibHead`)**: modulates wild-type-anchored sequence LLRs with within-window standardized sequence/structure contrast features, residue-specific residuals, and a compact structural shift pathway.

Models are trained using two-phase interleaved co-distillation (with decoupled `<mask>` structure-conditioned denoising and L2 backbone anchoring) alongside benchmark-disjoint clinical ranking, followed by top-down cascade distillation (`3B -> 650M -> 150M -> 35M`).

![3D-VESM 27-Model Pareto Frontier and Multi-Scale Dominance](results/figures/fig1_sota_pareto_and_multiscale_dominance.png)

---

## Headline Results

### Multi-Scale Performance Across All 4 Model Sizes

Evaluated against **27 zero-shot sequence and structure models** (including `ESMC-6B` [6.35B], `Profluent E1-600M`, `AMPLIFY-350M`, `VESM3-1.4B`, `ProSST-2048`, `SaProt-1.3B`, `ESM1v-Ens5`, `ESM1b-650M`, `DPLM2-650M`, and `VespaG`):

| Model | Params (M) | DMS Spearman ρ | ClinVar OV AUROC | ClinVar PP AUROC | BalClinVar OV AUROC | BalClinVar PP AUROC | H-VEP | Pareto Dom. | Latency L=1022 (ms) | Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ESMC-6B | 6350.00 | 0.43777 | 0.92955 | - | - | 0.92189 | 0.85647 | 10/26 | - | - |
| VESM 35M | 33.99 | 0.45204 | 0.92850 | 0.89978 | 0.91833 | 0.89744 | 0.85320 | 12/26 | 9.26 | 323.3 |
| **3D-VESM 35M** | **40.40** | **0.50975** (+12.73%) | **0.94205** (-18.95% err) | **0.91541** (-15.68% err) | **0.93004** (-14.35% err) | **0.91696** (-18.05% err) | **0.87507** | **22/26** | 16.33 | 331.0 |
| VESM 150M | 148.80 | 0.46848 | 0.93437 | 0.90813 | 0.92493 | 0.90659 | 0.86148 | 14/26 | 24.58 | 566.3 |
| **3D-VESM 150M** | **158.78** | **0.50854** (+8.52%) | **0.94317** (-13.49% err) | **0.91505** (-7.61% err) | **0.93090** (-7.97% err) | **0.92183** (-15.64% err) | **0.87645** | **21/26** | 29.21 | 574.5 |
| VESM 650M | 652.36 | 0.48086 | 0.93597 | 0.91300 | 0.92676 | 0.91194 | 0.86630 | 17/26 | 37.40 | 1566.8 |
| **3D-VESM 650M** | **667.44** | **0.51478** (+7.05%) | **0.94585** (-15.45% err) | **0.92006** (-8.05% err) | **0.93331** (-8.87% err) | **0.92283** (-11.62% err) | **0.87893** | **25/26** | 42.51 | 1577.5 |
| VESM 3B | 2841.63 | 0.48530 | 0.93710 | 0.91348 | 0.92812 | 0.91402 | 0.86816 | 20/26 | 94.54 | 6051.0 |
| **3D-VESM 3B** | **2877.79** | **0.51387** (+5.89%) | **0.94588** (-14.02% err) | **0.92030** (-8.13% err) | **0.93464** (-9.15% err) | **0.92366** (-11.60% err) | **0.87893** | **25/26** | 102.58 | 6067.7 |

Even **`3D-VESM 35M` (`40.4M`)** surpasses `VESM 3B` (`70×` compression) and `ESMC-6B` (`157×` compression) on joint `H-VEP` (`0.87507` vs `0.86816` / `0.85647`).

### Clinical Calibration, 3D Hubs, and External Non-ClinVar Generalization

| Model | ACMG CV PP3_Strong (%) | ACMG CV VUS Gray-Zone (%) | BCV 3D Hubs >=5 AUROC | Twilight-Zone BCV AUROC | Ext-OMIM Bal. OV AUROC | Ext-OMIM Bal. PP AUROC | Ext-OMIM All PP AUROC | Ext-COSMIC Bal. PP AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VESM 3B | 65.38% | 7.80% | 0.91261 | 0.86783 | 0.81347 | 0.82433 | 0.82579 | 0.59403 |
| AlphaMissense | 64.32% | 6.67% | 0.91950 | 0.87906 | 0.81743 | 0.83083 | 0.83290 | 0.59824 |
| **3D-VESM 650M** | 72.36% | 6.09% | 0.92356 | 0.88141 | - | - | - | - |
| **3D-VESM 3B** | **72.55%** | **6.00%** | **0.92475** | **0.88416** | **0.81909** | **0.83531** | **0.83759** | **0.59831** |

![Matched AlphaMissense, ACMG Yield, Twilight Zone, and External Validation](results/figures/fig2_alphamissense_acmg_and_external_validation.png)

### Prospective `ClinVar 2024–2026`, Gold-Star, Disease Mechanisms & Biophysical Benchmarks

| Suite | Benchmark / Metric | `VESM 3B` | `ESMC-6B` | `AlphaMissense` | **`3D-VESM` (Best)** |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Prospective (`table9`) | ClinVar `2024–2026` All (`n = 81,914`) AUROC / Rec@95P | 0.9623 / 58.9% | 0.9569 / 45.2% | 0.9632 / 51.5% | **0.9682 / 67.2%** (`3B`) |
| Prospective (`table9`) | ClinVar `2024–2026` `2–4★` (`n = 19,013`) AUROC / PP3_S | 0.9513 / 71.1% | 0.9393 / 68.9% | 0.9488 / 71.7% | **0.9587 / 80.1%** (`3B`) |
| Gold-Star (`table9`) | `3–4★` Novel (`n = 1,976`) AUROC / Local VUS Gray Zone | 0.9343 / 15.9% | 0.9114 / 19.9% | 0.9261 / 14.3% | **0.9391** (`3B`) / **6.9%** (`650M`) |
| ClinGen (`table10`) | `HI=3` / `AD Def.` / `AR Def.` / `XL Def.` Prospective AUROC | 0.9660 / 0.9623 / 0.9440 / 0.9449 | 0.9527 / 0.9459 / 0.9408 / 0.9420 | 0.9573 / 0.9625 / 0.9394 / 0.9266 | **0.9696 / 0.9657 / 0.9594 / 0.9597** |
| Mechanisms (`table10`) | `PreMode` 5-Fold Gene-Disjoint `GOF vs LOF` Probe (`n = 7,275`) | 0.5540 (`1D`) | 0.5272 (`1D`) | 0.4945 | **0.6607** (`Δ(3D-VESM − VESM)`) / **0.6641** |
| Somatic (`table10`) | `CancerHotspots v2` TSG LoF (`n = 4,299`) AUROC / AUPRC | 0.8767 / 0.6682 | 0.8482 / 0.6105 | 0.8828 / 0.6544 | **0.8895 / 0.6984** (`3B`) |
| Folding $\Delta\Delta G^\circ$ (`table11`) | `MegaScale` Pooled (`n = 28,172`) / `S669` Ridge (`94` groups) | 0.4215 / 0.2212 | 0.3618 / 0.1900 | - | **0.4658 / 0.2917** |
| PPI $\Delta\Delta G_{\text{bind}}$ (`table12`) | `SKEMPI v2.0` All (`n = 5,842`) / Complex-Disjoint Ridge (`308`) | 0.1956 / 0.2190 | 0.1818 / 0.1651 | - | **0.2504 / 0.2509** |

![Prospective ClinVar 2024-2026 and Gold-Star Benchmarks](results/figures/fig7_prospective_2024_2026_and_goldstar_clinical.png)
![ClinGen Inheritance, PreMode Mechanisms, and TSG Hotspots](results/figures/fig8_clingen_mechanisms_gof_lof_and_tsg_hotspots.png)
![Biophysical Stability DDG and SKEMPI v2.0 PPI Binding Affinity](results/figures/fig9_biophysical_ddg_megascale_and_skempi_ppi.png)

Full numerical tables live in [`results/tables/`](results/tables/) (`table1`–`table12`), complete JSON summaries in [`results/json/`](results/json/), and all nine 300-DPI figures (`PNG` + `PDF`) in [`results/figures/`](results/figures/).

---

## Quick Reproduction (`< 15s`, CPU Only)

No GPU, external downloads, or model checkpoints are needed to verify all clinical benchmark metrics, ClinGen SVI `PP3`/`BP4` calibration tables, and paper tables/figures.

### 1. Environment Setup

```bash
git clone https://github.com/noelistheone/3D-VESM.git
cd 3D-VESM

# Using Conda
conda env create -f environment.yml
conda activate 3d-vesm

# Or using pip
pip install -r requirements.txt
```

### 2. Verify Benchmark Metrics and ClinGen SVI Calibration

```bash
python scripts/evaluate.py --from-cached-predictions
```

This loads `data/predictions/3D_VESM_clinical_predictions.npz` and `data/benchmarks/*.csv.gz`, computes Overall and Per-Protein AUROC on `ClinVar` (`n = 62,727`) and `BalancedClinVar` (`n = 27,468`) for all four scales (`35M`, `150M`, `650M`, `3B`), fits out-of-sample Platt scaling on disjoint `clin_val` (`n = 2,167`), and prints the 7-tier `PP3`/`BP4` calibration tables.

### 3. Regenerate All 12 CSV Tables and 9 Figures

```bash
python scripts/reproduce_tables_and_figures.py
```

Reads `results/json/master_experiments.json` and regenerates `results/tables/table1*.csv`–`table12*.csv` and `results/figures/fig1*.{png,pdf}`–`fig9*.{png,pdf}`.

---

## Full Training, Evaluation & Inference Pipeline

> **External assets excluded from Git**: Pretrained base backbones (`facebook/esm2_t{12,30,33,36}_*_UR50D`, official `VESM_{35M,150M,650M,3B}.pth`, `ProSST-2048`, `SaProt_650M_AF2`, `SaProt_1.3B_AFDB_OMG_NCBI`), `foldseek`, `ProSST` static quantizer files (`AE.pt`, `2048.joblib`), the raw `247 MB` `DMS_variant_data.csv` file, trained `3D-VESM` checkpoints, and the `3.31 GB` full human proteome gzipped table are not committed to Git.

### Step 1: Prepare 3D Geometry & Multi-Expert Stores

```bash
python scripts/prepare_features.py \
  --input-fasta path/to/proteins.fasta \
  --pdb-dir path/to/pdbs \
  --output-dir cache/my_dataset \
  --prefix dataset \
  --foldseek-bin path/to/foldseek \
  --prosst-static-dir path/to/prosst/structure/static \
  --prosst-dir path/to/ProSST-2048 \
  --saprot650-dir path/to/SaProt_650M_AF2 \
  --saprot13b-dir path/to/SaProt_1.3B_AFDB_OMG_NCBI \
  --compute-stats
```

### Step 2: Train Flagship 3B Model & Cascade Students

```bash
# Train 3D-VESM 3B teacher and export corpus teacher targets + Layer-32 hidden store
python scripts/train.py \
  --scale 3B \
  --vesm-ckpt path/to/VESM_3B.pth \
  --out-ckpt checkpoints/3D-VESM-3B.pt \
  --cache-dir cache/train_stores \
  --splits-path cache/splits.pt \
  --corpus-geom-path cache/corpus_geom.pt \
  --clin-geom-path cache/clin_geom.pt \
  --targets-path cache/multimodal_targets.pt \
  --expert-stats-path data/expert_normalization_stats.pt \
  --export-teacher-dir cache/teacher_3b

# Cascade distill 3B -> 650M / 150M / 35M
python scripts/train.py \
  --scale 35M \
  --vesm-ckpt path/to/VESM_35M.pth \
  --out-ckpt checkpoints/3D-VESM-35M.pt \
  --cache-dir cache/train_stores \
  --splits-path cache/splits.pt \
  --corpus-geom-path cache/corpus_geom.pt \
  --clin-geom-path cache/clin_geom.pt \
  --targets-path cache/multimodal_targets.pt \
  --teacher-llrs-path cache/teacher_3b/teacher3b_llrs.pt \
  --teacher-h-prefix teacher3b_h32 \
  --expert-stats-path data/expert_normalization_stats.pt
```

### Step 3: Evaluate a Checkpoint or Score a Single Protein

```bash
# Benchmark evaluation (add DMS to --datasets if DMS_variant_data.csv is provided)
python scripts/evaluate.py \
  --ckpt checkpoints/3D-VESM-3B.pt \
  --vesm-ckpt path/to/VESM_3B.pth \
  --scale 3B \
  --geom-path cache/bench/dataset_geom.pt \
  --cache-dir cache/bench \
  --store-prefix dataset \
  --llr-prefix dataset_llrs \
  --datasets ClinVar,BalancedClinVar

# Single-protein saturation mutagenesis prediction
python scripts/evaluate.py \
  --ckpt checkpoints/3D-VESM-35M.pt \
  --vesm-ckpt path/to/VESM_35M.pth \
  --scale 35M \
  --fasta path/to/protein.fasta \
  --geom-path cache/single/dataset_geom.pt \
  --cache-dir cache/single \
  --store-prefix dataset \
  --out-csv outputs/protein_scores.csv
```

### Step 4: Score Full Human Proteome & Export ClinGen SVI Lookup Table

```bash
python scripts/score_human_proteome.py \
  --manifest-path cache/proteome_manifest.pt \
  --geom-path cache/proteome_geom.pt \
  --cache-dir cache/proteome_stores \
  --ckpt-3b checkpoints/3D-VESM-3B.pt \
  --ckpt-35m checkpoints/3D-VESM-35M.pt \
  --vesm-3b path/to/VESM_3B.pth \
  --vesm-35m path/to/VESM_35M.pth \
  --output-dir release/
```

---

## Human Proteome Release & ClinGen SVI PP3/BP4 Quick-Reference

The full precomputed human proteome covers **`20,692` proteins** (`20,430` reviewed Swiss-Prot + `262` additional AlphaFold DB v6 entries) and **`218,238,769` single-point missense variants** (`mean valid 3D coverage = 99.21%`).

Score convention: `risk_score = -LLR` (**higher = more pathogenic**, wild-type = `0.0`). Platt scaling is fit on disjoint `clin_val` (`n = 2,167`):
- `3D-VESM 3B`: `mu = -1.7132, sd = 6.0838, a = 2.2222, b = -2.8950`
- `3D-VESM 35M`: `mu = -0.7150, sd = 5.6386, a = 2.1919, b = -2.8754`

| Model | ClinGen SVI Class | Risk Score Interval | Prob. Interval | BCV Tier Prec/NPV | ClinVar Tail Yield (%) | Proteome Variants | Share (%) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 3D-VESM 3B | `BP4_Strong` | `(-inf, -5.5195]` | `[0.0000, 0.0136]` | 0.9608 | 23.94% | 13,764,868 | 6.31% |
| 3D-VESM 3B | `BP4_Moderate` | `(-5.5195, -0.7783]` | `(0.0136, 0.0722]` | 0.8997 | 70.97% | 58,585,275 | 26.84% |
| 3D-VESM 3B | `BP4_Supporting` | `(-0.7783, 0.7930]` | `(0.0722, 0.1214]` | 0.7487 | 80.19% | 20,494,721 | 9.39% |
| 3D-VESM 3B | `Indeterminate_VUS` | `(0.7930, 4.5742)` | `(0.1214, 0.3547)` | 0.4725 | 12.19% | 44,261,069 | 20.28% |
| 3D-VESM 3B | `PP3_Supporting` | `[4.5742, 6.2461)` | `[0.3547, 0.5031)` | 0.7371 | 81.42% | 16,498,984 | 7.56% |
| 3D-VESM 3B | `PP3_Moderate` | `[6.2461, 8.9062)` | `[0.5031, 0.7279)` | 0.8946 | 72.70% | 22,278,517 | 10.21% |
| 3D-VESM 3B | `PP3_Strong` | `[8.9062, +inf)` | `[0.7279, 1.0000]` | 0.9767 | 52.57% | 42,355,335 | 19.41% |
| 3D-VESM 35M | `BP4_Strong` | `(-inf, -4.8906]` | `[0.0000, 0.0110]` | 0.9569 | 19.74% | 11,614,038 | 5.32% |
| 3D-VESM 35M | `BP4_Moderate` | `(-4.8906, -0.2413]` | `(0.0110, 0.0635]` | 0.9021 | 67.83% | 57,309,753 | 26.26% |
| 3D-VESM 35M | `BP4_Supporting` | `(-0.2413, 1.7480]` | `(0.0635, 0.1281]` | 0.7591 | 80.49% | 27,586,666 | 12.64% |
| 3D-VESM 35M | `Indeterminate_VUS` | `(1.7480, 5.3867)` | `(0.1281, 0.3767)` | 0.4889 | 12.71% | 44,549,179 | 20.41% |
| 3D-VESM 35M | `PP3_Supporting` | `[5.3867, 7.0430)` | `[0.3767, 0.5350)` | 0.7498 | 79.66% | 16,797,288 | 7.70% |
| 3D-VESM 35M | `PP3_Moderate` | `[7.0430, 9.2969)` | `[0.5350, 0.7343)` | 0.8979 | 69.93% | 19,581,264 | 8.97% |
| 3D-VESM 35M | `PP3_Strong` | `[9.2969, +inf)` | `[0.7343, 1.0000]` | 0.9765 | 49.67% | 40,800,581 | 18.70% |

### External Release Checksums (SHA-256)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `3D_VESM_human_proteome_missense_Zenodo.csv.gz` | 3,305,028,853 B (14.42 GB uncompressed) | `b586a16efd5963e2cf2c1d5d52fb20050fa7aa7bf779b132969323e47d5ece93` |
| `3D_VESM_ClinGen_SVI_PP3_BP4_QuickRef.csv` (included in `data/human_proteome/`) | 1,859 B | `3c68637ffd86c7eede5841d00cdd699ba92009239d00685d4075e40307b1107e` |
| `3D_VESM_human_gene_summary_Zenodo.csv` (gzipped in `data/human_proteome/`) | 2,403,140 B | `1939f85bd68f1b2520cea7deeefd354b1164e172fd651edb7c18fde485f85442` |

Proteome scoring parity gates against `BalancedClinVar` (`n = 27,468`):
- `3D-VESM 3B`: exact-sequence `L <= 1022` (`n = 15,032`) Pearson `r = 0.999989`, full `L <= 1022` `r = 0.999463`, Overall AUROC `0.93413` (ref `0.93464`).
- `3D-VESM 35M`: exact-sequence `L <= 1022` (`n = 15,032`) Pearson `r = 0.999993`, full `L <= 1022` `r = 0.999491`, Overall AUROC `0.92948` (ref `0.93004`).

---

## Repository Structure

```text
3D-VESM/
├── src/
│   ├── __init__.py
│   ├── model.py               # ThreeDVESM, MultiExpert3DBridge, GeoCrossAdapter, GeoCalibHead, CrossDimProjector
│   ├── geometry.py            # PDB parsing, local frames, Foldseek 3Di runner, SE(3) k-NN graph builder
│   ├── prosst_quantizer.py    # Pure-PyTorch GPU ProSST-2048 GVP structure quantizer
│   ├── stores.py              # Streaming int8+fp16 quantized embedding and LLR dictionary stores
│   ├── losses.py              # Co-distillation, SC-Denoise, nonlocal Gram, and queued clinical ranking losses
│   └── utils.py               # AA20 helpers, windowing, benchmark metrics, Platt & ClinGen SVI calibration
├── scripts/
│   ├── prepare_features.py    # Extract 3D geometry and multi-expert feature stores
│   ├── train.py               # Train 3B teacher or top-down cascade students (650M / 150M / 35M)
│   ├── evaluate.py            # Cached-prediction verification, checkpoint eval, or single-protein scoring
│   ├── score_human_proteome.py# Proteome-scale scoring, parity gate, calibration, and Zenodo export
│   └── reproduce_tables_and_figures.py # Regenerate all 12 CSV tables and 9 multi-panel figures
├── data/
│   ├── expert_normalization_stats.pt
│   ├── benchmarks/            # Gzipped ClinVar, BalancedClinVar, DMS reference positions, metadata
│   ├── predictions/           # Compact float16 cached predictions (35M / 150M / 650M / 3B)
│   └── human_proteome/        # ClinGen SVI quick-reference table, gene summary, and release manifest
├── results/
│   ├── json/                  # Complete per-experiment and consolidated JSON results
│   ├── tables/                # 12 CSV summary tables
│   └── figures/               # 9 publication figures (300-DPI PNG + PDF)
├── environment.yml
├── requirements.txt
├── LICENSE
└── README.md
```

## License

Released under the [MIT License](LICENSE).
