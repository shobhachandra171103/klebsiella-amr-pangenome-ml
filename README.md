# Interpretable Pan-Genome & K-mer Machine Learning for Antimicrobial Resistance (AMR) Prediction in *Klebsiella pneumoniae*

An end-to-end comparative pathogen genomics and interpretable machine learning pipeline predicting **Ciprofloxacin** (fluoroquinolone) and **Meropenem** (carbapenem) resistance across **440 quality-controlled *Klebsiella pneumoniae* whole-genome assemblies** curated from BV-BRC.

---

## Key Scientific Findings

1. **Resistance Mechanism Governs Optimal Genomic Representation:**
   - **Ciprofloxacin (Chromosomal Point-Mutation Driven, e.g., *gyrA*/*parC*):** Canonical 31-mer features outperform gene-level pan-genome presence/absence (`Stratified LightGBM AUROC = 0.983, MCC = 0.855` vs. `ORF Pan-Genome AUROC = 0.843`).
   - **Meropenem (Mobile Plasmid / Accessory Gene Driven, e.g., *blaKPC*/*blaNDM*/*blaOXA*):** ORF pan-genome protein families dramatically outperform 31-mers under strict lineage-held-out evaluation (`Clade-Aware LightGBM AUROC = 0.917, F1 = 0.881, MCC = 0.785` vs. `31-mer AUROC = 0.696`).
2. **Clade-Aware Cross-Validation Prevents Clonal Leakage:**
   - Grouping isolates into **25 hierarchical Jaccard genomic clades** (`GroupKFold`) exposes clonal background overfitting that random `StratifiedKFold` splits mask—demonstrating why pan-genome gene families generalize better across unseen bacterial lineages for plasmid-mediated carbapenem resistance.

---

## Benchmark Summary (`n = 440` QC-Passed Genomes)

| Antibiotic | Feature Space | Validation Regime | Best Model | AUROC | PR-AUC | F1-Score | MCC |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Ciprofloxacin** (`n=220`) | Canonical 31-mers | Stratified 5-Fold | LightGBM | **0.983** | **0.984** | **0.931** | **0.855** |
| **Ciprofloxacin** (`n=220`) | Canonical 31-mers | Clade-Aware Group 5-Fold | LightGBM | **0.868** | **0.886** | 0.573 | 0.357 |
| **Ciprofloxacin** (`n=220`) | ORF Pan-Genome | Clade-Aware Group 5-Fold | L1-LogReg | 0.843 | 0.838 | **0.649** | **0.421** |
| **Meropenem** (`n=222`) | ORF Pan-Genome | Stratified 5-Fold | LightGBM | **0.932** | **0.934** | **0.860** | **0.712** |
| **Meropenem** (`n=222`) | ORF Pan-Genome | Clade-Aware Group 5-Fold | LightGBM | **0.917** | **0.941** | **0.881** | **0.785** |
| **Meropenem** (`n=222`) | Canonical 31-mers | Clade-Aware Group 5-Fold | L1-LogReg | 0.696 | 0.669 | 0.584 | 0.339 |

---

## Visual Results

### 1. Model & Feature-Space Benchmark (Stratified vs. Clade-Aware CV)
![Model Benchmark](results/figures/fig1_model_benchmark.png)

> **How to read Figure 1:** Each bar compares predictive performance (**AUROC**, where `1.00` is perfect and `0.50` is random guessing) between **Canonical 31-mers (blue)** and **ORF Pan-Genome gene families (orange)** across three ML algorithms. The vertical dotted line separates standard random splitting (**Stratified CV**, left) from strict lineage-held-out validation (**Clade-Aware CV**, right). Notice how 31-mers lead for **Ciprofloxacin** (Panel A, driven by point mutations), whereas **ORF Pan-Genome** features remain strong even on completely unseen bacterial clades for **Meropenem** (Panel B, driven by mobile plasmid genes).

---

### 2. Out-of-Fold ROC Curves Across Validation Regimes
![ROC Curves](results/figures/fig2_roc_curves.png)

> **How to read Figure 2:** ROC curves plot **True Positive Rate (Sensitivity)** against **False Positive Rate** for LightGBM—curves hugging the top-left corner indicate stronger diagnostic discrimination. In **Panel D (Meropenem — Clade-Aware CV)**, the red **ORF Pan-Genome curve (AUROC = 0.917)** stays near the top-left while the blue **31-mer curve (AUROC = 0.625)** drops sharply, visually proving that gene-level pan-genome features generalize across unrelated bacterial strains far better than raw k-mers when resistance travels on plasmids.

---

### 3. Top SHAP Resistance Biomarkers & Cohort Enrichment
![SHAP Biomarkers](results/figures/fig3_shap_biomarkers.png)

> **How to read Figure 3:** Horizontal bars rank the top 12 genomic features driving LightGBM resistance predictions based on **mean |SHAP value|** (model impact). **Red bars** indicate sequences enriched in **Resistant (R)** isolates, while **blue bars** indicate sequences enriched in **Susceptible (S)** isolates (for example, wild-type *gyrA*/*parC* sequences lost when resistance mutations occur). Percentages in parentheses show exact feature prevalence across Resistant vs. Susceptible genomes.

---

## Repository Architecture

```text
klebsiella-amr-pangenome-ml/
├── README.md                        # Project overview, benchmark tables & embedded figures
├── environment.yml                  # Reproducible Conda environment specification
├── data/
│   ├── metadata_ast.csv             # 440 QC-passed K. pneumoniae genomes & standardized AST labels
│   └── features/
│       └── clade_clusters.csv       # 25 hierarchical Jaccard phylogenetic clade assignments
├── scripts/
│   ├── 01_fetch_and_qc.py           # Parallel BV-BRC REST API retrieval & assembly QC filtering
│   ├── 02_extract_features.py       # Memory-lean 31-mer sketching, 6-frame ORF pan-genome & clades
│   ├── 03_train_eval_ml.py          # L1-LogReg, RandomForest, LightGBM & SHAP biomarker extraction
│   └── 04_plot_figures.py           # Publication-grade 300 DPI multi-panel figure generation
└── results/
    ├── metrics_summary.csv          # Full CV evaluation metrics (AUROC, PR-AUC, F1, BalAcc, MCC)
    ├── roc_curves.csv               # Out-of-fold ROC curve coordinates
    ├── top_amr_biomarkers.csv       # Top-20 SHAP features per antibiotic & R/S prevalence
    └── figures/                     # High-DPI PNGs rendered above
