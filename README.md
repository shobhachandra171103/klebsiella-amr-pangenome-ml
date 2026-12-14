# Bacterial AMR Phenotype Prediction from Pan-Genome & Unitig Features

An end-to-end, reproducible computational genomics and interpretable machine learning pipeline to predict antibiotic resistance (Resistance **(R)** vs. Susceptible **(S)**) in *Klebsiella pneumoniae* from whole-genome assemblies. 

This project bridges pan-genome reconstruction and core-genome phylogenetics with clade-aware supervised learning, benchmarking data-driven feature discovery against rule-based AMR database lookup (**AMRFinderPlus**).

---

## 🔬 Biological & Methodological Motivation
* **Why *Klebsiella pneumoniae*?** A WHO critical-priority pathogen where resistance arises through both **chromosomal point mutations** (e.g., *gyrA*/*parC* in fluoroquinolones) and **horizontal transfer of accessory/plasmid genes** (e.g., *blaKPC*, *blaNDM*, *blaCTX-M* in $\beta$-lactams).
* **Why Dual Feature Representations?** Combining **pan-genome gene presence/absence** (capturing mobile accessory genes) with **unitigs/k-mers** (capturing core-genome SNPs) enables models to detect both mechanisms.
* **Why Clade-Aware Validation?** Bacterial populations are clonal; random train/test splits leak strain background and inflate accuracy. This pipeline evaluates models under both **Stratified K-Fold** and **Phylogenetic Cluster-Held-Out (`GroupKFold`)** cross-validation.

---

## 📊 Key Results & Visual Summary

*(Add your generated high-DPI figures into `results/figures/` in Phase 5)*

| Figure | Description |
| :--- | :--- |
| `results/figures/fig1_cohort_phylo_amr.png` | Core-genome phylogenetic tree annotated with Ciprofloxacin and Meropenem AST phenotypes |
| `results/figures/fig2_model_benchmark.png` | ROC & Precision-Recall curves: AMRFinderPlus baseline vs. L1-LogReg, Random Forest & LightGBM |
| `results/figures/fig3_shap_biomarkers.png` | Top-20 SHAP predictive features categorized into known AMR determinants vs. plasmid/hypothetical genes |
| `results/figures/fig4_pangenome_cooccurrence.png` | Co-occurrence heatmap of top predictive accessory gene clusters across R vs. S isolates |

### Model Performance Summary (Placeholder — Update in Phase 4)
| Antibiotic | Validation Split | AMRFinderPlus (F1 / MCC) | L1-LogReg (AUROC / MCC) | Random Forest (AUROC / MCC) | LightGBM (AUROC / MCC) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ciprofloxacin** | Stratified 5-Fold | `TBD` | `TBD` | `TBD` | `TBD` |
| **Ciprofloxacin** | Clade-Aware GroupKFold | `TBD` | `TBD` | `TBD` | `TBD` |
| **Meropenem** | Stratified 5-Fold | `TBD` | `TBD` | `TBD` | `TBD` |
| **Meropenem** | Clade-Aware GroupKFold | `TBD` | `TBD` | `TBD` | `TBD` |

---

## 🗂️ Repository Structure

```text
bacterial-amr-genomic-ml/
├── README.md                  # Research question, pipeline summary, metrics & embedded figures
├── environment.yml            # Conda environment (biopython, pandas, scikit-learn, lightgbm, shap)
├── data/
│   ├── metadata_ast.csv       # Curated BV-BRC accessions + R/S phenotypes
│   └── sample_subset/         # Small 20-genome toy dataset so anyone can run a quick test
├── scripts/
│   ├── 01_qc_and_filter.py    # Assembly QC + AST phenotype cleaning
│   ├── 02_pangenome_kmer.sh   # Bakta/Prokka + Panaroo + unitig extraction
│   ├── 03_phylo_clusters.py   # Mash distance clustering for clade-aware CV splits
│   ├── 04_train_eval_ml.py    # Stratified vs. Clade-aware ML + AMRFinderPlus benchmark
│   └── 05_shap_and_plots.R    # Publication-ready ggplot2/ggtree/ComplexHeatmap figures
└── results/
    └── figures/               # High-DPI PNGs displayed directly in README.md
