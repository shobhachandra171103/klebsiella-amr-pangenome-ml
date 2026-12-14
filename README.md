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
├── README.md                  # Project overview, pipeline architecture, and results
├── environment.yml            # Conda environment specification
├── data/
│   ├── README.md              # BV-BRC / NCBI download instructions & filtering criteria
│   ├── metadata_ast.csv       # Curated genome accessions, assembly QC stats & binary AST labels
│   └── sample_subset/         # Lightweight 20-genome toy dataset for rapid pipeline testing
├── scripts/
│   ├── 01_qc_and_filter.py    # Assembly quality filtering & AST label standardization
│   ├── 02_pangenome_kmer.sh   # Bakta/Prokka annotation, Panaroo pan-genome & unitig extraction
│   ├── 03_phylo_clusters.py   # Mash distance matrix & hierarchical clade clustering for GroupKFold
│   ├── 04_train_eval_ml.py    # Stratified vs. Clade-aware ML training, SHAP & AMRFinderPlus benchmark
│   └── 05_shap_and_plots.R    # Publication-ready figures (ggplot2, ggtree, ComplexHeatmap)
└── results/
    ├── metrics_summary.csv    # Cross-validation benchmark metrics across models and splits
    ├── top_amr_features.csv   # Top SHAP features annotated against AMRFinderPlus/CARD
    └── figures/               # High-resolution PNG outputs
