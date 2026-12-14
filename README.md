# Bacterial AMR Phenotype Prediction from Pan-Genome & Unitig Features

Interpretable machine-learning pipeline predicting antimicrobial resistance (**R** vs. **S**) in *Klebsiella pneumoniae* across chromosomal-mutation-driven (**Ciprofloxacin**) and plasmid-mediated (**Meropenem / Ceftriaxone**) antibiotics using clade-aware cross-validation.

## Pipeline Overview
1. **Phase 1 (`scripts/01_qc_and_filter.py`):** Assembly quality control (contig count, N50, genome length, ambiguous N%) and binary AST phenotype standardization from BV-BRC.
2. **Phase 2 (`scripts/02_pangenome_kmer.sh`):** Genome annotation (Bakta), pan-genome gene presence/absence construction (Panaroo), and unitig/k-mer extraction.
3. **Phase 3 (`scripts/03_phylo_clusters.py`):** Pairwise Mash genetic distance clustering and core-genome phylogeny (IQ-TREE 2) to prevent clonal strain leakage during cross-validation.
4. **Phase 4 (`scripts/04_train_eval_ml.py`):** Benchmarking L1-Logistic Regression, Random Forest, and LightGBM against an AMRFinderPlus rule-based baseline under Stratified vs. Clade-Aware `GroupKFold` CV, with SHAP biomarker extraction.
5. **Phase 5 (`scripts/05_shap_and_plots.R`):** Publication-grade phylogenetic, ROC/PR-AUC, and SHAP biomarker figures.

## Benchmark Results (Clade-Aware 5-Fold CV)
| Antibiotic | Mechanism | Baseline (AMRFinderPlus) | L1-LogReg | Random Forest | LightGBM |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ciprofloxacin** | Chromosomal SNPs (*gyrA*/*parC*) | TBD | TBD | TBD | TBD |
| **Meropenem** | Accessory / Plasmid (*blaKPC*/*blaNDM*) | TBD | TBD | TBD | TBD |

## Reproducibility
Run `conda env create -f environment.yml && conda activate amr-genomic-ml` to set up the environment.
