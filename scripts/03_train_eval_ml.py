#!/usr/bin/env python3
"""
Phase 3: Interpretable Machine Learning, Clade-Aware CV & SHAP Biomarker Discovery
Benchmarks L1-Logistic Regression, Random Forest, and LightGBM across:
  - Feature sets: Canonical 31-mers vs. ORF Pan-Genome gene families
  - Antibiotics: Ciprofloxacin (fluoroquinolone) vs. Meropenem (carbapenem)
  - Validation schemes: Stratified 5-Fold CV vs. Clade-Aware Group 5-Fold CV
Extracts top resistance-associated features via SHAP TreeExplainer.
"""

import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, GroupKFold
import lightgbm as lgb
import shap

warnings.filterwarnings("ignore")


def get_models(random_state: int = 42) -> dict:
    return {
        "L1_LogReg": LogisticRegression(
            l1_ratio=1.0, solver="liblinear", C=0.5, class_weight="balanced", random_state=random_state
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=12, class_weight="balanced", n_jobs=2, random_state=random_state
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=500,
            colsample_bytree=0.7,
            subsample=0.8,
            class_weight="balanced",
            n_jobs=2,
            random_state=random_state,
            verbose=-1,
        ),
    }


def evaluate_cv(X, y, groups, cv_splitter, model_name: str, random_state: int = 42):
    """Run out-of-fold cross-validation and return summary metrics + OOF probabilities."""
    oof_probs = np.zeros(len(y), dtype=float)

    for train_idx, test_idx in cv_splitter.split(X, y, groups):
        clf = get_models(random_state)[model_name]
        X_tr = X[train_idx]
        X_te = X[test_idx]
        if model_name == "LightGBM":
            X_tr = X_tr.astype(np.float32)
            X_te = X_te.astype(np.float32)
        clf.fit(X_tr, y[train_idx])
        oof_probs[test_idx] = clf.predict_proba(X_te)[:, 1]

    preds = (oof_probs >= 0.5).astype(int)
    metrics = {
        "auroc": round(float(roc_auc_score(y, oof_probs)), 4),
        "pr_auc": round(float(average_precision_score(y, oof_probs)), 4),
        "f1": round(float(f1_score(y, preds)), 4),
        "balanced_acc": round(float(balanced_accuracy_score(y, preds)), 4),
        "mcc": round(float(matthews_corrcoef(y, preds)), 4),
    }
    return metrics, oof_probs


def extract_shap_top_features(
    X_sparse, y: np.ndarray, feat_names: list[str], antibiotic: str, feature_set: str, top_n: int = 20
) -> pd.DataFrame:
    """Fit LightGBM on full antibiotic cohort and compute SHAP feature importance + R/S prevalence."""
    X_dense = X_sparse.toarray().astype(np.float32)
    clf = get_models(42)["LightGBM"]
    clf.fit(X_dense, y)

    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_dense)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:top_n]

    res_mask = y == 1
    sus_mask = y == 0

    rows = []
    for rank, idx in enumerate(top_idx, start=1):
        col_vec = X_dense[:, idx]
        prev_r = float(col_vec[res_mask].mean())
        prev_s = float(col_vec[sus_mask].mean())
        rows.append(
            {
                "antibiotic": antibiotic,
                "feature_set": feature_set,
                "rank": rank,
                "feature_id": feat_names[idx],
                "mean_abs_shap": round(float(mean_abs_shap[idx]), 5),
                "direction": "Resistance-associated" if prev_r >= prev_s else "Susceptibility-associated",
                "prevalence_resistant_pct": round(prev_r * 100, 1),
                "prevalence_susceptible_pct": round(prev_s * 100, 1),
                "enrichment_diff_pct": round((prev_r - prev_s) * 100, 1),
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Train & evaluate AMR ML models with SHAP.")
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata_ast.csv"))
    parser.add_argument("--feat-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(args.metadata, dtype={"genome_id": str})
    clades = pd.read_csv(args.feat_dir / "clade_clusters.csv", dtype={"genome_id": str})
    df = meta.merge(clades, on="genome_id", how="inner")

    X_kmer = sparse.load_npz(args.feat_dir / "X_31mer.npz")
    kmer_names = pd.read_csv(args.feat_dir / "X_31mer_features.txt", header=None)[0].tolist()

    X_orf = sparse.load_npz(args.feat_dir / "X_orf_pangenome.npz")
    orf_names = pd.read_csv(args.feat_dir / "X_orf_features.txt", header=None)[0].tolist()

    feature_spaces = {
        "31mer": (X_kmer, kmer_names),
        "ORF_PanGenome": (X_orf, orf_names),
    }
    antibiotics = ["ciprofloxacin", "meropenem"]

    all_metrics = []
    all_roc = []
    all_shap = []

    for abx in antibiotics:
        valid_mask = df[abx].notna().values
        y = df.loc[valid_mask, abx].astype(int).values
        groups = df.loc[valid_mask, "clade_cluster"].values
        print(f"\n[INFO] === Antibiotic: {abx.upper()} (n={len(y)}, R={y.sum()}, S={(y==0).sum()}) ===")

        for fset_name, (X_full, fnames) in feature_spaces.items():
            X_sub = X_full[valid_mask]

            cv_schemes = {
                "Stratified_5Fold": StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                "CladeAware_Group5Fold": GroupKFold(n_splits=5),
            }

            for cv_name, splitter in cv_schemes.items():
                for m_name in ["L1_LogReg", "RandomForest", "LightGBM"]:
                    metrics, oof_probs = evaluate_cv(X_sub, y, groups, splitter, m_name)
                    row = {
                        "antibiotic": abx,
                        "feature_set": fset_name,
                        "cv_scheme": cv_name,
                        "model": m_name,
                        "n_samples": len(y),
                        **metrics,
                    }
                    all_metrics.append(row)
                    print(
                        f"  {fset_name:13s} | {cv_name:21s} | {m_name:12s} "
                        f"-> AUROC={metrics['auroc']:.3f}, F1={metrics['f1']:.3f}, MCC={metrics['mcc']:.3f}"
                    )

                    if m_name in {"LightGBM", "RandomForest"}:
                        fpr, tpr, _ = roc_curve(y, oof_probs)
                        for fp, tp in zip(fpr, tpr):
                            all_roc.append(
                                {
                                    "antibiotic": abx,
                                    "feature_set": fset_name,
                                    "cv_scheme": cv_name,
                                    "model": m_name,
                                    "fpr": round(float(fp), 4),
                                    "tpr": round(float(tp), 4),
                                }
                            )

            shap_df = extract_shap_top_features(X_sub, y, fnames, abx, fset_name, top_n=20)
            all_shap.append(shap_df)

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(args.out_dir / "metrics_summary.csv", index=False)

    roc_df = pd.DataFrame(all_roc)
    roc_df.to_csv(args.out_dir / "roc_curves.csv", index=False)

    shap_all_df = pd.concat(all_shap, ignore_index=True)
    shap_all_df.to_csv(args.out_dir / "top_amr_biomarkers.csv", index=False)

    print(f"\n[SUCCESS] Saved model metrics -> {args.out_dir / 'metrics_summary.csv'}")
    print(f"[SUCCESS] Saved SHAP biomarkers -> {args.out_dir / 'top_amr_biomarkers.csv'}")


if __name__ == "__main__":
    main()