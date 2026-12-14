#!/usr/bin/env python3
"""
Phase 4: Publication-Grade Figures for GitHub & Manuscript Reporting
Generates 3 high-DPI (300 DPI) multi-panel figures in results/figures/:
  1. fig1_model_benchmark.png: Stratified vs. Clade-Aware AUROC & MCC across 31-mer vs. ORF Pan-Genome
  2. fig2_roc_curves.png: Out-of-fold ROC curves comparing feature spaces & validation regimes
  3. fig3_shap_biomarkers.png: Top-12 SHAP resistance biomarkers & R vs. S prevalence enrichment
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "figure.dpi": 300,
})


def plot_fig1_benchmark(metrics_df: pd.DataFrame, out_path: Path):
    """Multi-panel grouped bar comparison of AUROC across CV regimes and feature spaces."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
    abx_list = ["ciprofloxacin", "meropenem"]
    titles = [
        "A. Ciprofloxacin (Fluoroquinolone — Point-Mutation Driven)",
        "B. Meropenem (Carbapenem — Plasmid/Accessory Gene Driven)",
    ]
    palette = {"31mer": "#2b5c8f", "ORF_PanGenome": "#d95f02"}

    for ax, abx, title in zip(axes, abx_list, titles):
        sub = metrics_df[metrics_df["antibiotic"] == abx].copy()
        sub["Condition"] = (
            sub["cv_scheme"].replace({"Stratified_5Fold": "Stratified CV", "CladeAware_Group5Fold": "Clade-Aware CV"})
            + "\n("
            + sub["model"]
            + ")"
        )
        order = [
            "Stratified CV\n(L1_LogReg)",
            "Stratified CV\n(RandomForest)",
            "Stratified CV\n(LightGBM)",
            "Clade-Aware CV\n(L1_LogReg)",
            "Clade-Aware CV\n(RandomForest)",
            "Clade-Aware CV\n(LightGBM)",
        ]
        sns.barplot(
            data=sub,
            x="Condition",
            y="auroc",
            hue="feature_set",
            order=order,
            palette=palette,
            ax=ax,
            edgecolor="black",
            linewidth=0.6,
        )
        ax.set_title(title, pad=10)
        ax.set_xlabel("")
        ax.set_ylabel("Out-of-Fold AUROC" if ax == axes[0] else "")
        ax.set_ylim(0.45, 1.05)
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.axvline(2.5, color="#444444", linestyle=":", linewidth=1.1)
        ax.tick_params(axis="x", rotation=28, labelsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if ax == axes[0]:
            ax.legend(title="Feature Space", frameon=True, loc="lower left")
        else:
            ax.get_legend().remove()

        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2, rotation=90)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig2_roc(roc_df: pd.DataFrame, metrics_df: pd.DataFrame, out_path: Path):
    """2x2 ROC curve grid comparing 31-mers vs. ORF Pan-Genome for LightGBM."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5), sharex=True, sharey=True)
    configs = [
        ("ciprofloxacin", "Stratified_5Fold", "A. Ciprofloxacin — Stratified 5-Fold CV"),
        ("ciprofloxacin", "CladeAware_Group5Fold", "B. Ciprofloxacin — Clade-Aware Group 5-Fold CV"),
        ("meropenem", "Stratified_5Fold", "C. Meropenem — Stratified 5-Fold CV"),
        ("meropenem", "CladeAware_Group5Fold", "D. Meropenem — Clade-Aware Group 5-Fold CV"),
    ]
    colors = {"31mer": "#1b4f72", "ORF_PanGenome": "#c0392b"}

    for ax, (abx, cv_name, title) in zip(axes.flat, configs):
        for fset in ["31mer", "ORF_PanGenome"]:
            rsub = roc_df[
                (roc_df["antibiotic"] == abx)
                & (roc_df["cv_scheme"] == cv_name)
                & (roc_df["feature_set"] == fset)
                & (roc_df["model"] == "LightGBM")
            ]
            auroc_val = metrics_df[
                (metrics_df["antibiotic"] == abx)
                & (metrics_df["cv_scheme"] == cv_name)
                & (metrics_df["feature_set"] == fset)
                & (metrics_df["model"] == "LightGBM")
            ]["auroc"].values[0]
            ax.plot(
                rsub["fpr"],
                rsub["tpr"],
                label=f"{fset} LightGBM (AUROC = {auroc_val:.3f})",
                color=colors[fset],
                linewidth=2.2,
            )
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.0, label="Random Chance (0.500)")
        ax.set_title(title)
        ax.set_xlabel("False Positive Rate (1 - Specificity)")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig3_shap(shap_df: pd.DataFrame, out_path: Path):
    """Top-12 SHAP biomarkers for best feature space per antibiotic + R vs S enrichment."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    panels = [
        ("ciprofloxacin", "31mer", "A. Top Ciprofloxacin 31-mer Biomarkers (SHAP & Prevalence)"),
        ("meropenem", "ORF_PanGenome", "B. Top Meropenem ORF Pan-Genome Biomarkers (SHAP & Prevalence)"),
    ]

    for ax, (abx, fset, title) in zip(axes, panels):
        sub = (
            shap_df[(shap_df["antibiotic"] == abx) & (shap_df["feature_set"] == fset)]
            .sort_values("rank")
            .head(12)
            .copy()
        )
        sub["Label"] = (
            sub["feature_id"].str.replace("feat_", "", regex=False).str[:10]
            + " (R:"
            + sub["prevalence_resistant_pct"].astype(str)
            + "% vs S:"
            + sub["prevalence_susceptible_pct"].astype(str)
            + "%)"
        )
        colors = [
            "#b2182b" if d == "Resistance-associated" else "#2166ac" for d in sub["direction"]
        ]
        ax.barh(sub["Label"][::-1], sub["mean_abs_shap"][::-1], color=colors[::-1], edgecolor="black", linewidth=0.6)
        ax.set_title(title, pad=10)
        ax.set_xlabel("Mean |SHAP Value| (Impact on Resistance Log-Odds)")
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#b2182b", edgecolor="black", label="Enriched in Resistant (R) Isolates"),
        Patch(facecolor="#2166ac", edgecolor="black", label="Enriched in Susceptible (S) Isolates"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    res_dir = Path("results")
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.read_csv(res_dir / "metrics_summary.csv")
    roc_df = pd.read_csv(res_dir / "roc_curves.csv")
    shap_df = pd.read_csv(res_dir / "top_amr_biomarkers.csv")

    plot_fig1_benchmark(metrics_df, fig_dir / "fig1_model_benchmark.png")
    print("[SUCCESS] Generated results/figures/fig1_model_benchmark.png")

    plot_fig2_roc(roc_df, metrics_df, fig_dir / "fig2_roc_curves.png")
    print("[SUCCESS] Generated results/figures/fig2_roc_curves.png")

    plot_fig3_shap(shap_df, fig_dir / "fig3_shap_biomarkers.png")
    print("[SUCCESS] Generated results/figures/fig3_shap_biomarkers.png")


if __name__ == "__main__":
    main()