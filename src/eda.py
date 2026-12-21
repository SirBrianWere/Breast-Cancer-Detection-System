"""EDA, data-quality checks, data dictionary and figures.

Owner: Monalisa (Data Lead)
Run from the project root:  python src/eda.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import load_data, TARGET_MAPPING

REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {0: "#d62728", 1: "#1f77b4"}  # malignant red, benign blue

BASE_DESCRIPTIONS = {
    "radius": "Mean of distances from the nucleus centre to points on its perimeter",
    "texture": "Standard deviation of gray-scale values",
    "perimeter": "Perimeter of the nucleus",
    "area": "Area of the nucleus",
    "smoothness": "Local variation in radius lengths",
    "compactness": "Perimeter^2 / area - 1.0",
    "concavity": "Severity of concave portions of the contour",
    "concave points": "Number of concave portions of the contour",
    "symmetry": "Symmetry of the nucleus",
    "fractal dimension": "Coastline approximation - 1 (contour roughness)",
}
GROUPS = [
    ("Mean", "mean {}", "Mean value of"),
    ("Standard Error", "{} error", "Standard error of"),
    ("Worst", "worst {}", "Worst (largest mean of the three largest values) of"),
]


def build_data_dictionary(X):
    rows, n = [], 1
    for group, pattern, prefix in GROUPS:
        for base, desc in BASE_DESCRIPTIONS.items():
            name = pattern.format(base)
            assert name in X.columns, f"Missing expected column: {name}"
            rows.append({
                "No.": n,
                "Feature": name,
                "Group": group,
                "Measurement": base,
                "Description": f"{prefix} {desc.lower() if not desc.startswith('Perimeter^2') else desc}",
                "Type": str(X[name].dtype),
                "Min": round(X[name].min(), 5),
                "Max": round(X[name].max(), 5),
                "Mean": round(X[name].mean(), 5),
            })
            n += 1
    return pd.DataFrame(rows)


def save_dictionary(dd):
    dd.to_csv(REPORT_DIR / "data_dictionary.csv", index=False)
    lines = ["# Data Dictionary (30 features)\n"]
    for group in ["Mean", "Standard Error", "Worst"]:
        lines.append(f"\n## {group} measurements\n")
        lines.append("| No. | Feature | Description | Min | Max | Mean |")
        lines.append("|---|---|---|---|---|---|")
        for _, r in dd[dd["Group"] == group].iterrows():
            lines.append(f"| {r['No.']} | `{r['Feature']}` | {r['Description']} | "
                         f"{r['Min']} | {r['Max']} | {r['Mean']} |")
    (REPORT_DIR / "data_dictionary.md").write_text("\n".join(lines), encoding="utf-8")


def quality_summary(X, y, feature_names, target_names):
    counts = y.value_counts().sort_index()
    total = len(y)
    missing = int(X.isna().sum().sum())
    dup_rows = int(pd.concat([X, y.rename("target")], axis=1).duplicated().sum())
    zero_counts = (X == 0).sum()
    zero_counts = zero_counts[zero_counts > 0]
    non_numeric = [c for c in X.columns if not np.issubdtype(X[c].dtype, np.number)]

    lines = [
        "DATA QUALITY SUMMARY - Wisconsin Diagnostic Breast Cancer (WDBC)",
        "=" * 64,
        f"Rows (samples): {X.shape[0]}",
        f"Predictor columns: {X.shape[1]}",
        f"Total missing values: {missing}",
        f"Duplicate rows: {dup_rows}",
        f"Non-numeric predictors: {non_numeric if non_numeric else 'none'}",
        "",
        "Target mapping: 0 = malignant, 1 = benign",
        "Class counts:",
    ]
    for label, c in counts.items():
        lines.append(f"  {label} ({target_names[label]}): {c} ({c / total:.1%})")
    lines += [
        "",
        "Value ranges (min -> max) for key features:",
    ]
    for col in ["mean radius", "mean area", "mean smoothness", "worst area"]:
        lines.append(f"  {col}: {X[col].min():.4f} -> {X[col].max():.4f}")
    lines += [
        "",
        "Features containing exact zeros (kept as-is, no values altered):",
    ]
    if len(zero_counts):
        for col, c in zero_counts.items():
            lines.append(f"  {col}: {c} zeros")
    else:
        lines.append("  none")
    lines += [
        "",
        "Note: no rows were removed, imputed or rescaled in this step.",
    ]
    text = "\n".join(lines)
    (REPORT_DIR / "data_quality_summary.txt").write_text(text, encoding="utf-8")
    return text


def fig_class_distribution(y, target_names):
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar([target_names[i].capitalize() for i in counts.index], counts.values,
                  color=[COLORS[i] for i in counts.index])
    for b, c in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, c + 4, f"{c} ({c / len(y):.1%})",
                ha="center", fontweight="bold")
    ax.set_title("Class Distribution of Diagnosis (n = 569)")
    ax.set_xlabel("Diagnosis class")
    ax.set_ylabel("Number of samples")
    ax.set_ylim(0, counts.max() * 1.15)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)


def fig_feature_distributions(X, y):
    feats = ["mean radius", "mean texture", "mean area", "mean concave points"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, f in zip(axes.ravel(), feats):
        for label in [0, 1]:
            ax.hist(X.loc[y == label, f], bins=25, alpha=0.6,
                    color=COLORS[label], label=TARGET_MAPPING[label].capitalize())
        ax.set_title(f"Distribution of {f}")
        ax.set_xlabel(f)
        ax.set_ylabel("Frequency")
        ax.legend()
    fig.suptitle("Key Mean Features by Diagnosis Class", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_distributions_by_class.png", dpi=150)
    plt.close(fig)


def fig_correlation_heatmap(X):
    mean_cols = [c for c in X.columns if c.startswith("mean ")]
    corr = X[mean_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(mean_cols)))
    ax.set_yticks(range(len(mean_cols)))
    ax.set_xticklabels(mean_cols, rotation=60, ha="right")
    ax.set_yticklabels(mean_cols)
    for i in range(len(mean_cols)):
        for j in range(len(mean_cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Correlation Heatmap of the 10 Mean Features")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "correlation_heatmap_mean_features.png", dpi=150)
    plt.close(fig)


def fig_target_correlation(X, y):
    corr = X.corrwith(y).sort_values()
    top = pd.concat([corr.head(8), corr.tail(7)]) if len(corr) > 15 else corr
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values,
            color=["#d62728" if v < 0 else "#1f77b4" for v in top.values])
    ax.set_title("Features Most Correlated with Target (0 = malignant, 1 = benign)")
    ax.set_xlabel("Pearson correlation with target")
    ax.set_ylabel("Feature")
    ax.axvline(0, color="black", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "top_feature_target_correlation.png", dpi=150)
    plt.close(fig)


def main():
    X, y, feature_names, target_names = load_data()

    (REPORT_DIR / "feature_names.txt").write_text("\n".join(feature_names), encoding="utf-8")

    dd = build_data_dictionary(X)
    save_dictionary(dd)

    print(quality_summary(X, y, feature_names, target_names))

    fig_class_distribution(y, target_names)
    fig_feature_distributions(X, y)
    fig_correlation_heatmap(X)
    fig_target_correlation(X, y)

    print("\nSaved to reports/: data_dictionary.csv/.md, data_quality_summary.txt, "
          "feature_names.txt")
    print("Saved to reports/figures/:", sorted(p.name for p in FIG_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
