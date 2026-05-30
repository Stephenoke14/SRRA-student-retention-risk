"""
phase1_eda.py — Exploratory Data Analysis (UCI Dataset)
========================================================
Author      : Oke Stephen
Title       : Machine Learning Approaches for Student Retention Risk Assessment

"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    RANDOM_STATE, CV_FOLDS, UCI_DATA_PATH, UCI_DATA_SEP,
    OUTPUT_DIR, FIGURES_DIR, PALETTE, MPL_RC,
    AUTHOR, PROJECT
)

# Suppress only known harmless warnings; keep DeprecationWarnings visible
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ── Create output directories ─────────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ── Plot style ─────────────────────────────────────────────────────────────────
plt.rcParams.update(MPL_RC)
sns.set_palette(PALETTE)

# =============================================================================
# SECTION 1: DATA LOADING & INITIAL INSPECTION
# =============================================================================
print("\n" + "="*65)
print(f"  {PROJECT}")
print(f"  Author: {AUTHOR}")
print("="*65)
print("\n" + "="*65)
print("  SECTION 1: DATA LOADING & INITIAL INSPECTION")
print("="*65)

# Guard: inform user clearly if the dataset file is missing
if not os.path.exists(UCI_DATA_PATH):
    raise FileNotFoundError(
        f"\n[ERROR] UCI dataset not found at '{UCI_DATA_PATH}'.\n"
        "Download from: https://archive.ics.uci.edu/dataset/697\n"
        "Place the CSV in the 'data/' directory and rename to 'data.csv'.\n"
        "The file uses semicolon (;) as the separator."
    )

df = pd.read_csv(UCI_DATA_PATH, sep=UCI_DATA_SEP)

# Strip any stray whitespace from column names (defensive — seen in some exports)
df.columns = df.columns.str.strip()

print(f"\n✅  Dataset loaded successfully")
print(f"    Shape          : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"    Memory usage   : {df.memory_usage(deep=True).sum() / 1024:.1f} KB")

print("\n── Column names ──────────────────────────────────────────────────────")
for i, col in enumerate(df.columns):
    print(f"    [{i:02d}] {col}")

print("\n── Data types ────────────────────────────────────────────────────────")
print(df.dtypes.to_string())

print("\n── First 5 rows ──────────────────────────────────────────────────────")
print(df.head().to_string())

print("\n── Basic statistics ──────────────────────────────────────────────────")
print(df.describe().T.to_string())

# =============================================================================
# SECTION 2: TARGET VARIABLE ANALYSIS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 2: TARGET VARIABLE ANALYSIS")
print("="*65)

TARGET_COL = "Target"

class_counts = df[TARGET_COL].value_counts()
class_pct    = df[TARGET_COL].value_counts(normalize=True) * 100

print("\n── Original class distribution ───────────────────────────────────────")
for cls in class_counts.index:
    print(f"    {cls:<15} : {class_counts[cls]:>5,}  ({class_pct[cls]:>5.1f}%)")

# Binary collapse: Dropout=1, Graduate+Enrolled=0
df["Target_Binary"] = df[TARGET_COL].apply(lambda x: 1 if x == "Dropout" else 0)
binary_counts = df["Target_Binary"].value_counts()
binary_pct    = df["Target_Binary"].value_counts(normalize=True) * 100

print("\n── Binary target (Dropout=1, Non-Dropout=0) ──────────────────────────")
print(f"    Dropout     (1) : {binary_counts[1]:>5,}  ({binary_pct[1]:>5.1f}%)")
print(f"    Non-Dropout (0) : {binary_counts[0]:>5,}  ({binary_pct[0]:>5.1f}%)")

imbalance_ratio = binary_counts[0] / binary_counts[1]
print(f"\n    Imbalance ratio : {imbalance_ratio:.2f}:1  (Non-Dropout : Dropout)")
if imbalance_ratio > 1.5:
    print("    ⚠️  Class imbalance detected — SMOTE will be applied in Phase 2")

# ── Fig 1: Class distribution ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Target Variable Distribution", fontsize=14, fontweight="bold", y=1.01)

axes[0].bar(class_counts.index, class_counts.values,
            color=PALETTE[:3], edgecolor="white", linewidth=1.2)
axes[0].set_title("Original (3 Classes)", fontsize=12)
axes[0].set_xlabel("Class")
axes[0].set_ylabel("Count")
for bar, pct in zip(axes[0].patches, class_pct.values):
    axes[0].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 30,
                 f"{pct:.1f}%", ha="center", fontsize=10)

labels = ["Non-Dropout (0)", "Dropout (1)"]
axes[1].bar(labels, [binary_counts[0], binary_counts[1]],
            color=[PALETTE[1], PALETTE[2]], edgecolor="white", linewidth=1.2)
axes[1].set_title("Binary Target (Collapsed)", fontsize=12)
axes[1].set_xlabel("Class")
axes[1].set_ylabel("Count")
for bar, pct in zip(axes[1].patches, [binary_pct[0], binary_pct[1]]):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 30,
                 f"{pct:.1f}%", ha="center", fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig1_target_distribution.png"), bbox_inches="tight")
plt.close()
print(f"\n    📊 Figure saved → {FIGURES_DIR}/fig1_target_distribution.png")

# =============================================================================
# SECTION 3: MISSING VALUES AUDIT
# =============================================================================
print("\n" + "="*65)
print("  SECTION 3: MISSING VALUES AUDIT")
print("="*65)

missing     = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df  = pd.DataFrame({
    "Missing Count": missing,
    "Missing %":     missing_pct
}).sort_values("Missing %", ascending=False)

print("\n── Missing values summary ────────────────────────────────────────────")
if missing.sum() == 0:
    print("    ✅  No missing values found — dataset is complete")
else:
    print(missing_df[missing_df["Missing Count"] > 0].to_string())

# =============================================================================
# SECTION 4: FEATURE TYPE SEPARATION
# =============================================================================
print("\n" + "="*65)
print("  SECTION 4: FEATURE TYPE SEPARATION")
print("="*65)

EXCLUDE_COLS     = [TARGET_COL, "Target_Binary"]
feature_cols     = [c for c in df.columns if c not in EXCLUDE_COLS]
numerical_cols   = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()

print(f"\n    Numerical features   : {len(numerical_cols)}")
for c in numerical_cols:
    print(f"        • {c}")

print(f"\n    Categorical features : {len(categorical_cols)}")
for c in categorical_cols:
    print(f"        • {c}")

# =============================================================================
# SECTION 5: NUMERICAL FEATURE DISTRIBUTIONS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 5: NUMERICAL FEATURE DISTRIBUTIONS")
print("="*65)

stats = df[numerical_cols].describe().T[["mean", "std", "min", "50%", "max"]]
stats.columns = ["Mean", "Std", "Min", "Median", "Max"]
print("\n── Descriptive statistics ────────────────────────────────────────────")
print(stats.round(2).to_string())

# ── Fig 2: Histograms ─────────────────────────────────────────────────────────
n_cols = 4
n_rows = int(np.ceil(len(numerical_cols) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 3.5))
axes = axes.flatten()

for i, col in enumerate(numerical_cols):
    axes[i].hist(df[col].dropna(), bins=30, color=PALETTE[0],
                 edgecolor="white", alpha=0.85)
    axes[i].set_title(col, fontsize=8, fontweight="bold")
    axes[i].tick_params(labelsize=7)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Numerical Feature Distributions", fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig2_numerical_distributions.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Figure saved → {FIGURES_DIR}/fig2_numerical_distributions.png")

# =============================================================================
# SECTION 6: FEATURE–TARGET RELATIONSHIP
# =============================================================================
print("\n" + "="*65)
print("  SECTION 6: FEATURE–TARGET RELATIONSHIP")
print("="*65)

KEY_FEATURES = [
    "Curricular units 1st sem (approved)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (grade)",
    "Age at enrollment",
    "Admission grade",
]
KEY_FEATURES = [f for f in KEY_FEATURES if f in df.columns]

if KEY_FEATURES:
    n_cols = 3
    n_rows = int(np.ceil(len(KEY_FEATURES) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 4))
    axes = axes.flatten()

    for i, col in enumerate(KEY_FEATURES):
        dropout_vals    = df[df["Target_Binary"] == 1][col].dropna()
        nondropout_vals = df[df["Target_Binary"] == 0][col].dropna()
        axes[i].hist(nondropout_vals, bins=25, alpha=0.65,
                     color=PALETTE[1], label="Non-Dropout", edgecolor="white")
        axes[i].hist(dropout_vals, bins=25, alpha=0.65,
                     color=PALETTE[2], label="Dropout", edgecolor="white")
        axes[i].set_title(col, fontsize=9, fontweight="bold")
        axes[i].legend(fontsize=8)
        axes[i].tick_params(labelsize=8)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Key Feature Distributions by Dropout Status",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_feature_vs_target.png"), bbox_inches="tight")
    plt.close()
    print(f"    📊 Figure saved → {FIGURES_DIR}/fig3_feature_vs_target.png")

# =============================================================================
# SECTION 7: CORRELATION ANALYSIS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 7: CORRELATION ANALYSIS")
print("="*65)

corr_matrix = df[numerical_cols + ["Target_Binary"]].corr()
target_corr = corr_matrix["Target_Binary"].drop("Target_Binary").sort_values()

print("\n── Feature correlations with Dropout (Target_Binary) ─────────────────")
print("  Strongest POSITIVE correlations (higher value → more dropout):")
print(target_corr.tail(8).round(3).to_string())
print("\n  Strongest NEGATIVE correlations (higher value → less dropout):")
print(target_corr.head(8).round(3).to_string())

top_features = target_corr.abs().sort_values(ascending=False).head(15).index.tolist()
top_features = top_features + ["Target_Binary"]
corr_subset  = df[top_features].corr()

fig, ax = plt.subplots(figsize=(14, 11))
mask = np.triu(np.ones_like(corr_subset, dtype=bool))
sns.heatmap(corr_subset, mask=mask, annot=True, fmt=".2f",
            cmap="RdYlGn", center=0, ax=ax,
            annot_kws={"size": 7}, linewidths=0.4,
            cbar_kws={"shrink": 0.8})
ax.set_title("Correlation Heatmap — Top 15 Features + Target",
             fontsize=13, fontweight="bold", pad=15)
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig4_correlation_heatmap.png"), bbox_inches="tight")
plt.close()
print(f"\n    📊 Figure saved → {FIGURES_DIR}/fig4_correlation_heatmap.png")

# =============================================================================
# SECTION 8: CATEGORICAL FEATURE ANALYSIS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 8: CATEGORICAL FEATURE ANALYSIS")
print("="*65)

binary_flag_cols = [c for c in ["Scholarship holder", "Gender", "Debtor",
                                "Tuition fees up to date", "International",
                                "Displaced"] if c in df.columns]

if binary_flag_cols:
    print("\n── Binary flag feature distributions ─────────────────────────────────")
    for col in binary_flag_cols:
        counts = df[col].value_counts()
        print(f"\n    {col}:")
        for val, cnt in counts.items():
            pct = cnt / len(df) * 100
            print(f"        {val} → {cnt:,} ({pct:.1f}%)")

    n_cols = 3
    n_rows = int(np.ceil(len(binary_flag_cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 4.5))
    axes = axes.flatten()

    for i, col in enumerate(binary_flag_cols):
        dropout_rate = df.groupby(col)["Target_Binary"].mean() * 100
        bars = axes[i].bar(dropout_rate.index.astype(str),
                           dropout_rate.values,
                           color=PALETTE[:len(dropout_rate)],
                           edgecolor="white", linewidth=1.2)
        axes[i].set_title(f"Dropout Rate by\n{col}", fontsize=9, fontweight="bold")
        axes[i].set_ylabel("Dropout Rate (%)")
        axes[i].set_ylim(0, 100)
        for bar, val in zip(bars, dropout_rate.values):
            axes[i].text(bar.get_x() + bar.get_width()/2,
                         bar.get_height() + 1.5,
                         f"{val:.1f}%", ha="center", fontsize=9)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Dropout Rate by Categorical Features",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig5_categorical_dropout_rates.png"),
                bbox_inches="tight")
    plt.close()
    print(f"\n    📊 Figure saved → {FIGURES_DIR}/fig5_categorical_dropout_rates.png")

# =============================================================================
# SECTION 9: EDA SUMMARY & METHODOLOGY DECISIONS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 9: EDA SUMMARY & METHODOLOGY DECISIONS")
print("="*65)

print(f"""
┌───────────────────────────────────────────────────────────────────┐
│                    EDA SUMMARY REPORT                             │
│                    Author: {AUTHOR:<32}                           │
├───────────────────────────────────────────────────────────────────┤
│  Dataset          : UCI Student Dropout & Academic Success        │
│  Total Records    : {df.shape[0]:,}                               │
│  Total Features   : {df.shape[1] - 2} (excluding target columns)  │
│  Numerical        : {len(numerical_cols)}                         │
│  Categorical      : {len(categorical_cols)}                       │
│  Missing Values   : {int(missing.sum())} (dataset complete)       │
├───────────────────────────────────────────────────────────────────┤
│                CLASS DISTRIBUTION (BINARY)                        │
│  Non-Dropout (0)  : {binary_counts[0]:>5,} ({binary_pct[0]:.1f}%) │
│  Dropout (1)      : {binary_counts[1]:>5,} ({binary_pct[1]:.1f}%) │
│  Imbalance Ratio  : {imbalance_ratio:.2f}:1                       │
└───────────────────────────────────────────────────────────────────┘
""")

# ── Save outputs ──────────────────────────────────────────────────────────────
top_corr_features = target_corr.abs().sort_values(ascending=False).head(20)
top_corr_features.to_csv(
    os.path.join(OUTPUT_DIR, "top_correlated_features.csv"),
    header=["Abs_Correlation_with_Target"]
)
print(f"    📄 Top correlated features saved → {OUTPUT_DIR}/top_correlated_features.csv")

# NOTE: data_processed_phase1.csv is in .gitignore — it contains derived student data
df.to_csv(os.path.join(OUTPUT_DIR, "data_processed_phase1.csv"), index=False)
print(f"    💾 Processed dataset saved → {OUTPUT_DIR}/data_processed_phase1.csv")

print("\n" + "="*65)
print("  ✅  PHASE 1 COMPLETE — All outputs saved to /outputs folder")
print("  ➡️  NEXT: phase2_modelling.py")
print("="*65 + "\n")
