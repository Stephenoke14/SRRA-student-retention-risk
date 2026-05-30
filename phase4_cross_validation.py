"""
phase4_cross_validation.py — Cross-Dataset Validation & Generalisation Testing
===============================================================================
Author      : Oke Stephen
Institution : Ulster University
Module      : COM748 — Masters Research Project
Title       : Machine Learning Approaches for Student Retention Risk Assessment
Year        : 2024–2025

Performs:
  - Rebuilds tuned models from Phase 3 hyperparameters
  - Loads and preprocesses OULAD dataset (studentInfo + studentAssessment)
  - In-domain evaluation on OULAD (train/test on OULAD)
  - Cross-dataset evaluation (UCI-trained models applied to OULAD via semantic mapping)
  - Ranking consistency analysis across both datasets
  - Cross-dataset visualisations: ROC curves, confusion matrices,
    performance comparison bar charts

Prerequisites : phase1, phase2, phase3 must have been run first
Run order     : phase1 → phase2 → phase3 → phase4
Usage         : python phase4_cross_validation.py
Outputs       : outputs/figures/fig21–fig25_*.png,
                outputs/phase4_cross_dataset_results.csv
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model     import LogisticRegression
from sklearn.tree             import DecisionTreeClassifier
from sklearn.ensemble         import RandomForestClassifier
from sklearn.preprocessing    import StandardScaler, LabelEncoder
from sklearn.model_selection  import (StratifiedKFold, train_test_split,
                                      cross_validate)
from sklearn.metrics          import (accuracy_score, precision_score,
                                      recall_score, f1_score, roc_auc_score,
                                      confusion_matrix, roc_curve,
                                      ConfusionMatrixDisplay)
from imblearn.over_sampling   import SMOTE
from scipy.stats              import wilcoxon
from xgboost                  import XGBClassifier

from config import (
    RANDOM_STATE, TEST_SIZE, CV_FOLDS,
    OUTPUT_DIR, FIGURES_DIR, PALETTE, MODEL_COLORS, DATASET_COLORS, MPL_RC,
    OULAD_INFO_PATH, OULAD_ASMT_PATH, SCORING,
    AUTHOR, PROJECT
)

warnings.filterwarnings("ignore")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
plt.rcParams.update(MPL_RC)

# =============================================================================
# SECTION 1: LOAD UCI DATA & REBUILD TUNED MODELS
# =============================================================================
print("\n" + "="*65)
print(f"  {PROJECT}")
print(f"  Author: {AUTHOR}")
print("="*65)
print("\n" + "="*65)
print("  SECTION 1: REBUILD TUNED MODELS FROM UCI (PHASE 3)")
print("="*65)

_phase1_out = os.path.join(OUTPUT_DIR, "data_processed_phase1.csv")
_hp_path    = os.path.join(OUTPUT_DIR, "best_hyperparameters.json")

for path, desc in [(_phase1_out, "Phase 1 output"), (_hp_path, "Phase 3 hyperparameters")]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\n[ERROR] {desc} not found at '{path}'.\n"
            "Ensure all previous phases have been run in order."
        )

df_uci = pd.read_csv(_phase1_out)
y_uci  = df_uci["Target_Binary"].values
# Drop both the binary target and the original string Target column if present
drop_uci = [c for c in ["Target_Binary", "Target"] if c in df_uci.columns]
X_uci  = df_uci.drop(columns=drop_uci)
feat_uci = list(X_uci.columns)

print(f"\n    UCI dataset    : {X_uci.shape[0]:,} samples × {X_uci.shape[1]} features")

with open(_hp_path) as f:
    hp = json.load(f)
print("    Loaded Phase 3 hyperparameters for all 4 models")

lrp  = hp["Logistic Regression"]
dtp  = hp["Decision Tree"]
rfp  = hp["Random Forest"]
xgbp = hp["XGBoost"]

# Build model objects
def build_models():
    return {
        "Logistic Regression": LogisticRegression(
            C=lrp["C"], penalty=lrp["penalty"], solver="liblinear",
            max_iter=2000, random_state=RANDOM_STATE, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(
            **{k: v for k, v in dtp.items()}, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            **{k: v for k, v in rfp.items()}, random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(
            **{k: v for k, v in xgbp.items()},
            random_state=RANDOM_STATE, eval_metric="logloss",
            use_label_encoder=False, verbosity=0),
    }

# Train/test split + SMOTE on full UCI
X_uci_train, X_uci_test, y_uci_train, y_uci_test = train_test_split(
    X_uci, y_uci, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_uci)

smote_uci = SMOTE(random_state=RANDOM_STATE)
X_uci_sm, y_uci_sm = smote_uci.fit_resample(X_uci_train, y_uci_train)

scaler_uci = StandardScaler()
X_uci_sm_scaled   = scaler_uci.fit_transform(X_uci_sm)
X_uci_test_scaled = scaler_uci.transform(X_uci_test)

print(f"    UCI train (post-SMOTE): {len(X_uci_sm):,} | UCI test: {len(X_uci_test):,}")

# Train on full UCI — cache predictions immediately to avoid overwrite
trained_uci   = {}
uci_test_cache = {}   # cache proba + pred right after training

uci_models = build_models()
for name, model in uci_models.items():
    X_tr = X_uci_sm_scaled if name == "Logistic Regression" else X_uci_sm
    X_te = X_uci_test_scaled if name == "Logistic Regression" else X_uci_test
    model.fit(X_tr, y_uci_sm)
    trained_uci[name] = model
    uci_test_cache[name] = {
        "y_pred" : model.predict(X_te),
        "y_proba": model.predict_proba(X_te)[:, 1],
    }
    print(f"    ✅  {name} trained on UCI")

print("    ✅  UCI test probabilities and predictions cached for all 4 models")

# =============================================================================
# SECTION 2: OULAD DATA LOADING & PREPROCESSING
# =============================================================================
print("\n" + "="*65)
print("  SECTION 2: OULAD DATA LOADING & PREPROCESSING")
print("="*65)

info_path = OULAD_INFO_PATH
asmt_path = OULAD_ASMT_PATH

for path, desc in [(info_path, "studentInfo.csv"), (asmt_path, "studentAssessment.csv")]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\n[ERROR] {desc} not found at '{path}'.\n"
            "Place OULAD files in the oulad_data/ folder."
        )

df_info = pd.read_csv(info_path)
print(f"\n    studentInfo loaded  : {df_info.shape[0]:,} rows × {df_info.shape[1]} cols")
print(f"    final_result distribution:\n{df_info['final_result'].value_counts().to_string()}")

# Binary target: Withdrawn = 1 (dropout), all others = 0
df_info["Target_Binary"] = (df_info["final_result"] == "Withdrawn").astype(int)
print(f"\n    Binary target — Withdrawn(1): "
      f"{df_info['Target_Binary'].sum():,} ({df_info['Target_Binary'].mean()*100:.1f}%)")

# Load and aggregate assessment data
df_asmt = pd.read_csv(asmt_path)
print(f"\n    studentAssessment loaded: {df_asmt.shape[0]:,} rows × {df_asmt.shape[1]} cols")

df_asmt["score"] = pd.to_numeric(df_asmt["score"], errors="coerce").fillna(0)

# Aggregate per student only (studentAssessment lacks module/presentation columns)
asmt_agg = df_asmt.groupby("id_student").agg(
    mean_score      = ("score", "mean"),
    max_score       = ("score", "max"),
    min_score       = ("score", "min"),
    std_score       = ("score", lambda x: x.std() if len(x) > 1 else 0),
    num_assessments = ("score", "count"),
    num_zero_scores = ("score", lambda x: (x == 0).sum()),
    submission_rate = ("score", lambda x: (x > 0).mean()),
).reset_index()
asmt_agg["std_score"] = asmt_agg["std_score"].fillna(0)

print(f"\n    Assessment aggregates computed for {asmt_agg['id_student'].nunique():,} unique students")

df_oulad = df_info.merge(asmt_agg, on="id_student", how="left")

for col in ["mean_score", "max_score", "min_score", "std_score",
            "num_assessments", "num_zero_scores", "submission_rate"]:
    df_oulad[col] = df_oulad[col].fillna(0)

print(f"    Merged dataset shape: {df_oulad.shape[0]:,} × {df_oulad.shape[1]}")

# =============================================================================
# SECTION 3: OULAD FEATURE ENGINEERING
# =============================================================================
print("\n" + "="*65)
print("  SECTION 3: OULAD FEATURE ENGINEERING")
print("="*65)

# Encode categorical columns
cat_cols = ["code_module", "code_presentation", "gender", "region",
            "highest_education", "imd_band", "age_band", "disability"]
cat_cols = [c for c in cat_cols if c in df_oulad.columns]

print(f"\n    Encoding {len(cat_cols)} categorical columns: {cat_cols}")
le = LabelEncoder()
for col in cat_cols:
    df_oulad[col] = df_oulad[col].astype(str)
    df_oulad[col] = le.fit_transform(df_oulad[col])

# Drop non-feature columns
drop_cols = ["id_student", "final_result", "Target_Binary"]
drop_cols = [c for c in drop_cols if c in df_oulad.columns]

X_oulad_full = df_oulad.drop(columns=drop_cols)
y_oulad      = df_oulad["Target_Binary"].values
feat_oulad   = list(X_oulad_full.columns)

# Fill any remaining NaN
X_oulad_full = X_oulad_full.fillna(X_oulad_full.median(numeric_only=True))

print(f"\n    OULAD features : {len(feat_oulad)}")
print(f"    OULAD samples  : {len(y_oulad):,}")
print(f"    Target balance : Withdrawn={y_oulad.sum():,} ({y_oulad.mean()*100:.1f}%)")

# ── Fig 21: OULAD distribution ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("OULAD Dataset — Target Distribution", fontsize=14, fontweight="bold")

orig_counts = df_info["final_result"].value_counts()
colors_orig = ["#4C72B0", "#55A868", "#DD8452", "#C44E52"]
axes[0].bar(orig_counts.index, orig_counts.values,
            color=colors_orig[:len(orig_counts)], edgecolor="white")
axes[0].set_title("Original 4-Class Distribution")
axes[0].set_xlabel("Final Result")
axes[0].set_ylabel("Count")
for i, (idx, v) in enumerate(orig_counts.items()):
    axes[0].text(i, v + 50, f"{v/len(df_info)*100:.1f}%", ha="center", fontsize=9)

bin_labels = ["Non-Withdrawn (0)", "Withdrawn (1)"]
bin_counts = [int((y_oulad == 0).sum()), int((y_oulad == 1).sum())]
axes[1].bar(bin_labels, bin_counts, color=["#55A868", "#DD8452"], edgecolor="white")
axes[1].set_title("Binary Target (Collapsed)")
axes[1].set_ylabel("Count")
for i, v in enumerate(bin_counts):
    axes[1].text(i, v + 100, f"{v/len(y_oulad)*100:.1f}%", ha="center", fontsize=9)

plt.tight_layout()
_p = os.path.join(FIGURES_DIR, "fig21_oulad_distribution.png")
plt.savefig(_p, bbox_inches="tight", dpi=150)
plt.close()
print(f"    📊 Saved → {_p}")

# ── Fig 22: Dataset comparison ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Dataset Comparison: UCI vs OULAD", fontsize=14, fontweight="bold")

datasets = ["UCI", "OULAD"]
samples  = [len(y_uci), len(y_oulad)]
dropout_pct = [y_uci.mean()*100, y_oulad.mean()*100]
n_features  = [len(feat_uci), len(feat_oulad)]
colors_ds   = ["#4C72B0", "#55A868"]

for ax, vals, title, ylabel in zip(
    axes,
    [samples, dropout_pct, n_features],
    ["Total Samples", "Dropout Prevalence (%)", "Feature Count"],
    ["Count", "Percentage (%)", "Number of Features"]
):
    bars = ax.bar(datasets, vals, color=colors_ds, edgecolor="white")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    for bar, v in zip(bars, vals):
        label = f"{v:,.0f}" if v > 100 else f"{v:.1f}%"
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.01,
                label, ha="center", fontsize=10)

plt.tight_layout()
_p = os.path.join(FIGURES_DIR, "fig22_dataset_comparison.png")
plt.savefig(_p, bbox_inches="tight", dpi=150)
plt.close()
print(f"    📊 Saved → {_p}")

# =============================================================================
# SECTION 4: IN-DOMAIN OULAD EVALUATION
# =============================================================================
print("\n" + "="*65)
print("  SECTION 4: IN-DOMAIN OULAD EVALUATION")
print("="*65)

X_ol_train, X_ol_test, y_ol_train, y_ol_test = train_test_split(
    X_oulad_full, y_oulad,
    test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_oulad)

smote_ol = SMOTE(random_state=RANDOM_STATE)
X_ol_sm, y_ol_sm = smote_ol.fit_resample(X_ol_train, y_ol_train)

scaler_ol         = StandardScaler()
X_ol_sm_scaled    = scaler_ol.fit_transform(X_ol_sm)
X_ol_test_scaled  = scaler_ol.transform(X_ol_test)

oulad_models = build_models()
test_results_oulad = {}

for name, model in oulad_models.items():
    X_tr = X_ol_sm_scaled if name == "Logistic Regression" else X_ol_sm
    X_te = X_ol_test_scaled if name == "Logistic Regression" else X_ol_test
    model.fit(X_tr, y_ol_sm)

    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]
    test_results_oulad[name] = {
        "Accuracy" : accuracy_score(y_ol_test, y_pred),
        "Precision": precision_score(y_ol_test, y_pred, zero_division=0),
        "Recall"   : recall_score(y_ol_test, y_pred, zero_division=0),
        "F1"       : f1_score(y_ol_test, y_pred, zero_division=0),
        "ROC-AUC"  : roc_auc_score(y_ol_test, y_proba),
        "y_pred"   : y_pred,
        "y_proba"  : y_proba,
    }
    print(f"    ✅  {name} — OULAD F1: {test_results_oulad[name]['F1']:.4f}  "
          f"AUC: {test_results_oulad[name]['ROC-AUC']:.4f}")

# =============================================================================
# SECTION 5: CROSS-DATASET EVALUATION (UCI → OULAD)
# =============================================================================
print("\n" + "="*65)
print("  SECTION 5: CROSS-DATASET EVALUATION (UCI → OULAD)")
print("="*65)

# ── Step 1: Check for exact common feature names ──────────────────────────────
common_feats = sorted(list(set(feat_uci) & set(feat_oulad)))
print(f"\n    Common features (UCI ∩ OULAD): {len(common_feats)}")

# ── Step 2: Fall back to semantic mapping when no exact overlap ───────────────
if len(common_feats) == 0:
    print("\n    ⚠️  No identical feature names — using semantic mapping instead.")

    # Maps UCI feature → conceptually equivalent OULAD feature
    # Each OULAD target is used at most once (deduplicated below)
    semantic_map = {
        "Age at enrollment"                    : "age_band",
        "Gender"                               : "gender",
        "Scholarship holder"                   : "imd_band",
        "Curricular units 1st sem (approved)"  : "submission_rate",
        "Curricular units 2nd sem (approved)"  : "num_assessments",
        "Curricular units 1st sem (grade)"     : "mean_score",
        "Curricular units 2nd sem (grade)"     : "max_score",
        "Admission grade"                      : "std_score",
        "Debtor"                               : "num_zero_scores",
    }

    seen_oulad = set()
    uci_final, oulad_final = [], []
    for uci_col, oulad_col in semantic_map.items():
        if (uci_col in feat_uci
                and oulad_col in feat_oulad
                and oulad_col not in seen_oulad):
            uci_final.append(uci_col)
            oulad_final.append(oulad_col)
            seen_oulad.add(oulad_col)

    print(f"\n    Semantic mapping — {len(uci_final)} aligned feature pairs:")
    for u, o in zip(uci_final, oulad_final):
        print(f"        UCI: {u:<45} ↔  OULAD: {o}")

    # Subset both datasets to the mapped columns
    X_uci_mapped   = X_uci[uci_final].copy()
    X_oulad_mapped = X_oulad_full[oulad_final].copy()
    X_oulad_mapped.columns = uci_final   # rename OULAD cols to UCI names

else:
    print(f"\n    Using {len(common_feats)} exact shared features:")
    for f in common_feats:
        print(f"        • {f}")
    X_uci_mapped   = X_uci[common_feats].copy()
    X_oulad_mapped = X_oulad_full[common_feats].copy()

# ── Step 3: Resample + scale on the mapped UCI training features ───────────────
smote_cross          = SMOTE(random_state=RANDOM_STATE)
X_uci_m_sm, y_uci_m_sm = smote_cross.fit_resample(X_uci_mapped, y_uci)

scaler_cross             = StandardScaler()
X_uci_m_sm_scaled        = scaler_cross.fit_transform(X_uci_m_sm)
X_oulad_mapped_scaled    = scaler_cross.transform(X_oulad_mapped)

print(f"\n    UCI (mapped, post-SMOTE): {len(X_uci_m_sm):,} | "
      f"OULAD (mapped): {len(X_oulad_mapped):,}")

# ── Step 4: Retrain each model on mapped UCI features, predict on OULAD ────────
cross_results = {}
cross_models  = build_models()

for name, model in cross_models.items():
    X_tr = X_uci_m_sm_scaled if name == "Logistic Regression" else X_uci_m_sm
    X_te = X_oulad_mapped_scaled if name == "Logistic Regression" else X_oulad_mapped

    model.fit(X_tr, y_uci_m_sm)

    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]

    cross_results[name] = {
        "Accuracy" : accuracy_score(y_oulad, y_pred),
        "Precision": precision_score(y_oulad, y_pred, zero_division=0),
        "Recall"   : recall_score(y_oulad, y_pred, zero_division=0),
        "F1"       : f1_score(y_oulad, y_pred, zero_division=0),
        "ROC-AUC"  : roc_auc_score(y_oulad, y_proba),
        "y_pred"   : y_pred,
        "y_proba"  : y_proba,
    }
    print(f"    ✅  {name} — Cross F1: {cross_results[name]['F1']:.4f}  "
          f"AUC: {cross_results[name]['ROC-AUC']:.4f}")

# =============================================================================
# SECTION 6: VISUALISATIONS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 6: CROSS-DATASET VISUALISATIONS")
print("="*65)

model_names = list(trained_uci.keys())
metrics     = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

# Collect UCI in-domain results from cache
uci_results = {}
for name in model_names:
    cache = uci_test_cache[name]
    uci_results[name] = {
        "Accuracy" : accuracy_score(y_uci_test, cache["y_pred"]),
        "Precision": precision_score(y_uci_test, cache["y_pred"], zero_division=0),
        "Recall"   : recall_score(y_uci_test, cache["y_pred"], zero_division=0),
        "F1"       : f1_score(y_uci_test, cache["y_pred"], zero_division=0),
        "ROC-AUC"  : roc_auc_score(y_uci_test, cache["y_proba"]),
        "y_pred"   : cache["y_pred"],
        "y_proba"  : cache["y_proba"],
    }

# ── Fig 23: Cross-dataset performance comparison ──────────────────────────────
fig, axes = plt.subplots(1, 5, figsize=(22, 6))
fig.suptitle("Cross-Dataset Performance Comparison", fontsize=14, fontweight="bold")

scenario_colors = {"UCI (in-domain)": "#4C72B0",
                   "OULAD (in-domain)": "#55A868",
                   "UCI→OULAD (cross)": "#9B59B6"}
x     = np.arange(len(model_names))
width = 0.25

for ax_i, metric in enumerate(metrics):
    ax = axes[ax_i]
    uci_vals   = [uci_results[m][metric] for m in model_names]
    oulad_vals = [test_results_oulad[m][metric] for m in model_names]
    cross_vals = [cross_results[m][metric] for m in model_names]

    ax.bar(x - width,   uci_vals,   width, label="UCI (in-domain)",   color=scenario_colors["UCI (in-domain)"],   alpha=0.85)
    ax.bar(x,           oulad_vals, width, label="OULAD (in-domain)", color=scenario_colors["OULAD (in-domain)"], alpha=0.85)
    ax.bar(x + width,   cross_vals, width, label="UCI→OULAD (cross)", color=scenario_colors["UCI→OULAD (cross)"], alpha=0.85)

    ax.set_title(metric, fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" ", "\n") for m in model_names], fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score" if ax_i == 0 else "")
    if ax_i == 4:
        ax.legend(fontsize=7, loc="lower right")

plt.tight_layout()
_p = os.path.join(FIGURES_DIR, "fig23_cross_dataset_comparison.png")
plt.savefig(_p, bbox_inches="tight", dpi=150)
plt.close()
print(f"    📊 Saved → {_p}")

# ── Fig 24: ROC curves UCI vs OULAD ──────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("ROC Curves: UCI vs OULAD — All Models", fontsize=14, fontweight="bold")

line_colors = {"Logistic Regression": "#4C72B0", "Decision Tree": "#DD8452",
               "Random Forest": "#55A868", "XGBoost": "#9B59B6"}

for ax, (res_dict, y_true, title) in zip(
    axes,
    [(uci_results, y_uci_test, "UCI Dataset"),
     (test_results_oulad, y_ol_test, "OULAD Dataset")]
):
    for name in model_names:
        fpr, tpr, _ = roc_curve(y_true, res_dict[name]["y_proba"])
        auc_val = roc_auc_score(y_true, res_dict[name]["y_proba"])
        ax.plot(fpr, tpr, color=line_colors[name], lw=2,
                label=f"{name} (AUC={auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])

plt.tight_layout()
_p = os.path.join(FIGURES_DIR, "fig24_roc_uci_vs_oulad.png")
plt.savefig(_p, bbox_inches="tight", dpi=150)
plt.close()
print(f"    📊 Saved → {_p}")

# ── Fig 25: Confusion matrices UCI vs OULAD (Random Forest) ──────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Random Forest — Confusion Matrices: UCI vs OULAD",
             fontsize=14, fontweight="bold")

cm_configs = [
    (y_uci_test,  uci_results["Random Forest"]["y_pred"],
     uci_results["Random Forest"]["F1"],  "UCI", "Blues"),
    (y_ol_test,   test_results_oulad["Random Forest"]["y_pred"],
     test_results_oulad["Random Forest"]["F1"], "OULAD", "Greens"),
]

for ax, (y_t, y_p, f1_val, label, cmap) in zip(axes, cm_configs):
    cm = confusion_matrix(y_t, y_p)
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, ax=ax,
                xticklabels=["Non-Dropout", "Dropout"],
                yticklabels=["Non-Dropout", "Dropout"],
                cbar=False, linewidths=0.5)
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    ax.set_title(f"{label}  —  F1: {f1_val:.4f}", fontweight="bold")

plt.tight_layout()
_p = os.path.join(FIGURES_DIR, "fig25_cm_uci_vs_oulad.png")
plt.savefig(_p, bbox_inches="tight", dpi=150)
plt.close()
print(f"    📊 Saved → {_p}")

# =============================================================================
# SECTION 7: RANKING CONSISTENCY ANALYSIS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 7: RANKING CONSISTENCY ANALYSIS")
print("="*65)

uci_rank   = sorted(model_names, key=lambda m: uci_results[m]["F1"],   reverse=True)
oulad_rank = sorted(model_names, key=lambda m: test_results_oulad[m]["F1"], reverse=True)

print(f"\n    UCI ranking   : {' > '.join(uci_rank)}")
print(f"    OULAD ranking : {' > '.join(oulad_rank)}")

rank_agreement = sum(u == o for u, o in zip(uci_rank, oulad_rank))
print(f"\n    Positional agreement: {rank_agreement}/{len(model_names)} models in same rank position")

# =============================================================================
# SECTION 8: SAVE RESULTS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 8: SAVE RESULTS")
print("="*65)

rows = []
for name in model_names:
    for scenario, res_d in [("UCI (in-domain)",   uci_results),
                             ("OULAD (in-domain)", test_results_oulad),
                             ("UCI→OULAD (cross)", cross_results)]:
        row = {"Model": name, "Scenario": scenario}
        row.update({k: round(res_d[name][k], 4) for k in metrics})
        rows.append(row)

df_results = pd.DataFrame(rows)
_out = os.path.join(OUTPUT_DIR, "phase4_cross_dataset_results.csv")
df_results.to_csv(_out, index=False)
print(f"    📄 Results saved → {_out}")
print(df_results.to_string(index=False))

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print(f"""
{"="*65}
  ✅  PHASE 4 COMPLETE
{"="*65}
  New outputs saved to /outputs:
    figures/fig21_oulad_distribution.png    ← OULAD class distribution
    figures/fig22_dataset_comparison.png    ← UCI vs OULAD statistics
    figures/fig23_cross_dataset_comparison  ← 3-scenario performance chart
    figures/fig24_roc_uci_vs_oulad.png      ← ROC curves for both datasets
    figures/fig25_cm_uci_vs_oulad.png       ← Confusion matrices comparison
    phase4_cross_dataset_results.csv        ← Full cross-dataset table

  KEY FINDING:
    UCI ranking   : {' > '.join(uci_rank)}
    OULAD ranking : {' > '.join(oulad_rank)}
    Consistency   : {rank_agreement}/{len(model_names)} models maintained same rank

  ➡️  Pipeline complete — all 4 phases done.
{"="*65}
""")
