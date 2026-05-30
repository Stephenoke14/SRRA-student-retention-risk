"""
phase2_modelling.py — Baseline Modelling (UCI Dataset)
=======================================================
Author      : Oke Stephen
Title       : Machine Learning Approaches for Student Retention Risk Assessment

Prerequisites : phase1_eda.py must have been run successfully first
Run order     : phase1 → phase2 → phase3 → phase4
Usage         : python phase2_modelling.py
Outputs       : outputs/figures/fig6–fig13_*.png, outputs/*.csv
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier, plot_tree
from sklearn.ensemble        import RandomForestClassifier
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate
from sklearn.metrics         import (accuracy_score, precision_score, recall_score,
                                     f1_score, roc_auc_score, confusion_matrix,
                                     roc_curve, ConfusionMatrixDisplay)
from imblearn.over_sampling  import SMOTE
from scipy.stats             import wilcoxon

from config import (
    RANDOM_STATE, TEST_SIZE, CV_FOLDS,
    OUTPUT_DIR, FIGURES_DIR, PALETTE, MODEL_COLORS, MPL_RC, SCORING,
    SHAP_SAMPLE_N, AUTHOR, PROJECT
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
plt.rcParams.update(MPL_RC)

# =============================================================================
# SECTION 1: LOAD & PREPARE DATA
# =============================================================================
print("\n" + "="*65)
print(f"  {PROJECT}")
print(f"  Author: {AUTHOR}")
print("="*65)
print("\n" + "="*65)
print("  SECTION 1: LOAD & PREPARE DATA")
print("="*65)

_phase1_out = os.path.join(OUTPUT_DIR, "data_processed_phase1.csv")
if not os.path.exists(_phase1_out):
    raise FileNotFoundError(
        f"\n[ERROR] Phase 1 output not found at '{_phase1_out}'.\n"
        "Run phase1_eda.py first."
    )

df = pd.read_csv(_phase1_out)
df.columns = df.columns.str.strip()

TARGET     = "Target_Binary"
DROP_COLS  = ["Target", "Target_Binary"]
feature_cols = [c for c in df.columns if c not in DROP_COLS]

X = df[feature_cols].copy()
y = df[TARGET].copy()

print(f"\n    Features : {X.shape[1]}")
print(f"    Samples  : {X.shape[0]:,}")
print(f"    Target   : {y.value_counts().to_dict()}")

# =============================================================================
# SECTION 2: TRAIN / TEST SPLIT (80/20, STRATIFIED)
# =============================================================================
print("\n" + "="*65)
print("  SECTION 2: TRAIN / TEST SPLIT (80/20 STRATIFIED)")
print("="*65)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"\n    Train set : {X_train.shape[0]:,} samples "
      f"| Dropout: {y_train.sum():,} ({y_train.mean()*100:.1f}%)")
print(f"    Test set  : {X_test.shape[0]:,} samples "
      f"| Dropout: {y_test.sum():,} ({y_test.mean()*100:.1f}%)")

# =============================================================================
# SECTION 3: SMOTE — CLASS IMBALANCE CORRECTION (TRAIN SET ONLY)
# =============================================================================
print("\n" + "="*65)
print("  SECTION 3: SMOTE — CLASS IMBALANCE CORRECTION")
print("="*65)

# SMOTE applied ONLY to training data to prevent data leakage
smote = SMOTE(random_state=RANDOM_STATE)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print(f"\n    Before SMOTE → Dropout: {y_train.sum():,} | "
      f"Non-Dropout: {(y_train==0).sum():,}")
print(f"    After  SMOTE → Dropout: {y_train_sm.sum():,} | "
      f"Non-Dropout: {(y_train_sm==0).sum():,}")
print(f"    ✅  Training set balanced — total samples: {len(y_train_sm):,}")

# Scaler fitted on SMOTE-resampled training data only (no test data leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_sm)
X_test_scaled  = scaler.transform(X_test)

# =============================================================================
# SECTION 4: MODEL DEFINITIONS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 4: MODEL DEFINITIONS")
print("="*65)

# NOTE: These are intentional pre-tuning baselines. Hyperparameter tuning
# with GridSearchCV / RandomizedSearchCV is conducted in phase3_advanced.py.
models = {
    "Logistic Regression": LogisticRegression(
        C=1.0,                      # default regularisation — tuned in Phase 3
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight="balanced"     # belt-and-braces alongside SMOTE
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,                # prevents overfitting — tuned in Phase 3
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,           # sufficient for stable importance estimates
        max_depth=10,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
}

print("\n    Models configured:")
for name in models:
    print(f"        • {name}")

# =============================================================================
# SECTION 5: STRATIFIED 10-FOLD CROSS-VALIDATION
# =============================================================================
print("\n" + "="*65)
print("  SECTION 5: STRATIFIED 10-FOLD CROSS-VALIDATION")
print("="*65)

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

cv_results = {}
for name, model in models.items():
    # Logistic Regression uses scaled data; trees use raw SMOTE data
    X_cv = X_train_scaled if name == "Logistic Regression" else X_train_sm

    scores = cross_validate(model, X_cv, y_train_sm, cv=cv,
                            scoring=SCORING, return_train_score=False)
    cv_results[name] = scores

    print(f"\n    ── {name} ──────────────────────────────────────")
    for metric in SCORING:
        vals = scores[f"test_{metric}"]
        print(f"        {metric:<12}: "
              f"{vals.mean():.4f} ± {vals.std():.4f}  "
              f"[{vals.min():.4f} – {vals.max():.4f}]")

cv_summary = []
for name, scores in cv_results.items():
    row = {"Model": name}
    for metric in SCORING:
        vals = scores[f"test_{metric}"]
        row[metric.capitalize()] = f"{vals.mean():.4f} ± {vals.std():.4f}"
    cv_summary.append(row)

cv_df = pd.DataFrame(cv_summary).set_index("Model")
print("\n── Cross-Validation Summary Table ───────────────────────────────────")
print(cv_df.to_string())
cv_df.to_csv(os.path.join(OUTPUT_DIR, "cv_results_summary.csv"))
print(f"\n    📄 CV results saved → {OUTPUT_DIR}/cv_results_summary.csv")

# =============================================================================
# SECTION 6: FINAL MODEL TRAINING ON FULL TRAIN SET & TEST EVALUATION
# =============================================================================
print("\n" + "="*65)
print("  SECTION 6: FINAL MODEL TRAINING & TEST SET EVALUATION")
print("="*65)

trained_models = {}
test_results   = {}

for name, model in models.items():
    X_tr = X_train_scaled if name == "Logistic Regression" else X_train_sm
    X_te = X_test_scaled  if name == "Logistic Regression" else X_test

    model.fit(X_tr, y_train_sm)
    trained_models[name] = model

    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]

    results = {
        "Accuracy" : accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall"   : recall_score(y_test, y_pred),
        "F1"       : f1_score(y_test, y_pred),
        "ROC-AUC"  : roc_auc_score(y_test, y_proba),
        "y_pred"   : y_pred,
        "y_proba"  : y_proba,
        "cm"       : confusion_matrix(y_test, y_pred),
    }
    test_results[name] = results

    print(f"\n    ── {name} ──────────────────────────────────────")
    for metric in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
        print(f"        {metric:<12}: {results[metric]:.4f}")

# =============================================================================
# SECTION 7: VISUALISATIONS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 7: GENERATING VISUALISATIONS")
print("="*65)

metrics     = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
model_names = list(test_results.keys())
x           = np.arange(len(metrics))
width       = 0.25

# ── Fig 6: Metric comparison ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 6))
for i, (name, res) in enumerate(test_results.items()):
    vals = [res[m] for m in metrics]
    bars = ax.bar(x + i*width, vals, width,
                  label=name, color=MODEL_COLORS[name],
                  edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)

ax.set_xticks(x + width)
ax.set_xticklabels(metrics, fontsize=11)
ax.set_ylabel("Score", fontsize=11)
ax.set_ylim(0, 1.08)
ax.set_title("Model Performance Comparison — Test Set",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.axhline(0.8, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
ax.text(len(metrics)-0.1, 0.805, "0.80 threshold", color="gray", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig6_model_comparison.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig6_model_comparison.png")

# ── Fig 7: Confusion matrices ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Confusion Matrices — Test Set", fontsize=13, fontweight="bold")

for ax, (name, res) in zip(axes, test_results.items()):
    disp = ConfusionMatrixDisplay(confusion_matrix=res["cm"],
                                  display_labels=["Non-Dropout", "Dropout"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("Actual", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig7_confusion_matrices.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig7_confusion_matrices.png")

# ── Fig 8: ROC curves ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
for name, res in test_results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    ax.plot(fpr, tpr, color=MODEL_COLORS[name], linewidth=2.2,
            label=f"{name}  (AUC = {res['ROC-AUC']:.4f})")

ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random Classifier")
ax.fill_between([0, 1], [0, 1], alpha=0.04, color="gray")
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.set_title("ROC Curves — Test Set", fontsize=13, fontweight="bold")
ax.legend(fontsize=10, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig8_roc_curves.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig8_roc_curves.png")

# ── Fig 9: CV score distributions ────────────────────────────────────────────
fig, axes = plt.subplots(1, len(SCORING), figsize=(18, 5))
fig.suptitle("Cross-Validation Score Distributions (10-Fold)",
             fontsize=13, fontweight="bold")

for ax, metric in zip(axes, SCORING):
    data = [cv_results[n][f"test_{metric}"] for n in model_names]
    bp   = ax.boxplot(data, patch_artist=True, widths=0.5,
                      medianprops=dict(color="black", linewidth=2))
    for patch, name in zip(bp["boxes"], model_names):
        patch.set_facecolor(MODEL_COLORS[name])
        patch.set_alpha(0.75)
    ax.set_xticklabels([n.replace(" ", "\n") for n in model_names], fontsize=8)
    ax.set_title(metric.capitalize(), fontsize=10, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.4, 1.0)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig9_cv_boxplots.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig9_cv_boxplots.png")

# =============================================================================
# SECTION 8: FEATURE IMPORTANCE ANALYSIS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 8: FEATURE IMPORTANCE ANALYSIS")
print("="*65)

feature_names = list(X.columns)

lr_model = trained_models["Logistic Regression"]
lr_coefs = pd.Series(np.abs(lr_model.coef_[0]), index=feature_names)
lr_top   = lr_coefs.sort_values(ascending=False).head(15)

dt_model = trained_models["Decision Tree"]
dt_imp   = pd.Series(dt_model.feature_importances_, index=feature_names)
dt_top   = dt_imp.sort_values(ascending=False).head(15)

rf_model = trained_models["Random Forest"]
rf_imp   = pd.Series(rf_model.feature_importances_, index=feature_names)
rf_top   = rf_imp.sort_values(ascending=False).head(15)

# ── Fig 10: Feature importance plots ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(20, 8))
fig.suptitle("Top 15 Feature Importances by Model",
             fontsize=13, fontweight="bold")

for ax, (name, top, color) in zip(axes, [
    ("Logistic Regression (|Coefficient|)", lr_top, MODEL_COLORS["Logistic Regression"]),
    ("Decision Tree (Gini Importance)",     dt_top, MODEL_COLORS["Decision Tree"]),
    ("Random Forest (Mean Gini Decrease)",  rf_top, MODEL_COLORS["Random Forest"]),
]):
    ax.barh(top.index[::-1], top.values[::-1], color=color,
            edgecolor="white", alpha=0.85)
    ax.set_title(name, fontsize=9, fontweight="bold")
    ax.set_xlabel("Importance Score", fontsize=9)
    ax.tick_params(labelsize=8)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig10_feature_importance.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig10_feature_importance.png")

# =============================================================================
# SECTION 9: SHAP ANALYSIS (RANDOM FOREST — BEST BASELINE MODEL)
# =============================================================================
print("\n" + "="*65)
print("  SECTION 9: SHAP EXPLAINABILITY ANALYSIS")
print("="*65)

print(f"    Computing SHAP values (sample n={SHAP_SAMPLE_N})...")

X_shap_sample = X_test.sample(n=min(SHAP_SAMPLE_N, len(X_test)),
                               random_state=RANDOM_STATE).reset_index(drop=True)

explainer   = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_shap_sample)

# Handle SHAP output format differences across library versions:
#   Older SHAP (<0.40) → list of arrays [class0_array, class1_array]
#   Newer SHAP (>=0.40) → single 3D ndarray shape (n_samples, n_features, n_classes)
if isinstance(shap_values, list):
    sv = shap_values[1]              # list format: index 1 = Dropout class
elif shap_values.ndim == 3:
    sv = shap_values[:, :, 1]        # ndarray format: last dim = class, index 1 = Dropout
else:
    sv = shap_values                 # binary single output — use directly

# ── Fig 11: SHAP summary plot ─────────────────────────────────────────────────
plt.figure(figsize=(10, 8))
shap.summary_plot(sv, X_shap_sample, feature_names=feature_names,
                  show=False, plot_size=None)
plt.title("SHAP Summary Plot — Random Forest (Dropout Class)",
          fontsize=12, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig11_shap_summary.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig11_shap_summary.png")

# ── Fig 12: SHAP bar plot ─────────────────────────────────────────────────────
plt.figure(figsize=(10, 7))
shap.summary_plot(sv, X_shap_sample, feature_names=feature_names,
                  plot_type="bar", show=False, plot_size=None)
plt.title("SHAP Mean |Value| — Feature Importance Ranking",
          fontsize=12, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig12_shap_bar.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig12_shap_bar.png")

shap_importance = pd.DataFrame({
    "Feature":         feature_names,
    "Mean_SHAP_Value": np.abs(sv).mean(axis=0)
}).sort_values("Mean_SHAP_Value", ascending=False).head(15)
shap_importance.to_csv(os.path.join(OUTPUT_DIR, "shap_top_features.csv"), index=False)
print(f"    📄 Saved → {OUTPUT_DIR}/shap_top_features.csv")

print("\n── Top 10 SHAP Features (Dropout Prediction) ────────────────────────")
print(shap_importance.head(10).to_string(index=False))

# =============================================================================
# SECTION 10: STATISTICAL SIGNIFICANCE TESTING
# =============================================================================
print("\n" + "="*65)
print("  SECTION 10: STATISTICAL SIGNIFICANCE (WILCOXON TEST)")
print("="*65)

lr_f1 = cv_results["Logistic Regression"]["test_f1"]
dt_f1 = cv_results["Decision Tree"]["test_f1"]
rf_f1 = cv_results["Random Forest"]["test_f1"]

pairs = [
    ("Random Forest",       "Logistic Regression", rf_f1, lr_f1),
    ("Random Forest",       "Decision Tree",       rf_f1, dt_f1),
    ("Logistic Regression", "Decision Tree",       lr_f1, dt_f1),
]

print("\n    Wilcoxon signed-rank test on 10-fold CV F1 scores:")
print(f"    {'Comparison':<45} {'W-stat':>8}  {'p-value':>10}  {'Significant?':>13}")
print("    " + "-"*80)
for m1, m2, s1, s2 in pairs:
    stat, pval = wilcoxon(s1, s2)
    sig = "YES ✅" if pval < 0.05 else "NO"
    print(f"    {m1} vs {m2:<25} {stat:>8.3f}  {pval:>10.4f}  {sig:>13}")

# =============================================================================
# SECTION 11: RESULTS SUMMARY TABLE
# =============================================================================
print("\n" + "="*65)
print("  SECTION 11: FULL RESULTS SUMMARY")
print("="*65)

rows = []
for name, res in test_results.items():
    cv_f1_mean = cv_results[name]["test_f1"].mean()
    cv_f1_std  = cv_results[name]["test_f1"].std()
    rows.append({
        "Model":           name,
        "CV F1 (mean±std)": f"{cv_f1_mean:.4f}±{cv_f1_std:.4f}",
        "Test Accuracy":   f"{res['Accuracy']:.4f}",
        "Test Precision":  f"{res['Precision']:.4f}",
        "Test Recall":     f"{res['Recall']:.4f}",
        "Test F1":         f"{res['F1']:.4f}",
        "Test ROC-AUC":    f"{res['ROC-AUC']:.4f}",
    })

summary_df = pd.DataFrame(rows).set_index("Model")
print("\n" + summary_df.to_string())
summary_df.to_csv(os.path.join(OUTPUT_DIR, "full_results_summary.csv"))
print(f"\n    📄 Saved → {OUTPUT_DIR}/full_results_summary.csv")

# =============================================================================
# SECTION 12: DECISION TREE VISUALISATION
# =============================================================================
print("\n" + "="*65)
print("  SECTION 12: DECISION TREE VISUALISATION")
print("="*65)

dt_model = trained_models["Decision Tree"]
fig, ax  = plt.subplots(figsize=(22, 10))
plot_tree(dt_model,
          feature_names=feature_names,
          class_names=["Non-Dropout", "Dropout"],
          filled=True, rounded=True,
          fontsize=7,
          max_depth=3,          # show top 3 levels for readability (model depth=5)
          ax=ax)
ax.set_title("Decision Tree — Top 3 Levels (max_depth=5 trained model)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig13_decision_tree_viz.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig13_decision_tree_viz.png")

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print(f"""
{"="*65}
  ✅  PHASE 2 COMPLETE — Author: {AUTHOR}
{"="*65}
  Outputs saved to /outputs:
    figures/fig6_model_comparison.png    ← Main results chart
    figures/fig7_confusion_matrices.png  ← Confusion matrices
    figures/fig8_roc_curves.png          ← ROC curves
    figures/fig9_cv_boxplots.png         ← CV distributions
    figures/fig10_feature_importance.png ← Feature importances
    figures/fig11_shap_summary.png       ← SHAP summary (paper-ready)
    figures/fig12_shap_bar.png           ← SHAP bar chart
    figures/fig13_decision_tree_viz.png  ← DT visualisation
    cv_results_summary.csv              ← Cross-validation table
    full_results_summary.csv            ← Final results table
    shap_top_features.csv               ← SHAP ranked features
  ➡️  NEXT: Run phase3_advanced.py
{"="*65}
""")
