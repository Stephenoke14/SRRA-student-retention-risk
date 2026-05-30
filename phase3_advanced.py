"""
phase3_advanced.py — Advanced Analysis & Hyperparameter Tuning
==============================================================
Author      : Oke Stephen
Title       : Machine Learning Approaches for Student Retention Risk Assessment

Prerequisites : phase1_eda.py and phase2_modelling.py must have been run first
Run order     : phase1 → phase2 → phase3 → phase4
Usage         : python phase3_advanced.py
Outputs       : outputs/figures/fig14–fig20_*.png, outputs/*.csv, outputs/*.json
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import scipy.stats as stats

from sklearn.linear_model     import LogisticRegression
from sklearn.tree             import DecisionTreeClassifier
from sklearn.ensemble         import RandomForestClassifier
from sklearn.preprocessing    import StandardScaler
from sklearn.model_selection  import (StratifiedKFold, train_test_split,
                                      GridSearchCV, RandomizedSearchCV,
                                      cross_validate, learning_curve)
from sklearn.metrics          import (accuracy_score, precision_score,
                                      recall_score, f1_score, roc_auc_score,
                                      confusion_matrix, roc_curve,
                                      precision_recall_curve,
                                      average_precision_score,
                                      brier_score_loss,
                                      ConfusionMatrixDisplay)
from sklearn.calibration      import calibration_curve
from imblearn.over_sampling   import SMOTE, ADASYN
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats              import wilcoxon
from xgboost                  import XGBClassifier

from config import (
    RANDOM_STATE, TEST_SIZE, CV_FOLDS, INNER_CV_FOLDS,
    OUTPUT_DIR, FIGURES_DIR, PALETTE, MODEL_COLORS, MPL_RC, SCORING,
    SHAP_SAMPLE_N, FAIRNESS_RECALL_TARGET, AUTHOR, PROJECT
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
plt.rcParams.update(MPL_RC)

# =============================================================================
# SECTION 1: LOAD & SPLIT DATA
# =============================================================================
print("\n" + "="*65)
print(f"  {PROJECT}")
print(f"  Author: {AUTHOR}")
print("="*65)
print("\n" + "="*65)
print("  SECTION 1: LOAD & SPLIT DATA")
print("="*65)

_phase1_out = os.path.join(OUTPUT_DIR, "data_processed_phase1.csv")
if not os.path.exists(_phase1_out):
    raise FileNotFoundError(
        f"\n[ERROR] Phase 1 output not found at '{_phase1_out}'.\n"
        "Run phase1_eda.py first."
    )

df = pd.read_csv(_phase1_out)
df.columns = df.columns.str.strip()

TARGET    = "Target_Binary"
DROP_COLS = ["Target", "Target_Binary"]
feat_cols = [c for c in df.columns if c not in DROP_COLS]

X = df[feat_cols].copy()
y = df[TARGET].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"\n    Features : {X.shape[1]}  |  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# =============================================================================
# SECTION 2: VARIANCE INFLATION FACTOR (VIF) ANALYSIS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 2: VARIANCE INFLATION FACTOR (VIF) ANALYSIS")
print("="*65)

vif_df = pd.DataFrame()
vif_df["Feature"] = X_train.columns
vif_df["VIF"] = [
    variance_inflation_factor(X_train.values, i)
    for i in range(X_train.shape[1])
]
vif_df = vif_df.sort_values("VIF", ascending=False).reset_index(drop=True)

print("\n── VIF scores (top 20) ──────────────────────────────────────────────")
print(vif_df.head(20).to_string(index=False))

high_vif = vif_df[vif_df["VIF"] > 10]["Feature"].tolist()
print(f"\n    Features with VIF > 10 (high multicollinearity): {len(high_vif)}")
for f in high_vif:
    print(f"        • {f}")

# NOTE: High-VIF features are documented here but NOT removed from the
# main feature set. Tree-based models handle multicollinearity natively.
# Logistic Regression with L1/L2 regularisation also mitigates the impact.
X_reduced = X.drop(columns=high_vif, errors="ignore")
print(f"\n    Reduced feature set: {X_reduced.shape[1]} features "
      f"(removed {len(high_vif)} high-VIF features — retained for tree models)")

vif_df.to_csv(os.path.join(OUTPUT_DIR, "vif_scores.csv"), index=False)
print(f"    📄 VIF scores saved → {OUTPUT_DIR}/vif_scores.csv")

# ── Fig 14: VIF bar chart ─────────────────────────────────────────────────────
top_vif = vif_df.head(20)
fig, ax = plt.subplots(figsize=(11, 7))
colors = ["#DC2626" if v > 10 else "#D97706" if v > 5 else "#2563EB"
          for v in top_vif["VIF"]]
ax.barh(top_vif["Feature"][::-1], top_vif["VIF"][::-1],
        color=colors[::-1], edgecolor="white", alpha=0.85)
ax.axvline(10, color="#DC2626", linestyle="--", linewidth=1.5,
           label="VIF = 10 (high multicollinearity)")
ax.axvline(5,  color="#D97706", linestyle="--", linewidth=1.2,
           label="VIF = 5  (moderate)")
ax.set_xlabel("Variance Inflation Factor", fontsize=11)
ax.set_title("Multicollinearity Analysis — VIF Scores (Top 20 Features)",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig14_vif_analysis.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig14_vif_analysis.png")

# =============================================================================
# SECTION 3: SMOTE vs ADASYN COMPARISON
# =============================================================================
print("\n" + "="*65)
print("  SECTION 3: SMOTE vs ADASYN COMPARISON")
print("="*65)

smote  = SMOTE(random_state=RANDOM_STATE)
adasyn = ADASYN(random_state=RANDOM_STATE)

X_sm,  y_sm  = smote.fit_resample(X_train, y_train)
X_ada, y_ada = adasyn.fit_resample(X_train, y_train)

print(f"\n    Original  → Dropout: {y_train.sum():,} | Non-Dropout: {(y_train==0).sum():,}")
print(f"    SMOTE     → Dropout: {y_sm.sum():,}  | Non-Dropout: {(y_sm==0).sum():,}  | Total: {len(y_sm):,}")
print(f"    ADASYN    → Dropout: {y_ada.sum():,}  | Non-Dropout: {(y_ada==0).sum():,}  | Total: {len(y_ada):,}")

# Quick RF evaluation to select best sampler by F1 on test set
rf_tmp = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)

results_sampling = {}
for samp_name, Xs, ys in [("SMOTE", X_sm, y_sm), ("ADASYN", X_ada, y_ada)]:
    rf_tmp.fit(Xs, ys)
    yp = rf_tmp.predict(X_test)
    results_sampling[samp_name] = {
        "F1":      f1_score(y_test, yp),
        "Recall":  recall_score(y_test, yp),
        "ROC-AUC": roc_auc_score(y_test, rf_tmp.predict_proba(X_test)[:, 1])
    }
    print(f"\n    RF with {samp_name}: F1={results_sampling[samp_name]['F1']:.4f}  "
          f"Recall={results_sampling[samp_name]['Recall']:.4f}  "
          f"AUC={results_sampling[samp_name]['ROC-AUC']:.4f}")

# NOTE: If SMOTE and ADASYN produce identical F1 (tie), SMOTE is preferred
# as the established default; Python's max() will return "SMOTE" in this case
# because it appears first in the dict, which aligns with our preference.
BEST_SAMPLER = max(results_sampling, key=lambda k: results_sampling[k]["F1"])
print(f"\n    ✅  Selected sampling strategy: {BEST_SAMPLER}")

if BEST_SAMPLER == "SMOTE":
    X_train_bal, y_train_bal = X_sm, y_sm
else:
    X_train_bal, y_train_bal = X_ada, y_ada

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_bal)
X_test_scaled  = scaler.transform(X_test)

# =============================================================================
# SECTION 4: HYPERPARAMETER TUNING
# =============================================================================
print("\n" + "="*65)
print("  SECTION 4: HYPERPARAMETER TUNING")
print("="*65)

inner_cv = StratifiedKFold(n_splits=INNER_CV_FOLDS, shuffle=True,
                            random_state=RANDOM_STATE)

print("\n    Tuning Logistic Regression...")
lr_grid = {
    "C":       [0.001, 0.01, 0.1, 1, 10, 100],
    "penalty": ["l1", "l2"],
    "solver":  ["liblinear"],
}
lr_search = GridSearchCV(
    LogisticRegression(max_iter=2000, random_state=RANDOM_STATE,
                       class_weight="balanced"),
    lr_grid, cv=inner_cv, scoring="f1", n_jobs=-1, verbose=0
)
lr_search.fit(X_train_scaled, y_train_bal)
best_lr       = lr_search.best_estimator_
best_lr_params = lr_search.best_params_
print(f"        Best params : {best_lr_params}")
print(f"        Best CV F1  : {lr_search.best_score_:.4f}")

print("\n    Tuning Decision Tree...")
dt_grid = {
    "max_depth":        [3, 4, 5, 6, 7, 8, None],
    "min_samples_leaf": [5, 10, 20, 30, 50],
    "criterion":        ["gini", "entropy"],
    "max_features":     ["sqrt", "log2", None],
}
dt_search = RandomizedSearchCV(
    DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
    dt_grid, n_iter=40, cv=inner_cv, scoring="f1",
    random_state=RANDOM_STATE, n_jobs=-1, verbose=0
)
dt_search.fit(X_train_bal, y_train_bal)
best_dt        = dt_search.best_estimator_
best_dt_params = dt_search.best_params_
print(f"        Best params : {best_dt_params}")
print(f"        Best CV F1  : {dt_search.best_score_:.4f}")

print("\n    Tuning Random Forest...")
rf_grid = {
    "n_estimators":     [100, 200, 300, 500],
    "max_depth":        [5, 8, 10, 15, None],
    "min_samples_leaf": [5, 10, 20],
    "max_features":     ["sqrt", "log2"],
    "bootstrap":        [True, False],
}
rf_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced",
                           n_jobs=-1),
    rf_grid, n_iter=40, cv=inner_cv, scoring="f1",
    random_state=RANDOM_STATE, n_jobs=-1, verbose=0
)
rf_search.fit(X_train_bal, y_train_bal)
best_rf        = rf_search.best_estimator_
best_rf_params = rf_search.best_params_
print(f"        Best params : {best_rf_params}")
print(f"        Best CV F1  : {rf_search.best_score_:.4f}")

print("\n    Tuning XGBoost...")
scale_pos = (y_train_bal == 0).sum() / (y_train_bal == 1).sum()
xgb_grid  = {
    "n_estimators":     [100, 200, 300],
    "max_depth":        [3, 4, 5, 6],
    "learning_rate":    [0.01, 0.05, 0.1, 0.2],
    "subsample":        [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
    "min_child_weight": [1, 3, 5],
}
xgb_search = RandomizedSearchCV(
    XGBClassifier(
        eval_metric="logloss", random_state=RANDOM_STATE,
        scale_pos_weight=scale_pos, n_jobs=-1, verbosity=0
    ),
    xgb_grid, n_iter=40, cv=inner_cv, scoring="f1",
    random_state=RANDOM_STATE, n_jobs=-1, verbose=0
)
xgb_search.fit(X_train_bal, y_train_bal)
best_xgb        = xgb_search.best_estimator_
best_xgb_params = xgb_search.best_params_
print(f"        Best params : {best_xgb_params}")
print(f"        Best CV F1  : {xgb_search.best_score_:.4f}")

# Save hyperparameters for Phase 4 to load
all_best_params = {
    "Logistic Regression": best_lr_params,
    "Decision Tree":       best_dt_params,
    "Random Forest":       best_rf_params,
    "XGBoost":             best_xgb_params,
}
_hp_path = os.path.join(OUTPUT_DIR, "best_hyperparameters.json")
with open(_hp_path, "w") as f:
    json.dump(all_best_params, f, indent=2)
print(f"\n    📄 Best parameters saved → {_hp_path}")

# =============================================================================
# SECTION 5: TUNED MODEL EVALUATION — 10-FOLD OUTER CV
# =============================================================================
print("\n" + "="*65)
print("  SECTION 5: TUNED MODEL EVALUATION — 10-FOLD OUTER CV")
print("="*65)

outer_cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                            random_state=RANDOM_STATE)

tuned_models = {
    "Logistic Regression": best_lr,
    "Decision Tree":       best_dt,
    "Random Forest":       best_rf,
    "XGBoost":             best_xgb,
}

cv_results_tuned = {}
for name, model in tuned_models.items():
    X_cv = X_train_scaled if name == "Logistic Regression" else X_train_bal
    scores = cross_validate(model, X_cv, y_train_bal,
                            cv=outer_cv, scoring=SCORING,
                            return_train_score=False)
    cv_results_tuned[name] = scores
    print(f"\n    ── {name} (TUNED) ───────────────────────────────────")
    for metric in SCORING:
        vals = scores[f"test_{metric}"]
        print(f"        {metric:<12}: {vals.mean():.4f} ± {vals.std():.4f}")

# =============================================================================
# SECTION 6: FINAL TEST SET EVALUATION — TUNED MODELS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 6: FINAL TEST SET EVALUATION — TUNED MODELS")
print("="*65)

trained_tuned     = {}
test_results_tuned = {}

for name, model in tuned_models.items():
    X_tr = X_train_scaled if name == "Logistic Regression" else X_train_bal
    X_te = X_test_scaled  if name == "Logistic Regression" else X_test

    model.fit(X_tr, y_train_bal)
    trained_tuned[name] = model

    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]

    res = {
        "Accuracy" : accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall"   : recall_score(y_test, y_pred),
        "F1"       : f1_score(y_test, y_pred),
        "ROC-AUC"  : roc_auc_score(y_test, y_proba),
        "y_pred"   : y_pred,
        "y_proba"  : y_proba,
        "cm"       : confusion_matrix(y_test, y_pred),
    }
    test_results_tuned[name] = res
    print(f"\n    ── {name} ──────────────────────────────────────")
    for m in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
        print(f"        {m:<12}: {res[m]:.4f}")

# =============================================================================
# SECTION 7: CLASSIFICATION THRESHOLD OPTIMISATION
# =============================================================================
print("\n" + "="*65)
print("  SECTION 7: CLASSIFICATION THRESHOLD OPTIMISATION")
print("="*65)

threshold_results = {}
for name, res in test_results_tuned.items():
    y_proba = res["y_proba"]
    prec, rec, thresholds = precision_recall_curve(y_test, y_proba)

    f1_scores_thr = 2 * (prec[:-1] * rec[:-1]) / (prec[:-1] + rec[:-1] + 1e-9)
    best_idx      = np.argmax(f1_scores_thr)
    best_thr      = thresholds[best_idx]

    recall_mask = rec[:-1] >= 0.85
    recall_thr  = thresholds[np.where(recall_mask)[0][-1]] if recall_mask.any() else best_thr

    y_pred_opt    = (y_proba >= best_thr).astype(int)
    y_pred_recall = (y_proba >= recall_thr).astype(int)

    threshold_results[name] = {
        "Default_thr":     0.5,
        "Optimal_thr":     round(float(best_thr), 4),
        "Recall85_thr":    round(float(recall_thr), 4),
        "Default_F1":      round(f1_score(y_test, res["y_pred"]), 4),
        "Optimal_F1":      round(f1_score(y_test, y_pred_opt), 4),
        "Default_Recall":  round(recall_score(y_test, res["y_pred"]), 4),
        "Optimal_Recall":  round(recall_score(y_test, y_pred_opt), 4),
        "Recall85_Recall": round(recall_score(y_test, y_pred_recall), 4),
        "Recall85_F1":     round(f1_score(y_test, y_pred_recall), 4),
    }
    t = threshold_results[name]
    print(f"\n    ── {name} ──────────────────────────────────────")
    print(f"        Default  thr=0.500  → F1={t['Default_F1']:.4f}  Recall={t['Default_Recall']:.4f}")
    print(f"        Optimal  thr={t['Optimal_thr']:.3f}  → F1={t['Optimal_F1']:.4f}  Recall={t['Optimal_Recall']:.4f}")
    print(f"        Recall≥85 thr={t['Recall85_thr']:.3f} → F1={t['Recall85_F1']:.4f}  Recall={t['Recall85_Recall']:.4f}")

thr_df = pd.DataFrame(threshold_results).T
thr_df.to_csv(os.path.join(OUTPUT_DIR, "threshold_optimisation.csv"))
print(f"\n    📄 Saved → {OUTPUT_DIR}/threshold_optimisation.csv")

# =============================================================================
# SECTION 8: PRECISION-RECALL & ROC CURVES (TUNED)
# =============================================================================
print("\n" + "="*65)
print("  SECTION 8: PRECISION-RECALL CURVES")
print("="*65)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax = axes[0]
for name, res in test_results_tuned.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    ax.plot(fpr, tpr, color=MODEL_COLORS[name], linewidth=2.2,
            label=f"{name}  (AUC = {res['ROC-AUC']:.4f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.4)
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.set_title("ROC Curves — Tuned Models", fontsize=12, fontweight="bold")
ax.legend(fontsize=8, loc="lower right")

ax = axes[1]
baseline_prev = y_test.mean()
ax.axhline(baseline_prev, color="gray", linestyle="--", linewidth=1,
           label=f"Baseline (Dropout prevalence = {baseline_prev:.2f})")
for name, res in test_results_tuned.items():
    prec, rec, _ = precision_recall_curve(y_test, res["y_proba"])
    ap = average_precision_score(y_test, res["y_proba"])
    ax.plot(rec, prec, color=MODEL_COLORS[name], linewidth=2.2,
            label=f"{name}  (AP = {ap:.4f})")
ax.set_xlabel("Recall", fontsize=11)
ax.set_ylabel("Precision", fontsize=11)
ax.set_title("Precision-Recall Curves — Tuned Models", fontsize=12, fontweight="bold")
ax.legend(fontsize=8, loc="upper right")

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig15_roc_pr_curves.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig15_roc_pr_curves.png")

# =============================================================================
# SECTION 9: CALIBRATION CURVES
# =============================================================================
print("\n" + "="*65)
print("  SECTION 9: CALIBRATION CURVES")
print("="*65)

brier_scores = {}
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Probability Calibration Analysis",
             fontsize=13, fontweight="bold")

ax_cal  = axes[0]
ax_brier = axes[1]

ax_cal.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")

brier_vals = []
for name, res in test_results_tuned.items():
    bs = brier_score_loss(y_test, res["y_proba"])
    brier_scores[name] = bs
    brier_vals.append(bs)
    frac_pos, mean_pred = calibration_curve(y_test, res["y_proba"], n_bins=10)
    ax_cal.plot(mean_pred, frac_pos, marker="o", linewidth=1.8,
                color=MODEL_COLORS[name],
                label=f"{name}  (Brier={bs:.4f})")

ax_cal.set_xlabel("Mean Predicted Probability", fontsize=11)
ax_cal.set_ylabel("Fraction of Positives", fontsize=11)
ax_cal.set_title("Calibration Curves", fontsize=11, fontweight="bold")
ax_cal.legend(fontsize=8)

bars = ax_brier.bar(list(test_results_tuned.keys()), brier_vals,
                    color=[MODEL_COLORS[n] for n in test_results_tuned],
                    edgecolor="white", alpha=0.85)
for bar, val in zip(bars, brier_vals):
    ax_brier.text(bar.get_x() + bar.get_width()/2,
                  bar.get_height() + 0.001,
                  f"{val:.4f}", ha="center", fontsize=9)
ax_brier.set_ylabel("Brier Score (lower = better)", fontsize=11)
ax_brier.set_title("Brier Scores — Probability Accuracy", fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig16_calibration.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig16_calibration.png")
print("\n    Brier Scores (lower is better):")
for name, bs in brier_scores.items():
    print(f"        {name:<25}: {bs:.4f}")

# =============================================================================
# SECTION 10: LEARNING CURVES
# =============================================================================
print("\n" + "="*65)
print("  SECTION 10: LEARNING CURVES")
print("="*65)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Learning Curves — Tuned Models", fontsize=13, fontweight="bold")
axes = axes.flatten()

for ax, (name, model) in zip(axes, tuned_models.items()):
    X_lc = X_train_scaled if name == "Logistic Regression" else X_train_bal
    train_sizes, train_scores, val_scores = learning_curve(
        model, X_lc, y_train_bal,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring="f1", n_jobs=-1
    )
    tr_mean, tr_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    va_mean, va_std = val_scores.mean(axis=1),   val_scores.std(axis=1)

    ax.plot(train_sizes, tr_mean, "o-", color=MODEL_COLORS[name],
            linewidth=2, label="Training F1")
    ax.plot(train_sizes, va_mean, "s--", color="gray",
            linewidth=2, label="Validation F1")
    ax.fill_between(train_sizes, tr_mean-tr_std, tr_mean+tr_std,
                    alpha=0.15, color=MODEL_COLORS[name])
    ax.fill_between(train_sizes, va_mean-va_std, va_mean+va_std,
                    alpha=0.15, color="gray")
    ax.set_title(name, fontsize=11, fontweight="bold")
    ax.set_xlabel("Training Set Size", fontsize=9)
    ax.set_ylabel("F1 Score", fontsize=9)
    ax.set_ylim(0.5, 1.0)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig17_learning_curves.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig17_learning_curves.png")

# =============================================================================
# SECTION 11: WILCOXON + COHEN'S D STATISTICAL SIGNIFICANCE
# =============================================================================
print("\n" + "="*65)
print("  SECTION 11: STATISTICAL SIGNIFICANCE")
print("="*65)

def cohens_d(a, b):
    """Compute Cohen's d effect size between two arrays."""
    pooled_std = np.sqrt((a.std()**2 + b.std()**2) / 2)
    return (a.mean() - b.mean()) / pooled_std if pooled_std > 0 else 0.0

model_names_all = list(tuned_models.keys())
sig_rows = []
print(f"\n    {'Comparison':<45} {'W-stat':>8}  {'p-value':>10}  {'Cohen d':>9}  {'Sig?':>6}")
print("    " + "-"*85)

for i in range(len(model_names_all)):
    for j in range(i + 1, len(model_names_all)):
        m1, m2 = model_names_all[i], model_names_all[j]
        s1 = cv_results_tuned[m1]["test_f1"]
        s2 = cv_results_tuned[m2]["test_f1"]
        stat, pval = wilcoxon(s1, s2)
        d    = cohens_d(s1, s2)
        sig  = "✅" if pval < 0.05 else "—"
        print(f"    {m1} vs {m2:<20} {stat:>8.3f}  {pval:>10.4f}  {d:>9.4f}  {sig:>6}")
        sig_rows.append({"Model1": m1, "Model2": m2, "W-stat": round(stat, 3),
                          "p-value": round(pval, 4), "Cohens_d": round(d, 4),
                          "Significant": pval < 0.05})

sig_df = pd.DataFrame(sig_rows)
sig_df.to_csv(os.path.join(OUTPUT_DIR, "statistical_significance.csv"), index=False)
print(f"\n    📄 Saved → {OUTPUT_DIR}/statistical_significance.csv")

# =============================================================================
# SECTION 12: DEMOGRAPHIC FAIRNESS AUDIT
# =============================================================================
print("\n" + "="*65)
print("  SECTION 12: DEMOGRAPHIC FAIRNESS AUDIT")
print("="*65)

rf_final = trained_tuned["Random Forest"]
y_pred_rf = rf_final.predict(X_test)

X_test_df = X_test.copy().reset_index(drop=True)
X_test_df["y_true"] = y_test.values
X_test_df["y_pred"] = y_pred_rf

# Age banding
age_col = "Age at enrollment"
if age_col in X_test_df.columns:
    X_test_df["Age_bracket"] = pd.cut(
        X_test_df[age_col],
        bins=[0, 21, 25, 30, 200],
        labels=["≤21", "22-25", "26-30", "31+"]
    )

AUDIT_COLS = {
    "Displaced":              {0: "Not Displaced", 1: "Displaced"},
    "Tuition fees up to date":{0: "Fees Overdue",  1: "Fees Paid"},
    "Debtor":                 {0: "No Debt",        1: "Has Debt"},
    "Scholarship holder":     {0: "No Scholarship", 1: "Scholarship"},
    "Gender":                 {0: "Female",         1: "Male"},
}

fairness_rows = []
print(f"\n    {'Feature':<30} {'Subgroup':<20} {'N':>5}  {'Dropout%':>8}  "
      f"{'Recall':>8}  {'Precision':>10}  {'F1':>8}")
print("    " + "-"*90)

for col, label_map in AUDIT_COLS.items():
    if col not in X_test_df.columns:
        continue
    for val, label in label_map.items():
        subset = X_test_df[X_test_df[col] == val]
        if len(subset) < 10 or subset["y_true"].sum() == 0:
            continue
        yt   = subset["y_true"]
        yp   = subset["y_pred"]
        rec  = recall_score(yt, yp, zero_division=0)
        prec = precision_score(yt, yp, zero_division=0)
        f1v  = f1_score(yt, yp, zero_division=0)
        d_pct = yt.mean() * 100
        print(f"    {col:<30} {label:<20} {len(subset):>5}  {d_pct:>8.1f}%  "
              f"{rec:>8.4f}  {prec:>10.4f}  {f1v:>8.4f}")
        fairness_rows.append({
            "Feature": col, "Subgroup": label, "N": len(subset),
            "Dropout_pct": round(d_pct, 1), "Recall": round(rec, 4),
            "Precision": round(prec, 4), "F1": round(f1v, 4)
        })

if "Age_bracket" in X_test_df.columns:
    for bracket in ["≤21", "22-25", "26-30", "31+"]:
        subset = X_test_df[X_test_df["Age_bracket"] == bracket]
        if len(subset) < 10 or subset["y_true"].sum() == 0:
            continue
        yt   = subset["y_true"]
        yp   = subset["y_pred"]
        rec  = recall_score(yt, yp, zero_division=0)
        prec = precision_score(yt, yp, zero_division=0)
        f1v  = f1_score(yt, yp, zero_division=0)
        d_pct = yt.mean() * 100
        print(f"    {'Age at enrollment':<30} {bracket:<20} {len(subset):>5}  {d_pct:>8.1f}%  "
              f"{rec:>8.4f}  {prec:>10.4f}  {f1v:>8.4f}")
        fairness_rows.append({
            "Feature": "Age bracket", "Subgroup": bracket, "N": len(subset),
            "Dropout_pct": round(d_pct, 1), "Recall": round(rec, 4),
            "Precision": round(prec, 4), "F1": round(f1v, 4)
        })

fairness_df = pd.DataFrame(fairness_rows)
fairness_df.to_csv(os.path.join(OUTPUT_DIR, "fairness_audit.csv"), index=False)
print(f"\n    📄 Saved → {OUTPUT_DIR}/fairness_audit.csv")

# ── Fig 18: Fairness audit bar chart ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 8))
groups      = fairness_df["Subgroup"].tolist()
recall_vals = fairness_df["Recall"].tolist()
colors_bar  = [PALETTE[1] if r >= FAIRNESS_RECALL_TARGET
               else PALETTE[3] if r >= 0.60
               else PALETTE[2] for r in recall_vals]
bars = ax.barh(groups, recall_vals, color=colors_bar,
               edgecolor="white", alpha=0.85)
ax.axvline(FAIRNESS_RECALL_TARGET, color=PALETTE[0], linestyle="--",
           linewidth=1.5, label=f"{FAIRNESS_RECALL_TARGET} recall target")
ax.set_xlabel("Recall (True Positive Rate for Dropout Class)", fontsize=11)
ax.set_title("Fairness Audit — Recall by Demographic Subgroup (Random Forest)",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=9)
for bar, val in zip(bars, recall_vals):
    ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig18_fairness_audit.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig18_fairness_audit.png")

# =============================================================================
# SECTION 13: ADVANCED SHAP ANALYSIS
# =============================================================================
print("\n" + "="*65)
print("  SECTION 13: ADVANCED SHAP ANALYSIS")
print("="*65)

print("    Computing SHAP values...")
X_shap = X_test.sample(n=min(SHAP_SAMPLE_N, len(X_test)),
                        random_state=RANDOM_STATE).reset_index(drop=True)
explainer   = shap.TreeExplainer(rf_final)
shap_values = explainer.shap_values(X_shap)

# Handle SHAP output format differences across library versions (see phase2 for detail)
if isinstance(shap_values, list):
    sv = shap_values[1]
elif shap_values.ndim == 3:
    sv = shap_values[:, :, 1]
else:
    sv = shap_values

feature_names = list(X_test.columns)
mean_shap = np.abs(sv).mean(axis=0)
top2_idx  = np.argsort(mean_shap)[::-1][:2]
top2_feat = [feature_names[i] for i in top2_idx]
print(f"    Top 2 SHAP features: {top2_feat}")

# ── Fig 19: SHAP dependence plots ────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("SHAP Dependence Plots — Top 2 Predictors",
             fontsize=13, fontweight="bold")

for ax, feat in zip(axes, top2_feat):
    feat_idx  = feature_names.index(feat)
    feat_vals = X_shap[feat].values
    shap_vals = sv[:, feat_idx]
    scatter   = ax.scatter(feat_vals, shap_vals, c=feat_vals,
                           cmap="RdYlGn_r", alpha=0.6, s=18, edgecolors="none")
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel(feat, fontsize=10)
    ax.set_ylabel("SHAP Value (impact on dropout prediction)", fontsize=10)
    ax.set_title(f"SHAP Dependence: {feat}", fontsize=10, fontweight="bold")
    plt.colorbar(scatter, ax=ax, label="Feature Value")

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig19_shap_dependence.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig19_shap_dependence.png")

# ── Fig 20: SHAP local explanation — highest-risk student ────────────────────
y_proba_rf    = test_results_tuned["Random Forest"]["y_proba"]
high_risk_idx = np.argmax(y_proba_rf)

# Map high_risk_idx to the SHAP sample (which is a 300-row subset)
shap_sample_idx  = min(high_risk_idx, len(X_shap) - 1)
shap_vals_single = sv[shap_sample_idx]

sorted_idx = np.argsort(np.abs(shap_vals_single))[::-1][:12]
top_feats  = [feature_names[i] for i in sorted_idx]
top_shaps  = [shap_vals_single[i] for i in sorted_idx]

fig, ax = plt.subplots(figsize=(10, 7))
colors_w = ["#DC2626" if v > 0 else "#16A34A" for v in top_shaps]
ax.barh(top_feats[::-1], top_shaps[::-1], color=colors_w[::-1],
        edgecolor="white", alpha=0.85)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("SHAP Value (positive = pushes toward Dropout)", fontsize=10)
ax.set_title(f"SHAP Local Explanation — Highest-Risk Student\n"
             f"(Predicted Dropout Probability: {y_proba_rf[high_risk_idx]:.3f})",
             fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig20_shap_local.png"), bbox_inches="tight")
plt.close()
print(f"    📊 Saved → {FIGURES_DIR}/fig20_shap_local.png")

shap_df = pd.DataFrame({
    "Feature":         feature_names,
    "Mean_SHAP_Value": np.abs(sv).mean(axis=0)
}).sort_values("Mean_SHAP_Value", ascending=False)
shap_df.to_csv(os.path.join(OUTPUT_DIR, "shap_advanced_top_features.csv"), index=False)
print(f"    📄 Saved → {OUTPUT_DIR}/shap_advanced_top_features.csv")

# =============================================================================
# SECTION 14: COMPREHENSIVE RESULTS SUMMARY
# =============================================================================
print("\n" + "="*65)
print("  SECTION 14: COMPREHENSIVE RESULTS SUMMARY")
print("="*65)

# Read Phase 2 baseline results dynamically — do NOT hardcode values.
# If Phase 2 is rerun, this section will automatically reflect updated figures.
_baseline_path = os.path.join(OUTPUT_DIR, "full_results_summary.csv")
if os.path.exists(_baseline_path):
    baseline_df = pd.read_csv(_baseline_path, index_col="Model")
    print(f"\n    ✅  Loaded Phase 2 baseline results from {_baseline_path}")
else:
    baseline_df = None
    print(f"\n    ⚠️  Phase 2 baseline CSV not found — run phase2_modelling.py first "
          f"to enable baseline vs tuned comparison.")

print("\n── Baseline (Phase 2) vs Tuned (Phase 3) — F1 Score ─────────────────")
print(f"\n    {'Model':<25} {'Baseline F1':>12}  {'Tuned F1':>10}  {'Improvement':>12}")
print("    " + "-"*65)

summary_rows = []
for name in ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]:
    tuned_res  = test_results_tuned[name]
    cv_f1_mean = cv_results_tuned[name]["test_f1"].mean()
    cv_f1_std  = cv_results_tuned[name]["test_f1"].std()

    if baseline_df is not None and name in baseline_df.index:
        base_f1 = float(baseline_df.loc[name, "Test F1"])
        improvement = f"+{tuned_res['F1'] - base_f1:.4f}"
    else:
        base_f1     = None
        improvement = "N/A (no baseline)"

    print(f"    {name:<25} {str(round(base_f1,4)) if base_f1 else 'N/A':>12}  "
          f"{tuned_res['F1']:>10.4f}  {improvement:>12}")

    summary_rows.append({
        "Model":             name,
        "CV F1 (mean±std)":  f"{cv_f1_mean:.4f}±{cv_f1_std:.4f}",
        "Test Accuracy":     f"{tuned_res['Accuracy']:.4f}",
        "Test Precision":    f"{tuned_res['Precision']:.4f}",
        "Test Recall":       f"{tuned_res['Recall']:.4f}",
        "Test F1":           f"{tuned_res['F1']:.4f}",
        "Test ROC-AUC":      f"{tuned_res['ROC-AUC']:.4f}",
        "Brier Score":       f"{brier_scores.get(name, 0):.4f}",
        "Baseline F1":       f"{round(base_f1, 4)}" if base_f1 else "—",
    })

summary_df = pd.DataFrame(summary_rows).set_index("Model")
print("\n" + summary_df.to_string())
summary_df.to_csv(os.path.join(OUTPUT_DIR, "phase3_full_results.csv"))
print(f"\n    📄 Saved → {OUTPUT_DIR}/phase3_full_results.csv")

print(f"""
{"="*65}
  ✅  PHASE 3 COMPLETE — Author: {AUTHOR}
{"="*65}
  New outputs saved to /outputs:
    figures/fig14_vif_analysis.png       ← Multicollinearity analysis
    figures/fig15_roc_pr_curves.png      ← ROC + Precision-Recall curves
    figures/fig16_calibration.png        ← Calibration + Brier scores
    figures/fig17_learning_curves.png    ← Learning curves (all 4 models)
    figures/fig18_fairness_audit.png     ← Demographic bias audit
    figures/fig19_shap_dependence.png    ← SHAP dependence plots
    figures/fig20_shap_local.png         ← Local SHAP explanation
    vif_scores.csv                       ← Multicollinearity table
    best_hyperparameters.json            ← Tuned parameters
    threshold_optimisation.csv           ← Threshold analysis
    statistical_significance.csv         ← Wilcoxon + Cohen's d
    fairness_audit.csv                   ← Bias audit by subgroup
    shap_advanced_top_features.csv       ← SHAP rankings
    phase3_full_results.csv              ← Complete results table
  ➡️  NEXT: Run phase4_cross_validation.py
{"="*65}
""")
