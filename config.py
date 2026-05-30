"""
config.py — Centralised project configuration
==============================================
Author      : Oke Stephen
Title       : Machine Learning Approaches for Student Retention Risk Assessment (SRRA)

All shared constants used across phase scripts are defined here.
Import with: from config import *   OR   import config
"""

import os

# ── Authorship ─────────────────────────────────────────────────────────────────
AUTHOR      = "Oke Stephen"
PROJECT     = "Machine Learning Approaches for Student Retention Risk Assessment"

# ── Reproducibility ────────────────────────────────────────────────────────────
RANDOM_STATE = 42          # global random seed — used in all splits, models, SMOTE
TEST_SIZE    = 0.2         # 80/20 stratified train/test split
CV_FOLDS     = 10          # stratified k-fold for cross-validation
INNER_CV_FOLDS = 5         # inner CV folds used during hyperparameter tuning

# ── Dataset paths ──────────────────────────────────────────────────────────────
# UCI dataset: https://archive.ics.uci.edu/dataset/697
# Raw CSV uses semicolon separator — do not change SEP
UCI_DATA_PATH   = os.path.join("data", "data.csv")
UCI_DATA_SEP    = ";"

# OULAD: https://analyse.kmi.open.ac.uk/open_dataset
OULAD_DIR       = os.path.join("data", "oulad_data")
OULAD_INFO_PATH = os.path.join(OULAD_DIR, "studentInfo.csv")
OULAD_ASMT_PATH = os.path.join(OULAD_DIR, "studentAssessment.csv")

# ── Output paths ───────────────────────────────────────────────────────────────
OUTPUT_DIR  = "outputs"
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
MODELS_DIR  = os.path.join(OUTPUT_DIR, "models")

# ── Plot palette (consistent across all phases) ────────────────────────────────
PALETTE = ["#2563EB", "#16A34A", "#DC2626", "#D97706", "#7C3AED", "#0891B2"]
MODEL_COLORS = {
    "Logistic Regression": PALETTE[0],   # blue
    "Decision Tree":       PALETTE[3],   # amber
    "Random Forest":       PALETTE[1],   # green
    "XGBoost":             PALETTE[4],   # purple
}
DATASET_COLORS = {
    "UCI":   PALETTE[0],   # blue
    "OULAD": PALETTE[1],   # green
}

# ── Shared matplotlib style ────────────────────────────────────────────────────
MPL_RC = {
    "figure.dpi":         150,
    "font.family":        "sans-serif",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
}

# ── Model scoring metrics ──────────────────────────────────────────────────────
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]

# ── Fairness audit recall target ──────────────────────────────────────────────
FAIRNESS_RECALL_TARGET = 0.75  # minimum acceptable recall per subgroup

# ── SHAP sample size ───────────────────────────────────────────────────────────
SHAP_SAMPLE_N = 300            # number of test samples used for SHAP computation
