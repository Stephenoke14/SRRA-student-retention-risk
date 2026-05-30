# Machine Learning Approaches for Student Retention Risk Assessment


**Author:** Oke Eyitayo Stephen  

---

## Overview

This project presents a comparative machine learning study for student retention risk assessment, evaluating four classification algorithms across two independent real-world educational datasets. A modular four-phase Python pipeline covers exploratory data analysis, baseline modelling, advanced analysis with hyperparameter tuning and explainability, and cross-institutional validation to assess how well models generalise beyond their training context.

The study applies SHAP-based explainability to surface the key academic and socioeconomic drivers of withdrawal risk, conducts a demographic fairness audit across student subgroups, and uses statistical significance testing to validate performance differences between models. Cross-dataset evaluation on the Open University Learning Analytics Dataset (OULAD) tests the transferability of models trained on the UCI Student Dropout dataset; providing insight into generalisation across different institutions, countries, and feature spaces.

**Key Finding:** A consistent 4/4 model ranking (Random Forest > XGBoost > Logistic Regression > Decision Tree) was observed across both independent datasets, with Random Forest achieving the strongest performance on the UCI dataset (F1: 0.817, ROC-AUC: 0.931).

---

## Datasets

The datasets are **not included** in this repository due to licensing restrictions. Download them separately and place them as described below.

### UCI Student Dropout Dataset
- **Source:** [https://archive.ics.uci.edu/dataset/697](https://archive.ics.uci.edu/dataset/697)
- **Citation:** Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2022). Predict Students' Dropout and Academic Success. UCI Machine Learning Repository.
- **Placement:** Save as `data/data.csv` (semicolon-separated)

### OULAD (Open University Learning Analytics Dataset)
- **Source:** [https://analyse.kmi.open.ac.uk/open_dataset](https://analyse.kmi.open.ac.uk/open_dataset)
- **Citation:** Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171.
- **Placement:** Save `studentInfo.csv` and `studentAssessment.csv` to `data/oulad_data/`

---

## Repository Structure

```
dropout-risk-prediction/
├── data/                          ← datasets go here (gitignored)
│   ├── data.csv                   ← UCI dataset (semicolon-separated)
│   └── oulad_data/
│       ├── studentInfo.csv
│       └── studentAssessment.csv
├── outputs/
│   ├── figures/                   ← all generated figures (fig1–fig25)
│   └── *.csv, *.json              ← results tables, hyperparameters
├── config.py                      ← centralised configuration & constants
├── phase1_eda.py                  ← exploratory data analysis
├── phase2_modelling.py            ← baseline model training & evaluation
├── phase3_advanced.py             ← hyperparameter tuning & advanced analysis
├── phase4_cross_validation.py     ← cross-dataset validation (UCI vs OULAD)
├── requirements.txt               ← pinned Python dependencies
├── .gitignore
└── README.md
```

---

## Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/Stephenoke14/SRRA-student-retention-risk.git
cd dropout-risk-prediction
```

### 2. Create a virtual environment
```bash
python -m venv dropout_env
# Windows:
dropout_env\Scripts\activate
# macOS/Linux:
source dropout_env/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add datasets
Download both datasets and place them as described in the **Datasets** section above.

---

## Running the Pipeline

The phases must be run **in order** — each phase depends on outputs from the previous one.

```bash
python phase1_eda.py               # EDA → outputs/data_processed_phase1.csv
python phase2_modelling.py         # Baseline models → outputs/full_results_summary.csv
python phase3_advanced.py          # Tuned models → outputs/phase3_full_results.csv
python phase4_cross_validation.py  # Cross-dataset → outputs/phase4_cross_dataset_results.csv
```

All figures are saved to `outputs/figures/`. All results tables are saved to `outputs/`.

**Expected runtime:** Phase 1 (~1 min), Phase 2 (~3 min), Phase 3 (~20–40 min due to hyperparameter search), Phase 4 (~10 min).

---

## Methods Summary

| Phase | Key Operations |
|-------|---------------|
| Phase 1 | EDA, target binarisation, correlation analysis, class imbalance detection |
| Phase 2 | SMOTE balancing, 3-model baseline (LR, DT, RF), 10-fold CV, SHAP explainability |
| Phase 3 | VIF analysis, SMOTE vs ADASYN, GridSearch/RandomizedSearch tuning, XGBoost added, threshold optimisation, calibration, learning curves, fairness audit, advanced SHAP |
| Phase 4 | UCI model rebuild, OULAD preprocessing, in-domain + cross-dataset evaluation, ranking consistency analysis |

---

## Results Summary (UCI Dataset — Tuned Models)

| Model | Accuracy | F1 | ROC-AUC |
|-------|----------|----|---------|
| Random Forest | **0.888** | **0.817** | **0.931** |
| XGBoost | 0.884 | 0.814 | 0.927 |
| Logistic Regression | 0.862 | 0.784 | 0.919 |
| Decision Tree | 0.853 | 0.769 | 0.888 |

---

## Key Findings

- **Consistent ranking** across UCI and OULAD datasets (4/4 models in same order)
- **Top dropout predictors:** Curricular units approved (2nd semester), tuition fee status, first-semester academic performance
- **Fairness audit:** Scholarship holders and students aged ≤21 showed below-threshold recall (0.621 and 0.675), indicating the model may under-identify at-risk students in these subgroups
- **Cross-dataset generalisation:** F1 degradation of ~11% from UCI (in-domain) to OULAD (cross-domain), indicating reasonable but imperfect transfer across institutional contexts

---

## Configuration

All global parameters (random seeds, file paths, model colours, CV folds) are centralised in `config.py`. Edit this file to adjust paths or experimental settings without modifying individual phase scripts.

---

## License

This project is released under the MIT License. The datasets are subject to their own separate licenses — see the source links above.

---

## Citation

If referencing this work:

> Oke, S. (2026). *Machine Learning Approaches for Student Retention Risk Assessment*.
