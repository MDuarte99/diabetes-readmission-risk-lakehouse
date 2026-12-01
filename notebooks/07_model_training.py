# Databricks notebook source
"""
Phase 3: Model Training
LightGBM + Logistic Regression baselines.
Imbalance handling, metrics (PR-AUC, ROC-AUC, recall, Brier, calibration), SHAP.
"""

import sys
REPO_ROOT = "/Workspace" + dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get().split("/notebooks/")[0].removeprefix("/Workspace")
sys.path.insert(0, REPO_ROOT)

import yaml
import numpy as np
import pandas as pd
from src.train.model import prepare_data_no_leakage, compare_models
from src.train.metrics import plot_calibration_curve, plot_roc_curve, plot_pr_curve
from src.train.shap_analysis import compute_shap_values, plot_shap_summary

# Load config
with open(f"{REPO_ROOT}/config.yaml") as f:
    config = yaml.safe_load(f)

catalog = config["catalog"]
schema = config["schema"]
gold_table = config["gold_table"].format(catalog=catalog, schema=schema)

print(f"Gold table: {gold_table}")

# 1. Load Gold data
print("\n=== Loading Gold data ===")
df_gold = spark.read.table(gold_table).toPandas()
print(f"Loaded {len(df_gold)} rows")

# 2. Prepare features and target
print("\n=== Preparing data (no leakage by patient_nbr) ===")
feature_cols = [c for c in df_gold.columns if c not in ["readmitted_30d", "encounter_id", "patient_nbr", "admission_date", "discharge_date"]]
X = df_gold[["patient_nbr"] + feature_cols]
y = df_gold["readmitted_30d"]

print(f"Features: {feature_cols}")
print(f"Target distribution: {y.value_counts().to_dict()}")

# Split by patient (no leakage): train / val / test.
# val is held out from the training patients and is used ONLY for LightGBM
# early stopping -- test is never touched until final metrics are computed.
X_train, X_val, X_test, y_train, y_val, y_test = prepare_data_no_leakage(
    X, y, split_key="patient_nbr", test_size=0.2, val_size=0.1
)

# 3. Train models
print("\n=== Training models ===")
results = compare_models(X_train, y_train, X_val, y_val, X_test, y_test)

# 4. Compare metrics
print("\n=== Model Comparison ===")
comparison = pd.DataFrame({
    "logistic_regression": results["logistic_regression"]["metrics"],
    "lightgbm": results["lightgbm"]["metrics"],
})
print(comparison.to_string())

# 5. SHAP analysis (for LightGBM)
print("\n=== SHAP Feature Importance ===")
lgb_model = results["lightgbm"]["model"]
X_test_array = X_test.values

try:
    explainer, shap_values = compute_shap_values(lgb_model, X_test_array)
    fig = plot_shap_summary(explainer, shap_values, X_test_array, feature_cols)
    displayHTML(fig.to_html())
except Exception as e:
    print(f"SHAP error: {e}")

# 6. Calibration & ROC plots
print("\n=== Model Calibration & ROC ===")
lgb_pred = results["lightgbm"]["pred"]

fig_cal = plot_calibration_curve(y_test.values, lgb_pred, model_name="LightGBM")
fig_roc = plot_roc_curve(y_test.values, lgb_pred, model_name="LightGBM")
fig_pr = plot_pr_curve(y_test.values, lgb_pred, model_name="LightGBM")

displayHTML(fig_cal.to_html())
displayHTML(fig_roc.to_html())
displayHTML(fig_pr.to_html())

print("\n✓ Training complete")
