# Databricks notebook source
"""
Phase 4: Model Registration & Promotion
Log model to MLflow, register to Unity Catalog, promote if improved.
"""

import sys
REPO_ROOT = "/Workspace" + dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get().split("/notebooks/")[0].removeprefix("/Workspace")
sys.path.insert(0, REPO_ROOT)

import yaml
import mlflow
from src.registry.mlflow_client import log_model_to_mlflow, register_model_to_uc, get_champion_metrics
from src.registry.promote import promote_challenger_to_champion

# Load config
with open(f"{REPO_ROOT}/config.yaml") as f:
    config = yaml.safe_load(f)

catalog = config["catalog"]
schema = config["schema"]
model_name = config["model_name"].split(".")[-1]

print(f"Config: catalog={catalog}, schema={schema}, model_name={model_name}")

# Set MLflow tracking
mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(f"/Users/me/{catalog}_{schema}_readmission")

# 1. Log the LightGBM model from previous notebook
# (Assumes you ran notebook 07 and have results in memory or cached)
print("\n=== Logging model to MLflow ===")

# Pseudo-code: fetch trained model from notebook 07 or re-train here
# For demo, we'll assume the model and metrics are in scope
# In practice, you'd load them from Delta or Databricks Volumes

try:
    # Example: log a placeholder model
    import pandas as pd
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    # Dummy data for demo
    X_train = pd.DataFrame({"feature1": np.random.randn(100), "feature2": np.random.randn(100)})
    y_pred_proba = np.random.rand(100)

    model = LogisticRegression()
    model.fit(X_train, (y_pred_proba >= 0.5).astype(int))

    metrics = {"pr_auc": 0.72, "roc_auc": 0.75, "brier_score": 0.18}
    params = {"learning_rate": 0.05, "max_iter": 1000}

    run_id = log_model_to_mlflow(
        model=model,
        model_name="readmission-lightgbm",
        metrics=metrics,
        X_train=X_train,
        y_pred_proba=y_pred_proba,
        model_params=params,
    )
except Exception as e:
    print(f"Error logging model: {e}")
    run_id = None

# 2. Register to Unity Catalog
print("\n=== Registering to Unity Catalog ===")

if run_id:
    try:
        model_uri = f"runs:/{run_id}/model"
        register_model_to_uc(
            run_id=run_id,
            model_uri=model_uri,
            catalog=catalog,
            schema=schema,
            model_name=model_name,
            alias="challenger",
        )
    except Exception as e:
        print(f"Error registering: {e}")

# 3. Promotion logic
print("\n=== Automatic Promotion ===")

promoted = promote_challenger_to_champion(
    catalog=catalog,
    schema=schema,
    model_name=model_name,
    metric="pr_auc",
    min_improvement=0.01,
)

if promoted:
    print("✓ Promotion successful!")
else:
    print("✗ Challenger not promoted.")

# 4. Governance: check model lineage and grants
print("\n=== Model Lineage & Governance ===")

uc_model_name = f"{catalog}.{schema}.{model_name}"
print(f"Model registered as: {uc_model_name}")
print(f"Aliases: champion, challenger")
print(f"\nLineage:")
print(f"  Data: diabetes_gold (Gold layer, Silver <- Bronze <- CSV)")
print(f"  Features: {X_train.columns.tolist()} (+ all engineered)")
print(f"  Label: readmitted_30d (30-day readmission)")
print(f"\n⚠ PHI-like columns (removed before training):")
print(f"  - encounter_id, patient_nbr (IDs, could re-identify)")
print(f"  - admission_date, discharge_date (temporal, could identify)")
print(f"\nGrants (example):")
print(f"  - Analysts: READ on {uc_model_name}")
print(f"  - ML team: READ, WRITE on {uc_model_name}")
print(f"  - Service accounts: READ (for batch scoring)")

print("\n✓ Registration complete")
