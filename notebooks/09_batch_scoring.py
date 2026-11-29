# Databricks notebook source
"""
Phase 5: Batch Scoring
Score Gold table with champion model, write predictions to Delta.
"""

import sys
REPO_ROOT = "/Workspace" + dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get().split("/notebooks/")[0].removeprefix("/Workspace")
sys.path.insert(0, REPO_ROOT)

import yaml
import pandas as pd
import mlflow

# Load config
with open(f"{REPO_ROOT}/config.yaml") as f:
    config = yaml.safe_load(f)

catalog = config["catalog"]
schema = config["schema"]
gold_table = config["gold_table"].format(catalog=catalog, schema=schema)
model_name = config["model_name"].split(".")[-1]
uc_model_name = f"{catalog}.{schema}.{model_name}"

print(f"=== Batch Scoring ===")
print(f"Gold table: {gold_table}")
print(f"Model: {uc_model_name}@champion")

# 1. Load Gold data
print("\nLoading Gold table...")
df_gold = spark.read.table(gold_table).toPandas()
print(f"Loaded {len(df_gold)} rows")

# 2. Load champion model
print(f"\nLoading champion model...")
try:
    champion_model_uri = f"models:/{uc_model_name}@champion"
    champion_model = mlflow.pyfunc.load_model(champion_model_uri)
    print(f"✓ Loaded champion model")
except Exception as e:
    print(f"⚠ Could not load champion model: {e}")
    print(f"Falling back to loading from MLflow registry...")
    # Fallback: load from last champion run
    champion_model = mlflow.sklearn.load_model(f"models:/{uc_model_name}@champion")

# 3. Prepare features
feature_cols = [c for c in df_gold.columns if c not in ["readmitted_30d", "encounter_id", "patient_nbr", "admission_date", "discharge_date"]]
X_score = df_gold[feature_cols]

print(f"\nFeatures: {len(feature_cols)} columns")

# 4. Score
print(f"\nScoring {len(X_score)} rows...")
predictions = champion_model.predict(X_score)

print(f"✓ Predictions shape: {predictions.shape}")
print(f"✓ Prediction statistics:")
print(f"  - Min: {predictions.min():.4f}")
print(f"  - Mean: {predictions.mean():.4f}")
print(f"  - Max: {predictions.max():.4f}")
print(f"  - % predicted readmitted (>0.5): {(predictions > 0.5).mean() * 100:.1f}%")

# 5. Write predictions to Delta
print(f"\nWriting predictions to Delta...")

predictions_df = df_gold[["encounter_id", "patient_nbr", "admission_date"]].copy()
predictions_df["pred_readmit_proba"] = predictions
predictions_df["pred_readmit_binary"] = (predictions > 0.5).astype(int)
predictions_df["score_timestamp"] = pd.Timestamp.now()

# Write to new table: gold_predictions
predictions_table = f"{catalog}.{schema}.diabetes_gold_predictions"
spark.createDataFrame(predictions_df).write.mode("overwrite").saveAsTable(predictions_table)

print(f"✓ Wrote {len(predictions_df)} predictions to {predictions_table}")

# 6. Summary stats
print(f"\n=== Scoring Summary ===")
print(f"Model: {uc_model_name}@champion")
print(f"Rows scored: {len(predictions)}")
print(f"Predicted high-risk (>0.5): {(predictions > 0.5).sum()} ({(predictions > 0.5).mean() * 100:.1f}%)")
print(f"Output table: {predictions_table}")
print(f"✓ Batch scoring complete")
