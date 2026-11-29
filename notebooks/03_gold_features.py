# Databricks notebook source
"""
Phase 1: Gold Features
Feature engineering and label creation.
One row per admission with features and 30-day readmission label.
"""

import sys
REPO_ROOT = "/Workspace" + dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get().split("/notebooks/")[0].removeprefix("/Workspace")
sys.path.insert(0, REPO_ROOT)

from src.gold.features import transform_silver_to_gold
import yaml

# Load config
with open(f"{REPO_ROOT}/config.yaml") as f:
    config = yaml.safe_load(f)

catalog = config["catalog"]
schema = config["schema"]
silver_table = config["silver_table"].format(catalog=catalog, schema=schema)
gold_table = config["gold_table"].format(catalog=catalog, schema=schema)

print(f"Silver: {silver_table}")
print(f"Gold: {gold_table}")

# Transform
df_gold = transform_silver_to_gold(spark, silver_table, gold_table)

print("\n=== Gold Sample ===")
df_gold.limit(5).display()

print("\n=== Gold Schema ===")
df_gold.printSchema()

print("\n=== Label Distribution ===")
df_gold.groupBy("readmitted_30d").count().display()
