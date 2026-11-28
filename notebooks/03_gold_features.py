# Databricks notebook source
"""
Phase 1: Gold Features
Feature engineering and label creation.
One row per admission with features and 30-day readmission label.
"""

import sys
sys.path.insert(0, "/Workspace/Repos/<user>/diabetes-readmission-risk-lakehouse")

from src.gold.features import transform_silver_to_gold
import yaml

# Load config
with open("/Workspace/Repos/<user>/diabetes-readmission-risk-lakehouse/config.yaml") as f:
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
