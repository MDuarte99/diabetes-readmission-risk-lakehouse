# Databricks notebook source
"""
Phase 1: Bronze Ingest
Read diabetic_data.csv from UC Volume, create Bronze table with ingestion metadata.
"""

import sys
REPO_ROOT = "/Workspace" + dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get().split("/notebooks/")[0].removeprefix("/Workspace")
sys.path.insert(0, REPO_ROOT)

from src.bronze.ingest import ingest_csv_to_bronze
import yaml

# Load config
with open(f"{REPO_ROOT}/config.yaml") as f:
    config = yaml.safe_load(f)

catalog = config["catalog"]
schema = config["schema"]
input_csv = config["input_csv"].format(catalog=catalog, schema=schema)
bronze_table = config["bronze_table"].format(catalog=catalog, schema=schema)

print(f"Config loaded: catalog={catalog}, schema={schema}")
print(f"Input CSV: {input_csv}")
print(f"Bronze table: {bronze_table}")

# Ingest
df_bronze = ingest_csv_to_bronze(spark, input_csv, bronze_table, catalog, schema)

# Show sample
print("\n=== Bronze Sample ===")
df_bronze.limit(5).display()

# Schema check
print("\n=== Bronze Schema ===")
df_bronze.printSchema()
