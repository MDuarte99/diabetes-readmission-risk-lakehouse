# Databricks notebook source
"""
Phase 1: Silver Transform
Clean types, handle ?, remove leakage rows, deduplicate, add ICD-9 categories, data quality checks.

TODO: Implement MERGE-based deduplication.
"""

import sys
REPO_ROOT = "/Workspace" + dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get().split("/notebooks/")[0].removeprefix("/Workspace")
sys.path.insert(0, REPO_ROOT)

from src.silver.transform import transform_bronze_to_silver
import yaml
from pyspark.sql import functions as F

# Load config
with open(f"{REPO_ROOT}/config.yaml") as f:
    config = yaml.safe_load(f)

catalog = config["catalog"]
schema = config["schema"]
bronze_table = config["bronze_table"].format(catalog=catalog, schema=schema)
silver_table = config["silver_table"].format(catalog=catalog, schema=schema)

print(f"Bronze: {bronze_table}")
print(f"Silver: {silver_table}")

# Transform
df_silver = transform_bronze_to_silver(spark, bronze_table, silver_table)

# MERGE-based Deduplication (TODO for you)
# =====================================================
# Replace the append mode in transform_bronze_to_silver with:
#
# df.write \
#   .format("delta") \
#   .mode("overwrite") \
#   .option("mergeSchema", "true") \
#   .saveAsTable(silver_table)
#
# Then implement MERGE to deduplicate by encounter_id:
#
# Example:
# spark.sql(f"""
#   MERGE INTO {silver_table} t USING (
#     SELECT * FROM (
#       SELECT *, ROW_NUMBER() OVER (PARTITION BY encounter_id ORDER BY _ingest_timestamp) as rn
#       FROM {silver_table}
#     ) WHERE rn = 1
#   ) s ON t.encounter_id = s.encounter_id
#   WHEN MATCHED THEN UPDATE SET *
#   WHEN NOT MATCHED THEN INSERT *
# """)
#
# Hint: ROW_NUMBER() gives you the first (most recent) row per encounter.
# MERGE INTO keeps only the latest version.

print("\n=== Silver Sample ===")
df_silver.limit(5).display()

print("\n=== Row Count ===")
print(f"Total: {df_silver.count()} rows")
