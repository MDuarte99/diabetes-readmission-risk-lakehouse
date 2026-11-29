# Databricks notebook source
"""
Phase 1: Delta Lake Operations Demo
Time travel, RESTORE, OPTIMIZE with Z-order clustering.
"""

import sys
REPO_ROOT = "/Workspace" + dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get().split("/notebooks/")[0].removeprefix("/Workspace")
sys.path.insert(0, REPO_ROOT)

import yaml
from pyspark.sql import functions as F
from delta.tables import DeltaTable

# Load config
with open(f"{REPO_ROOT}/config.yaml") as f:
    config = yaml.safe_load(f)

catalog = config["catalog"]
schema = config["schema"]
gold_table = config["gold_table"].format(catalog=catalog, schema=schema)

print(f"Gold table: {gold_table}")

# 1. TIME TRAVEL
# =====================================================
print("\n=== Delta Time Travel ===")

# Get current row count
df_current = spark.read.table(gold_table)
current_count = df_current.count()
print(f"Current version row count: {current_count}")

# Query version 0 (original)
try:
    df_version0 = spark.read.option("versionAsOf", 0).table(gold_table)
    print(f"Version 0 row count: {df_version0.count()}")
except Exception as e:
    print(f"Note: {e}")

# Query by timestamp (if multiple writes exist)
try:
    df_history = spark.sql(f"DESCRIBE HISTORY {gold_table} LIMIT 5")
    df_history.display()
except Exception as e:
    print(f"Note: {e}")

# 2. OPTIMIZE with Z-order
# =====================================================
print("\n=== Delta OPTIMIZE with Z-order ===")

try:
    spark.sql(f"OPTIMIZE {gold_table} ZORDER BY (diag_1_category, age_group)")
    print(f"✓ Optimized {gold_table} with Z-order on (diag_1_category, age_group)")
except Exception as e:
    print(f"Note: {e}")

# 3. RESTORE (rollback to previous version)
# =====================================================
print("\n=== Delta RESTORE (example) ===")

# Show table history
try:
    history = spark.sql(f"DESCRIBE HISTORY {gold_table}")
    print(f"Table history (last 3 versions):")
    history.limit(3).display()

    # To restore to version N:
    # spark.sql(f"RESTORE TABLE {gold_table} TO VERSION <N>")
    # Note: Run this only if you need to rollback.

except Exception as e:
    print(f"Note: {e}")

# 4. CHECK FILE COUNT
# =====================================================
print("\n=== Delta Table Stats ===")

try:
    dt = DeltaTable.forName(spark, gold_table)
    detail = dt.detail()
    detail.display()
except Exception as e:
    print(f"Note: {e}")

print("\n✓ Delta operations demo complete")
