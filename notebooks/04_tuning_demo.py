# Databricks notebook source
"""
Phase 1: PySpark Tuning Demo
Compare broadcast join vs shuffle join performance.
Measure wall-clock time on a scaled-up copy of the data.
"""

import sys
REPO_ROOT = "/Workspace" + dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get().split("/notebooks/")[0].removeprefix("/Workspace")
sys.path.insert(0, REPO_ROOT)

import yaml
import time
from pyspark.sql import functions as F

# Load config
with open(f"{REPO_ROOT}/config.yaml") as f:
    config = yaml.safe_load(f)

catalog = config["catalog"]
schema = config["schema"]
gold_table = config["gold_table"].format(catalog=catalog, schema=schema)

print(f"Gold table: {gold_table}")

# Read Gold
df_gold = spark.read.table(gold_table)
print(f"Original size: {df_gold.count()} rows")

# Scale up: cross join to replicate data (simulate larger dataset)
# WARNING: Cross join is expensive! This is just for demo.
# In production, use repartition or external scale testing.
print("\nScaling up dataset (cross join with small dimension)...")
scale_factor = 10
df_scaled = df_gold.limit(1000).crossJoin(
    spark.range(1, scale_factor + 1).select(F.col("id").alias("scale_key"))
)
df_scaled.cache()
scaled_size = df_scaled.count()
print(f"Scaled size: {scaled_size} rows")

# Create a lookup table (ICD-9 category -> risk score)
icd9_lookup = spark.createDataFrame([
    ("250", 0.35),  # Diabetes
    ("414", 0.40),  # Cardiovascular
    ("401", 0.38),  # Hypertension
], ["diag_category", "risk_score"])

print("\n=== Shuffle Join (default) ===")
start = time.time()
df_shuffle = df_scaled.join(
    icd9_lookup, df_scaled.diag_1_category == icd9_lookup.diag_category, "left"
)
result_shuffle = df_shuffle.count()
shuffle_time = time.time() - start
print(f"Result rows: {result_shuffle}, Time: {shuffle_time:.2f}s")

print("\n=== Broadcast Join ===")
# Broadcast the small lookup table
icd9_lookup_broadcast = F.broadcast(icd9_lookup)
start = time.time()
df_broadcast = df_scaled.join(
    icd9_lookup_broadcast, df_scaled.diag_1_category == icd9_lookup.diag_category, "left"
)
result_broadcast = df_broadcast.count()
broadcast_time = time.time() - start
print(f"Result rows: {result_broadcast}, Time: {broadcast_time:.2f}s")

# Check execution plan
print("\n=== Shuffle Join Plan ===")
df_shuffle.explain(mode="formatted")

print("\n=== Broadcast Join Plan ===")
df_broadcast.explain(mode="formatted")

# Speedup
speedup = shuffle_time / broadcast_time if broadcast_time > 0 else 1.0
print(f"\n=== RESULTS ===")
print(f"Shuffle join: {shuffle_time:.2f}s")
print(f"Broadcast join: {broadcast_time:.2f}s")
print(f"Speedup: {speedup:.1f}x")
print(f"\nNote: Speedup depends on cluster size, network, and data distribution.")
print(f"On small clusters, broadcast join is often 2-5x faster for small dimension tables.")
