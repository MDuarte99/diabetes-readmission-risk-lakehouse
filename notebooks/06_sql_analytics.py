# Databricks notebook source
"""
Phase 2: Databricks SQL Analytics
Readmission rate by demographics, moving averages, NOT EXISTS patterns, cohort analysis.
"""

import sys
REPO_ROOT = "/Workspace" + dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get().split("/notebooks/")[0].removeprefix("/Workspace")
sys.path.insert(0, REPO_ROOT)

import yaml

# Load config
with open(f"{REPO_ROOT}/config.yaml") as f:
    config = yaml.safe_load(f)

catalog = config["catalog"]
schema = config["schema"]
gold_table = config["gold_table"].format(catalog=catalog, schema=schema)

# 1. Readmission rate by demographics
print("\n=== Readmission Rate by Age Group & Diagnosis ===")
query1 = f"""
SELECT
  age_group,
  diag_1_category,
  COUNT(*) as total_admissions,
  SUM(readmitted_30d) as readmitted_count,
  ROUND(100.0 * SUM(readmitted_30d) / COUNT(*), 2) as readmission_rate_pct
FROM {gold_table}
GROUP BY age_group, diag_1_category
ORDER BY readmission_rate_pct DESC
LIMIT 20
"""
spark.sql(query1).display()

# 2. Moving average readmission rate
print("\n=== 30-Day Moving Average Readmission Rate ===")
query2 = f"""
SELECT
  admission_date,
  COUNT(*) OVER (ORDER BY admission_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) as admissions_30d,
  ROUND(
    100.0 * SUM(readmitted_30d) OVER (ORDER BY admission_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW)
    / COUNT(*) OVER (ORDER BY admission_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW),
    2
  ) as moving_avg_readmission_pct
FROM {gold_table}
ORDER BY admission_date DESC
LIMIT 50
"""
spark.sql(query2).display()

# 3. NOT EXISTS example: patients never readmitted
print("\n=== Patients Never Readmitted (NOT EXISTS pattern) ===")
query3 = f"""
SELECT COUNT(DISTINCT patient_nbr) as never_readmitted
FROM {gold_table} g1
WHERE NOT EXISTS (
  SELECT 1
  FROM {gold_table} g2
  WHERE g2.patient_nbr = g1.patient_nbr
    AND g2.readmitted_30d = 1
)
"""
spark.sql(query3).display()

# 4. Cohort analysis by length of stay
print("\n=== Cohort Analysis: Readmission by LOS ===")
query4 = f"""
SELECT
  CASE
    WHEN time_in_hospital <= 3 THEN 'short (<=3d)'
    WHEN time_in_hospital <= 7 THEN 'medium (4-7d)'
    WHEN time_in_hospital <= 14 THEN 'long (8-14d)'
    ELSE 'very_long (>14d)'
  END as los_category,
  COUNT(*) as admissions,
  SUM(readmitted_30d) as readmitted,
  ROUND(100.0 * SUM(readmitted_30d) / COUNT(*), 2) as readmission_rate_pct
FROM {gold_table}
GROUP BY los_category
ORDER BY
  CASE
    WHEN los_category = 'short (<=3d)' THEN 1
    WHEN los_category = 'medium (4-7d)' THEN 2
    WHEN los_category = 'long (8-14d)' THEN 3
    ELSE 4
  END
"""
spark.sql(query4).display()

print("\n✓ SQL analytics complete")
