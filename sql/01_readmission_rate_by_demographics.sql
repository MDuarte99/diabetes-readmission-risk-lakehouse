-- Readmission rate by age group and primary diagnosis
-- Demonstrates aggregation, windowing, and categorical slicing

SELECT
  age_group,
  diag_1_category,
  COUNT(*) as total_admissions,
  SUM(readmitted_30d) as readmitted_count,
  ROUND(100.0 * SUM(readmitted_30d) / COUNT(*), 2) as readmission_rate_pct,
  COUNT(DISTINCT patient_nbr) as unique_patients
FROM
  {catalog}.{schema}.diabetes_gold
GROUP BY
  age_group, diag_1_category
ORDER BY
  readmission_rate_pct DESC, total_admissions DESC;
