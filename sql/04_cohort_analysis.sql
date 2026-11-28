-- Cohort analysis: readmission by time-in-hospital buckets
-- Demonstrates binning and stratification

SELECT
  CASE
    WHEN time_in_hospital <= 3 THEN 'short (<=3d)'
    WHEN time_in_hospital <= 7 THEN 'medium (4-7d)'
    WHEN time_in_hospital <= 14 THEN 'long (8-14d)'
    ELSE 'very_long (>14d)'
  END as los_category,
  COUNT(*) as admissions,
  SUM(readmitted_30d) as readmitted,
  ROUND(100.0 * SUM(readmitted_30d) / COUNT(*), 2) as readmission_rate_pct,
  ROUND(AVG(num_medications), 1) as avg_medications,
  ROUND(AVG(total_procedures), 1) as avg_procedures
FROM
  {catalog}.{schema}.diabetes_gold
GROUP BY
  los_category
ORDER BY
  CASE
    WHEN los_category = 'short (<=3d)' THEN 1
    WHEN los_category = 'medium (4-7d)' THEN 2
    WHEN los_category = 'long (8-14d)' THEN 3
    ELSE 4
  END;
