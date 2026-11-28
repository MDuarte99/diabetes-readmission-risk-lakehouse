-- 30-day moving average of readmission rate over time
-- Window function: ROW_BETWEEN to compute rolling statistics

SELECT
  admission_date,
  readmitted_30d,
  COUNT(*) OVER (ORDER BY admission_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) as admissions_30d_window,
  ROUND(
    100.0 * SUM(readmitted_30d) OVER (ORDER BY admission_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW)
    / COUNT(*) OVER (ORDER BY admission_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW),
    2
  ) as moving_avg_readmission_rate_pct
FROM
  {catalog}.{schema}.diabetes_gold
ORDER BY
  admission_date;
