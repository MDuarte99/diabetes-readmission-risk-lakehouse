-- NOT EXISTS vs NOT IN with NULL handling
-- Demonstrates the difference in behavior with NULL values

-- Setup: patients who never got readmitted
-- NOT EXISTS: safe with NULLs, more efficient
SELECT DISTINCT patient_nbr
FROM {catalog}.{schema}.diabetes_gold g1
WHERE NOT EXISTS (
  SELECT 1
  FROM {catalog}.{schema}.diabetes_gold g2
  WHERE g2.patient_nbr = g1.patient_nbr
    AND g2.readmitted_30d = 1
)
ORDER BY patient_nbr;

-- NOT IN: returns NO rows if any readmitted_30d IS NULL (because NULL comparisons are UNKNOWN)
-- This is a gotcha! NOT IN (1, NULL) is UNKNOWN, so the entire NOT IN is UNKNOWN -> FALSE
-- Only use NOT IN if you're certain the subquery has no NULLs
SELECT DISTINCT patient_nbr
FROM {catalog}.{schema}.diabetes_gold
WHERE patient_nbr NOT IN (
  SELECT patient_nbr
  FROM {catalog}.{schema}.diabetes_gold
  WHERE readmitted_30d = 1
)
ORDER BY patient_nbr;

-- COMMENT: Both should return the same result here (readmitted_30d is 0/1, no NULLs).
-- But if readmitted_30d had NULLs, NOT EXISTS would work, NOT IN would fail silently.
-- Preference: use NOT EXISTS for safety and clarity.
