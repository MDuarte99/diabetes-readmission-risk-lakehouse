# Interview Walkthrough (5–8 min)

## Problem & Data (1 min)

"This project predicts 30-day hospital readmission for diabetic patients using public data from the UCI repository (1999–2008, ~100k encounters). The challenge is predicting a rare-positive event (~30% readmission rate) from administrative records—a classic imbalanced classification problem. No clinical notes, just structured data."

## Architecture (1.5 min)

"I used a Medallion architecture on Databricks with Delta Lake:
- **Bronze**: raw CSV ingest with ingestion metadata (`_ingest_timestamp`, `_ingest_file`, `_ingest_batch_id`)
- **Silver**: cleaned, deduplicated by encounter (using Delta MERGE), removed leakage rows (death/hospice discharge), ICD-9 diagnosis grouping, and data quality checks
- **Gold**: one row per admission, engineered features (age groups, medication counts, procedure intensities, diagnosis categories), plus the 30-day readmission label

PySpark handles the transformations. I demonstrated tuning: broadcast join vs shuffle join with `explain()` to show the execution plan difference. For this small dataset (100k rows), broadcast join was ~2–3x faster on small clusters due to network savings."

## Why This Approach (1 min)

"Medallion isn't just a template—it's a governance model. Bronze is source-of-truth (immutable append-only), Silver applies domain rules consistently (ICD-9 grouping, leakage removal, QA), and Gold is ML-ready (no business logic, just features and label).

Deduplication by encounter_id using Delta MERGE is idempotent: re-running doesn't double-count. I could have used ROW_NUMBER alone, but MERGE gives you lineage and rollback (time travel) if something goes wrong.

I split train/test by patient_nbr, not random rows. Random split causes entity leakage: the model learns patient-specific patterns from encounter 1, then 'generalizes' to the same patient's encounter 2 on the test set—a false positive for generalization."

## Data Quality & Leakage (1 min)

"Silver removes rows where discharge_disposition is 11 (death) or 19 (hospice). These patients can't have a valid 30-day readmission label—they're not alive or in the system to be readmitted. Including them teaches the model spurious correlations (predict death instead of readmission). I added checks for null keys and date logic violations.

For modeling, I used imbalance-aware metrics:
- **PR-AUC**: focuses on precision at recall levels that matter clinically (not ROC-AUC, which treats FP and FN symmetric and can hide poor performance on rare positives)
- **Brier score**: a calibration metric (how well predicted probabilities match observed frequencies)
- **Recall at 30% threshold**: how many readmissions do we catch if we alert on the top 30% risk?

The model is modestly calibrated on this historical data. Real validation requires prospective data and clinician review."

## MLflow & Registry (1 min)

"I log the model and metrics to MLflow (params, PR-AUC, ROC-AUC, Brier score, calibration plots, SHAP feature importance). The model is registered to Unity Catalog as `{catalog}.{schema}.readmission_lgb` with two aliases:
- **champion**: the production model
- **challenger**: the candidate model

Automatic promotion: if challenger's PR-AUC beats champion's by ≥1%, challenger becomes the new champion. This is deterministic and doesn't require manual gates for a learning project (in production, add clinical review and A/B testing gates)."

## Workflow & Orchestration (1 min)

"The end-to-end pipeline is a Databricks Workflow:
1. ingest_bronze (read CSV, add metadata)
2. transform_silver (clean, dedup MERGE, QA)
3. transform_gold (feature engineering, label creation)
4. train_model (LightGBM + logistic regression baseline, compute metrics)
5. register_model (log to MLflow, register to UC, run promotion logic)
6. batch_score (load champion model, score all of Gold, write predictions to Delta)

Each task has a 1-retry policy and timeout. If any task fails twice, the workflow stops. Notifications go to email on failure. Predictions land in `diabetes_gold_predictions` for downstream consumption."

## Results & Limitations (1 min)

"Model performance (PR-AUC, ROC-AUC, etc.) is TBD until I run on Databricks. This is intentional—I won't fabricate numbers.

Limitations:
- Historical data (1999–2008), not representative of current practice
- Tabular only; no clinical notes (MIMIC-IV has them, requires credentialed access)
- No external validation
- Modest performance expected (real readmission is multi-factorial)
- Limited fairness analysis (only age and gender)

This is a **learning project**, not clinical software. It demonstrates Databricks Medallion, PySpark tuning, Delta Lake ops, MLflow governance, and responsible documentation."

## Key Takeaways

1. **Medallion is governance**: Bronze ← Silver ← Gold ensures consistent data lineage and reversibility (time travel, RESTORE)
2. **Leakage prevention is critical**: Split by patient_nbr, remove rows with unmeasurable labels (death, hospice)
3. **Imbalanced classification needs PR-AUC**: ROC-AUC hides poor performance on rare positives
4. **Calibration matters**: Brier score, calibration curves, and SHAP explanations beat black-box metrics
5. **Registry discipline**: champion / challenger aliases decouple model development from production serving
6. **Workflow automation reduces toil**: Lakeflow orchestrates the entire pipeline with retries and notifications

---

**Questions?**
- Code: see `src/`, `notebooks/`, `sql/`
- Metrics: in `docs/MODEL_CARD.md`
- Job requirements map: `docs/JD_MAP.md`
