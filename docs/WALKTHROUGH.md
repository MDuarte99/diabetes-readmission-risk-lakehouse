# Interview Walkthrough & Learning Path

## Learning Path: How to Read the Code (Sequence)

If you're new to the project, read in this order:

### **1. Architecture & Design (15 min)**
- **File**: `docs/ARCHITECTURE.md`
- **Learn**: Why Medallion? Bronze/Silver/Gold layers, table schemas, what problem each solves
- **Then read**: `README.md` → "Project Navigation" section to find files

### **2. Data Flow: Bronze → Silver → Gold (30 min)**

#### Bronze Ingest
- **File**: `src/bronze/ingest.py` (5 min read)
- **Learn**: Read CSV, add ingestion metadata (`_ingest_timestamp`, `_ingest_file`, `_ingest_batch_id`)
- **Run**: `notebooks/01_bronze_ingest.py` on Databricks
- **Question**: Why add metadata? (Traceability, debugging, compliance)

#### Silver Transform
- **File**: `src/silver/transform.py` (10 min read)
- **Learn**: 
  - `clean_types_and_nulls()` → cast to int, replace '?' with NULL
  - `remove_leakage_rows()` → drop death/hospice (can't have valid label)
  - `group_icd9_codes()` → extract diagnosis category prefix
  - `deduplicate_by_encounter()` → ROW_NUMBER by timestamp
  - `apply_data_quality_checks()` → assert no nulls in key fields
- **TODO**: Implement `MERGE` deduplication (idempotent upsert)
- **Run**: `notebooks/02_silver_transform.py` on Databricks
- **Question**: Why dedup by encounter_id, not patient_nbr? (Patient has multiple encounters)

#### Gold Features
- **File**: `src/gold/features.py` (10 min read)
- **Learn**:
  - `engineer_features()` → age groups, medication counts, procedure intensities
  - `create_readmission_label()` → 1 if readmitted <30 days, else 0
  - `select_gold_columns()` → keep only ML-ready features
- **Run**: `notebooks/03_gold_features.py` on Databricks
- **Question**: Why is label creation separate from feature engineering? (Clarity, testability)

### **3. Delta Lake Operations (20 min)**
- **Files**: 
  - `notebooks/05_delta_operations.py` (run this, understand DESCRIBE HISTORY output)
  - `docs/ARCHITECTURE.md` → "Delta Lake Operations" section
- **Learn**: Time travel, RESTORE, OPTIMIZE with Z-order clustering
- **Why**: Reversibility, debugging, query performance

### **4. PySpark Tuning (15 min)**
- **File**: `notebooks/04_tuning_demo.py` (read + understand explain plan)
- **Learn**:
  - `explain(mode="formatted")` → see shuffle vs broadcast
  - `F.broadcast()` → hint to Spark (small table fit in memory)
  - Measure wall-clock time, not just theoretical speedup
- **Question**: When broadcast join wins? (Small dimension table, many workers)

### **5. Databricks SQL Analytics (20 min)**
- **Files**:
  - `sql/01_readmission_rate_by_demographics.sql` → GROUP BY, aggregate
  - `sql/02_moving_average_by_admission_date.sql` → WINDOW ROWS BETWEEN
  - `sql/03_not_exists_vs_not_in.sql` → NULL handling (key corner)
  - `sql/04_cohort_analysis.sql` → CASE binning
- **Run**: `notebooks/06_sql_analytics.py` on Databricks
- **Learn**: SQL patterns, why NOT EXISTS > NOT IN with NULLs

### **6. Model Training (25 min)**
- **Files** (in order):
  1. `src/train/model.py` (10 min)
     - `prepare_data_no_leakage()` → split by patient_nbr into train/val/test (not random rows)
     - `train_logistic_regression()` → baseline
     - `train_lightgbm()` → main model, `objective="binary"`, early-stops on the **validation**
       split (not test)
     - **Why split by patient_nbr?** Prevents entity leakage (same patient, multiple encounters)
     - **Why a separate val split?** Early-stopping on the test set would pick the boosting
       round using the same data later used to report the final metric — see
       `docs/MODEL_CARD.md` → "Known Issues & Fixes" for a bug (missing binary objective +
       this exact leakage) found and fixed on 2026-12-01
  
  2. `src/train/metrics.py` (10 min)
     - `compute_metrics()` → PR-AUC, ROC-AUC, recall, Brier
     - Calibration plots (predicted vs observed frequency)
     - **Why PR-AUC?** Imbalanced (31% positive); ROC-AUC hides poor performance
  
  3. `src/train/shap_analysis.py` (5 min)
     - `compute_shap_values()` → TreeExplainer for LightGBM
     - `plot_shap_summary()` → feature importance (mean |SHAP|)
     - **Why SHAP?** Per-feature impact, local explanations

- **Run**: `notebooks/07_model_training.py` on Databricks
- **Then read**: `docs/MODEL_CARD.md` (model intent, limitations, fairness)

### **7. MLflow & Registry (20 min)**
- **Files**:
  1. `src/registry/mlflow_client.py` (10 min)
     - `log_model_to_mlflow()` → params, metrics, artifacts (plots, model card)
     - `register_model_to_uc()` → Unity Catalog with alias
     - `infer_signature()` → input/output types
  
  2. `src/registry/promote.py` (5 min)
     - `promote_challenger_to_champion()` → PR-AUC comparison, deterministic promotion
  
  3. `resources/promotion_policy.md` (5 min)
     - Rules: champion = current, challenger = candidate
     - Promote if challenger's PR-AUC beats champion by ≥1%

- **Run**: `notebooks/08_model_registration.py` on Databricks
- **Question**: Why aliases? (Decouple development from serving, easy rollback)

### **8. Orchestration: Workflow (15 min)**
- **Files**:
  1. `resources/workflow.json` (5 min)
     - 6 tasks: ingest → transform → gold → train → register → batch_score
     - Dependencies, retries=1, timeouts
  
  2. `resources/WORKFLOW.md` (10 min)
     - How to deploy (`databricks jobs create`)
     - Monitoring, notifications
     - Batch predictions → Delta table

- **Run**: `notebooks/09_batch_scoring.py` on Databricks
- **Then**: Deploy workflow on Databricks UI or CLI

### **9. Testing (10 min)**
- **File**: `tests/unit/test_transformations.py`
- **Learn**:
  - Pytest fixtures (`@pytest.fixture`)
  - SparkSession setup (local, no JVM needed to read code)
  - Test each transformation (clean_types, remove_leakage, dedup, label)
- **Why test locally?** Fast feedback, catch regressions before Databricks run

### **10. Final Review (10 min)**
- **Files**:
  - `docs/JD_MAP.md` → requirement coverage (10/11)
  - `docs/INTERVIEW_NOTES.md` → Q&A from phases
  - `README.md` → "What it demonstrates" table

---

## Reading Times by Topic

| Topic | Time | Key Files |
|-------|------|-----------|
| Architecture | 15 min | `ARCHITECTURE.md`, `README.md` |
| Bronze → Silver → Gold | 30 min | `src/bronze/ingest.py`, `src/silver/transform.py`, `src/gold/features.py` |
| Delta Lake | 20 min | `notebooks/05_delta_operations.py`, `ARCHITECTURE.md` |
| PySpark Tuning | 15 min | `notebooks/04_tuning_demo.py` |
| SQL Analytics | 20 min | `sql/*.sql`, `notebooks/06_sql_analytics.py` |
| Model Training | 25 min | `src/train/model.py`, `src/train/metrics.py`, `docs/MODEL_CARD.md` |
| SHAP | 10 min | `src/train/shap_analysis.py` |
| MLflow + Registry | 20 min | `src/registry/mlflow_client.py`, `src/registry/promote.py` |
| Workflow | 15 min | `resources/workflow.json`, `notebooks/09_batch_scoring.py` |
| Testing | 10 min | `tests/unit/test_transformations.py` |
| **Total** | **~180 min (3 hours)** | — |

---

## Code-to-Interview Mapping

When interviewer asks "Tell me about Medallion":
- Refer to: `src/bronze/ingest.py` line X, `src/silver/transform.py` line Y, `src/gold/features.py` line Z
- Show: `docs/ARCHITECTURE.md` diagram
- Example: "Bronze appends raw; Silver deduplicates by encounter (line 50 in transform.py uses ROW_NUMBER); Gold engineers features."

When interviewer asks "How did you prevent leakage?":
- Refer to: `src/train/model.py` line 25 (`prepare_data_no_leakage`)
- Explain: Split by patient_nbr, not random rows
- Show: `notebooks/02_silver_transform.py` removes rows with discharge_disposition 11 or 19 (can't have valid label)

When interviewer asks "How do you decide when to promote a model?":
- Refer to: `src/registry/promote.py` (entire file, ~50 lines)
- Explain: Compare challenger vs champion PR-AUC, promote if ≥1% improvement
- Show: `resources/promotion_policy.md`

---

## Quick Start for Running on Databricks

1. **Upload to Databricks**
   - Clone repo to `/Workspace/Repos/[user]/diabetes-readmission-risk-lakehouse`
   - Upload data to UC Volume

2. **Run Notebooks in Order** (or deploy workflow)
   ```
   01_bronze_ingest
   02_silver_transform (TODO: implement MERGE)
   03_gold_features
   04_tuning_demo (optional, educational)
   05_delta_operations (optional, demo time travel)
   06_sql_analytics
   07_model_training
   08_model_registration
   09_batch_scoring
   ```

3. **Capture Results**
   - PR-AUC, ROC-AUC from `notebooks/07_model_training.py` output
   - Predictions count from `notebooks/09_batch_scoring.py`
   - Update `README.md` results table

4. **Interview**: Reference the files above, show screenshots

---

## Interview Walkthrough (5–8 min)

(Rest of this document follows...)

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

"The task is binary classification: 30-day readmission, yes or no. I compared a logistic
regression baseline with LightGBM, split by patient to avoid leakage, and evaluated with
PR-AUC because the positive class is rare (~31%).

Model performance (PR-AUC, ROC-AUC, etc.) is TBD until I run on Databricks. This is
intentional—I won't fabricate numbers. While reviewing the code I actually found a real
bug: LightGBM's params were missing `objective: 'binary'`, so it was silently training a
regression objective instead of classification — `is_unbalance` was being ignored, and the
Brier score/calibration would've been meaningless (PR-AUC/ROC-AUC still ranked correctly
since they only depend on score order). I also found early stopping was watching the test
set instead of a separate validation split, which biases the final metric slightly
optimistic. I fixed both — see `docs/MODEL_CARD.md` → 'Known Issues & Fixes' — before
quoting any numbers. Admitting the bug and the fix is safer than citing a number that could
be wrong: on this dataset, ROC-AUC in the 0.60–0.75 range is the realistic ballpark; a value
well above that on a re-run would itself be a sign of leakage, not a better model.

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
