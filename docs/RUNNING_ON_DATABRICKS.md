# Running on Databricks: Step-by-Step Guide

## Prerequisites

- Databricks workspace (Free Edition works for core pipeline)
- Cluster with PySpark, Python 3.11+
- UCI dataset files (`diabetic_data.csv`, `IDs_mapping.csv`)
- This repository cloned locally

## Step 1: Prepare Databricks Workspace

### 1.1 Create Unity Catalog schema

```sql
-- Run in Databricks SQL
CREATE CATALOG IF NOT EXISTS main;
CREATE SCHEMA IF NOT EXISTS main.diabetes_readmission;

-- Verify
SHOW SCHEMAS IN main;
```

### 1.2 Create UC Volume for raw data

```sql
-- In Databricks SQL
CREATE VOLUME IF NOT EXISTS main.diabetes_readmission.raw;

-- Check
SHOW VOLUMES IN main.diabetes_readmission;
```

### 1.3 Upload data files

**Via Databricks UI:**
1. Catalog → main → diabetes_readmission → raw
2. Upload button → Select `diabetic_data.csv` and `IDs_mapping.csv`
3. Wait for upload to complete

**Via CLI (alternative):**
```bash
databricks fs cp diabetic_data.csv dbfs:/Volumes/main/diabetes_readmission/raw/
databricks fs cp IDs_mapping.csv dbfs:/Volumes/main/diabetes_readmission/raw/
```

---

## Step 2: Clone Repository to Databricks Repos

### 2.1 Use Databricks Repos

1. In Databricks workspace, go to **Repos** (left sidebar)
2. Click **+ Create** → **Clone a Git repo**
3. Paste repo URL: `https://github.com/[your-user]/diabetes-readmission-risk-lakehouse.git`
4. Click **Create repo**
5. Wait for clone to complete

Path will be: `/Workspace/Repos/[your_username]/diabetes-readmission-risk-lakehouse`

### 2.2 Or clone via terminal

```bash
cd /Workspace/Repos/[your_username]
git clone https://github.com/[your-user]/diabetes-readmission-risk-lakehouse.git
```

---

## Step 3: Configure Project

### 3.1 Edit `config.yaml`

Open in Databricks notebook editor:

```bash
# Path: /Workspace/Repos/[user]/diabetes-readmission-risk-lakehouse/config.yaml
```

Update:
```yaml
catalog: main
schema: diabetes_readmission
volume: raw

# Input paths (auto-filled with format)
input_csv: "/Volumes/main/diabetes_readmission/raw/diabetic_data.csv"
ids_mapping: "/Volumes/main/diabetes_readmission/raw/IDs_mapping.csv"

# Keep other defaults or tune hyperparameters
```

### 3.2 Install dependencies (optional in notebooks)

In any notebook cell:
```python
%pip install -q lightgbm shap matplotlib
```

Databricks includes PySpark, MLflow, Pandas by default.

---

## Step 4: Run Pipeline

### **Option A: Run Notebooks Manually (Recommended for Learning)**

1. **Open each notebook** in Databricks UI
2. **Run in order**:

```
📓 01_bronze_ingest.py
   ├─ Reads CSV from UC Volume
   ├─ Creates Bronze table
   └─ Shows sample + schema
   ✅ Expected: Row count printed, Bronze table created

📓 02_silver_transform.py
   ├─ Cleans types, removes leakage rows, deduplicates
   ├─ TODO: Implement MERGE deduplication (see hint in notebook)
   └─ Creates Silver table
   ✅ Expected: Row count after filters, QA checks

📓 03_gold_features.py
   ├─ Engineers features (age groups, medication counts)
   ├─ Creates label (readmitted_30d)
   └─ Creates Gold table
   ✅ Expected: Label distribution, feature schema

📓 04_tuning_demo.py (optional, educational)
   ├─ Shows broadcast vs shuffle join
   ├─ Displays execution plans
   └─ Measures wall-clock time
   ✅ Expected: Timing comparison, speedup factor

📓 05_delta_operations.py (optional, educational)
   ├─ Time travel: query old versions
   ├─ OPTIMIZE with Z-order
   └─ RESTORE example
   ✅ Expected: History output, optimization logs

📓 06_sql_analytics.py
   ├─ Runs SQL queries on Gold
   ├─ Readmission by cohorts, moving averages, NOT EXISTS demo
   └─ Displays 4 result tables
   ✅ Expected: Cohort analysis, moving average chart

📓 07_model_training.py
   ├─ Splits data by patient_nbr (no leakage)
   ├─ Trains logistic regression + LightGBM
   ├─ Computes metrics (PR-AUC, ROC-AUC, Brier, calibration)
   ├─ Generates SHAP plots
   └─ Displays comparison table
   ✅ Expected: Model comparison metrics, SHAP plots, calibration curve

📓 08_model_registration.py
   ├─ Logs model to MLflow
   ├─ Registers to Unity Catalog (with champion/challenger aliases)
   ├─ Runs automatic promotion logic
   └─ Displays governance info
   ✅ Expected: Model registered as main.diabetes_readmission.readmission_lgb

📓 09_batch_scoring.py
   ├─ Loads champion model from UC
   ├─ Scores all of Gold table
   ├─ Writes predictions to Delta
   └─ Shows summary stats
   ✅ Expected: Predictions table created, row count, % high-risk
```

**After each notebook:**
- Check output for errors
- If error, fix config.yaml or implement TODO (notebook 02)
- Proceed to next

---

### **Option B: Deploy Workflow (Automated, All at Once)**

1. **In terminal/CLI:**

```bash
cd /path/to/repo
databricks jobs create --json @resources/workflow.json
```

2. **Or via Databricks UI:**
   - Workflows → Create job
   - Add tasks from `resources/workflow.json` (copy-paste task definitions)
   - Set cluster, retries (1), timeout (3h)
   - Set notifications (optional)
   - Click Run

3. **Monitor:**

```bash
# List jobs
databricks jobs list

# Get job status
databricks jobs get --job-id 123

# View run history
databricks jobs runs list --job-id 123
```

---

## Step 5: Collect Results

### After running all notebooks:

1. **Open `notebooks/07_model_training.py` output**
   - Copy PR-AUC value (e.g., 0.72)
   - Copy ROC-AUC value (e.g., 0.75)
   - Copy Recall @ 30% threshold
   - Copy Brier score

2. **Check predictions table**

```sql
-- In Databricks SQL
SELECT COUNT(*) as total_rows,
       SUM(pred_readmit_binary) as predicted_high_risk,
       AVG(pred_readmit_proba) as avg_risk_score
FROM main.diabetes_readmission.diabetes_gold_predictions;
```

3. **Update README.md**

```markdown
| Model | PR-AUC | ROC-AUC | Recall @ 30% | Brier Score |
|-------|--------|---------|--------------|-------------|
| Logistic Regression | 0.XX | 0.XX | 0.XX | 0.XX |
| LightGBM | 0.XX | 0.XX | 0.XX | 0.XX |

MLflow Run ID: [copy from notebook output]
Predictions table: main.diabetes_readmission.diabetes_gold_predictions (X rows scored)
```

---

## Step 6: Troubleshooting

### "Path not found: /Volumes/..."
- Check `config.yaml` paths match your UC Volume
- Verify data files uploaded: `databricks fs ls dbfs:/Volumes/main/diabetes_readmission/raw/`

### "Cannot import src module"
- Add to notebook cell 1:
```python
import sys
sys.path.insert(0, "/Workspace/Repos/[your_username]/diabetes-readmission-risk-lakehouse")
```

### "LightGBM not found"
```python
%pip install lightgbm shap
```

### "MERGE syntax error" (notebook 02)
- Check Databricks SQL documentation for MERGE syntax
- Hint: `MERGE INTO target t USING source s ON ... WHEN MATCHED THEN ... WHEN NOT MATCHED THEN ...`

### "No model found in MLflow"
- Ensure notebook 07 completed before running notebook 08
- Check MLflow UI: Experiments → model runs

### "Unity Catalog not available"
- Upgrade to Standard tier, or
- Use legacy `hive_metastore` (adjust config.yaml)

---

## Step 7: Interview Prep

**After running pipeline:**

1. **Take screenshots:**
   - Silver row count + QA output
   - Model metrics table
   - SHAP feature importance plot
   - Batch predictions summary

2. **Reference code:**
   - `docs/JD_MAP.md` → show requirement coverage
   - `docs/MODEL_CARD.md` → responsible AI discussion
   - `docs/WALKTHROUGH.md` → 5–8 min talking points

3. **Demo in interview:**
   - Share notebook URLs or screenshots
   - Explain architecture diagram (README Mermaid)
   - Walk through one transformation (e.g., Silver MERGE)
   - Show model metrics + SHAP plot

---

## Completed Checklist

- [ ] UC schema created (`main.diabetes_readmission`)
- [ ] UC volume created (`raw`)
- [ ] Data files uploaded (`diabetic_data.csv`, `IDs_mapping.csv`)
- [ ] Repo cloned to Databricks Repos
- [ ] `config.yaml` updated with catalog/schema
- [ ] Notebook 01: Bronze ✅
- [ ] Notebook 02: Silver + MERGE implementation ✅
- [ ] Notebook 03: Gold ✅
- [ ] Notebook 04: Tuning demo (optional) ✅
- [ ] Notebook 05: Delta ops (optional) ✅
- [ ] Notebook 06: SQL analytics ✅
- [ ] Notebook 07: Model training (capture metrics) ✅
- [ ] Notebook 08: MLflow registration ✅
- [ ] Notebook 09: Batch scoring ✅
- [ ] README updated with results ✅
- [ ] Screenshots captured for interview ✅

---

## Quick Reference: Expected Outputs by Notebook

| Notebook | Output | Table Created |
|----------|--------|---|
| 01 | "✓ Bronze ingested: X rows" | `main.diabetes_readmission.diabetes_bronze` |
| 02 | "✓ Data quality: X rows after checks" | `main.diabetes_readmission.diabetes_silver` |
| 03 | "✓ Gold created: X rows" | `main.diabetes_readmission.diabetes_gold` |
| 04 | "Shuffle join: X.XXs, Broadcast: X.XXs, Speedup: X.Xx" | — |
| 05 | "✓ Delta operations demo complete" | — |
| 06 | 4 SQL result tables displayed | — |
| 07 | Model comparison table (PR-AUC, ROC-AUC, Brier) | — |
| 08 | "✓ Registered to UC: main.diabetes_readmission.readmission_lgb" | Model registered |
| 09 | "✓ Wrote X predictions to main.diabetes_readmission.diabetes_gold_predictions" | `diabetes_gold_predictions` |

---

**Next**: See `WALKTHROUGH.md` for interview talking points.
