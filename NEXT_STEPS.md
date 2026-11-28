# Next Steps: Run on Databricks

## 1. Prepare Databricks Workspace

### Create / access workspace
- Free Edition works for core features (Delta, PySpark, SQL, Workflows, MLflow, UC limited)
- Note: Unity Catalog may require Standard tier; check your license
- Create a cluster (1–2 workers, auto-termination after 30 min)

### Create UC schema
```sql
-- In Databricks SQL
CREATE CATALOG IF NOT EXISTS main;
CREATE SCHEMA IF NOT EXISTS main.diabetes_readmission;

-- Check permissions
SHOW GRANTS ON SCHEMA main.diabetes_readmission;
```

### Create UC Volume
```sql
-- Upload data files here
CREATE VOLUME IF NOT EXISTS main.diabetes_readmission.raw;

-- Upload diabetic_data.csv and IDs_mapping.csv
-- Use Databricks UI: Catalog → main → diabetes_readmission → raw → Upload Files
```

## 2. Clone repo to Databricks Repos

```bash
# In a Databricks shell or terminal
cd /Workspace/Repos/[your_username]
git clone https://github.com/[your_github_user]/diabetes-readmission-risk-lakehouse.git
cd diabetes-readmission-risk-lakehouse
```

Or use Databricks UI: Repos → Clone → paste repo URL.

## 3. Install dependencies

```bash
# In Databricks notebook
%pip install -e .
%pip install lightgbm shap
```

## 4. Update config.yaml

```yaml
catalog: main
schema: diabetes_readmission
# paths in /Volumes/main/diabetes_readmission/raw/
input_csv: "/Volumes/main/diabetes_readmission/raw/diabetic_data.csv"
ids_mapping: "/Volumes/main/diabetes_readmission/raw/IDs_mapping.csv"

# ... rest unchanged
```

## 5. Implement Phase 1 TODO: MERGE Deduplication

In `notebooks/02_silver_transform.py` or `src/silver/transform.py`, uncomment the TODO and implement:

```python
df.write.format("delta").mode("merge").option("mergeSchema", "true").saveAsTable(silver_table)
```

Actually, implement MERGE INTO explicitly for idempotency (see hint in notebook).

## 6. Run notebooks in order (or deploy workflow)

### Option A: Run notebooks manually
```
01_bronze_ingest.py
02_silver_transform.py (implement MERGE here)
03_gold_features.py
04_tuning_demo.py (optional, shows PySpark tuning)
05_delta_operations.py (optional, shows Delta time travel)
06_sql_analytics.py (run Databricks SQL queries)
07_model_training.py
08_model_registration.py
09_batch_scoring.py
```

### Option B: Deploy workflow (automated)
```bash
# From CLI
databricks jobs create --json @resources/workflow.json

# Or, manually create job in Databricks UI using workflow.json tasks
```

## 7. Fill in results

After training, update:
- `README.md` → "Results" table: PR-AUC, ROC-AUC, recall, Brier (from MLflow)
- `docs/MODEL_CARD.md` → results by subgroup (age, gender)
- `docs/INTERVIEW_NOTES.md` → add your learnings

## 8. Troubleshooting

### "Cannot import src module"
- Add `/Workspace/Repos/[user]/diabetes-readmission-risk-lakehouse` to `sys.path` at top of notebook

### "Unity Catalog not available"
- Upgrade to Standard tier, or use legacy hive_metastore (adjust config.yaml)

### "LightGBM not installed"
- Run `%pip install lightgbm` in Databricks notebook

### "MERGE syntax error"
- Check Databricks SQL documentation for MERGE syntax (slight differences from some databases)
- Hint: `MERGE INTO target t USING source s ON ... WHEN MATCHED THEN ... WHEN NOT MATCHED THEN ...`

### "No model found in MLflow"
- Ensure notebook 07 (training) completed before running notebook 08 (registration)
- Check MLflow UI for run IDs and artifacts

## 9. For the interview

After running on Databricks:
- Share the working notebook URLs or screenshots showing:
  - Bronze/Silver/Gold row counts
  - Model metrics (PR-AUC, ROC-AUC)
  - SHAP feature importance plot
  - Batch predictions in Delta table
- Refer to `docs/WALKTHROUGH.md` for talking points
- Reference `docs/JD_MAP.md` to map job requirements to code

## 10. Optional: Advanced

- **Schedule the workflow**: Set a cron job to run daily/weekly
- **Add data quality gates**: Fail workflow if Silver row count < threshold
- **Drift monitoring**: Compare current vs historical distributions (PSI)
- **Real Model Serving**: If you upgrade to Model Serving plan, deploy champion model as REST endpoint

---

**You're all set! The project is ready to run on Databricks. Good luck with your interview Tuesday!**
