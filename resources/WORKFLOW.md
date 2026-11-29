# Databricks Workflow: readmission_etl_and_train

## Overview

End-to-end ML pipeline orchestrated as a Databricks Workflow (Lakeflow job):

```mermaid
flowchart TB
    T1["ingest_bronze<br/>01_bronze_ingest"]
    T2["transform_silver<br/>02_silver_transform · MERGE dedup"]
    T3["transform_gold<br/>03_gold_features"]
    T4["train_model<br/>07_model_training · LightGBM + baselines"]
    T5["register_model<br/>08_model_registration · UC promotion"]
    T6["batch_score<br/>09_batch_scoring"]

    T1 --> T2 --> T3 --> T4 --> T5 --> T6

    class T1 bronze
    class T2 silver
    class T3 gold
    class T4 ml
    class T5 gov
    class T6 serve
    classDef src fill:#f8fafc,stroke:#64748b,color:#0f172a,stroke-width:1px
    classDef bronze fill:#fef3e2,stroke:#b45309,color:#451a03,stroke-width:1px
    classDef silver fill:#e2e8f0,stroke:#475569,color:#0f172a,stroke-width:1px
    classDef gold fill:#fef9c3,stroke:#a16207,color:#422006,stroke-width:1px
    classDef ml fill:#e0e7ff,stroke:#4338ca,color:#1e1b4b,stroke-width:1px
    classDef gov fill:#ccfbf1,stroke:#0f766e,color:#042f2e,stroke-width:1px
    classDef serve fill:#dcfce7,stroke:#15803d,color:#052e16,stroke-width:1px
    classDef orch fill:#f1f5f9,stroke:#334155,color:#0f172a,stroke-dasharray:4 3
```

## Deployment

### Via Databricks API

```bash
# Create job
databricks jobs create --json @resources/workflow.json

# Or, trigger an existing job
databricks jobs run-now --job-id 123
```

### Via Databricks CLI (asset bundles)

```bash
# (If using Databricks Asset Bundles—optional advanced deployment)
databricks bundle deploy -c resources/databricks.yml
```

### Via Databricks UI

1. Go to Workflows
2. Create new job
3. Add tasks from the JSON definition
4. Set cluster, retries, notifications
5. Run

## Parameters

Each notebook task accepts parameters via `base_parameters`:
- `catalog`: UC catalog (default: "main")
- `schema`: UC schema (default: "diabetes_readmission")
- `run_mode`: "dev" or "prod" (optional; for future environment checks)

## Retries & Timeouts

- **Retries**: 1 (task fails → retry once, then stop)
- **Task timeout**: 1800–3600 seconds (30–60 min depending on task)
- **Overall timeout**: 10800 seconds (3 hours)

If a task fails twice, the entire job stops.

## Notifications

On failure, email is sent to the configured address (update in `workflow.json`).

## Monitoring

**Check job status**:
```bash
databricks jobs get --job-id 123
databricks jobs runs list --job-id 123 --max-results 10
```

**MLflow tracking**:
- Metrics logged per model run in MLflow UI
- Champion model version + PR-AUC displayed in notebook output

**Predictions**:
- Batch scores written to `{catalog}.{schema}.diabetes_gold_predictions` Delta table
- Schema: encounter_id, patient_nbr, admission_date, pred_readmit_proba, pred_readmit_binary, score_timestamp

## Scaling

This workflow runs on a single small cluster. For production:
- Partition Gold table if >1M rows
- Parallelize batch scoring via Spark
- Add data quality checks (Expect, Great Expectations)
- Drift monitoring (PSI, feature distributions)

## Model Serving

**Note**: Model Serving is not available on Databricks Free tier. For production, deploy champion model via:
- Databricks Model Serving (REST endpoint)
- MLflow Model Serving (alternative)
- Batch scoring (current approach)

This project uses batch scoring: score Gold table once per workflow run, store in predictions Delta table, analysts query the table.

## Example: Run the workflow

```bash
# Assuming job_id = 456
databricks jobs run-now --job-id 456

# Monitor
watch "databricks jobs runs get --run-id <RUN_ID>"
```

## Next Steps

- Add data quality gates: fail if Silver row count < threshold
- Drift monitoring: PSI check vs historical Silver distribution
- A/B testing: score with both champion and challenger, compare
- Scheduled runs: daily/weekly cadence via cron (use Databricks Scheduler)
