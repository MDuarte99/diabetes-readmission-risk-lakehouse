# Architecture

## Pipeline Overview

```mermaid
flowchart LR
    SRC["CSV in UC Volume<br/>diabetic_data.csv"]

    subgraph WF["Databricks Workflow (Lakeflow)"]
        direction LR
        B["Bronze<br/>raw Delta table<br/>+ ingestion metadata"]
        C["Silver<br/>cleaned, deduplicated<br/>ICD-9 grouped<br/>leakage rows removed<br/>QA checks"]
        D["Gold<br/>one row per admission<br/>features + 30-day label"]
        E["Train<br/>LightGBM + baselines"]
        F["MLflow<br/>metrics, SHAP plots<br/>model signature"]
        G["Unity Catalog<br/>champion / challenger"]
        H["Batch Score<br/>predictions to Delta"]
        B --> C --> D --> E --> F --> G --> H
    end

    I["Databricks SQL<br/>analytics and dashboards"]

    SRC --> B
    D --> I

    class SRC src
    class B bronze
    class C silver
    class D gold
    class E,F ml
    class G gov
    class H,I serve
    style WF fill:#ffffff,stroke:#cbd5e1,color:#334155
    classDef src fill:#f8fafc,stroke:#64748b,color:#0f172a,stroke-width:1px
    classDef bronze fill:#fef3e2,stroke:#b45309,color:#451a03,stroke-width:1px
    classDef silver fill:#e2e8f0,stroke:#475569,color:#0f172a,stroke-width:1px
    classDef gold fill:#fef9c3,stroke:#a16207,color:#422006,stroke-width:1px
    classDef ml fill:#e0e7ff,stroke:#4338ca,color:#1e1b4b,stroke-width:1px
    classDef gov fill:#ccfbf1,stroke:#0f766e,color:#042f2e,stroke-width:1px
    classDef serve fill:#dcfce7,stroke:#15803d,color:#052e16,stroke-width:1px
    classDef orch fill:#f1f5f9,stroke:#334155,color:#0f172a,stroke-dasharray:4 3
```

## Table Schema

### Bronze
- **Source**: CSV upload to UC Volume
- **Content**: raw columns, no transformation
- **Metadata**: `_ingest_timestamp`, `_ingest_file`, `_ingest_batch_id`
- **Partitioning**: None (small dataset)
- **Delta**: append-only or upsert-by-encounter

### Silver
- **Content**: 
  - Types enforced (integers, booleans)
  - `?` replaced with NULL
  - ICD-9 diagnosis codes grouped (e.g., `diag_1_category`)
  - Death and hospice discharge rows removed (leakage)
  - Duplicates removed (by `patient_nbr`, `encounter_id`)
- **Data Quality**: 
  - No nulls in key fields (admission date, discharge date)
  - Discharge date ≥ admission date
  - Row count logged
- **Partitioning**: None (for now; consider `discharge_month` if data grows)

### Gold
- **One row per admission**
  - `patient_nbr`, `encounter_id` (unique)
  - `admission_date`, `discharge_date`, `length_of_stay`
  - Demographics: age group, gender
  - Clinical: `diag_1_category`, `num_medications`, `HbA1c_result` (grouped)
  - Service features: `num_lab_procedures`, `num_procedures`, `time_in_hospital`
  - **Label**: `readmitted_30d` (0/1, TRUE if readmitted within 30 days)
- **Data Quality**: No NULL labels; label distribution logged

## PySpark Tuning Demonstration

**Goal**: Compare broadcast vs shuffle join performance on a scaled-up copy of the dataset.

- **Setup**: Replicate the Silver table 100x (or simulate scale with cross join)
- **Query**: Join admission with a large dimension table (e.g., ICD-9 lookup)
- **Metric**: Wall-clock time measured with `spark.sql("SELECT _root_() as row_count FROM table")`
- **Results logged in**: `docs/TUNING_RESULTS.md`

## MLflow Tracking

Each model run logs:
- **Params**: `learning_rate`, `num_leaves`, `max_depth`, `class_weight`
- **Metrics**: `pr_auc`, `roc_auc`, `recall_at_budget`, `brier_score`
- **Artifacts**:
  - Feature importance (global SHAP summary plot)
  - Calibration curve
  - ROC curve
  - Model signature and input example
  - `MODEL_CARD.md` as artifact

## Unity Catalog Integration

- **Catalog**: User-specified in `config.yaml` (e.g., `main`)
- **Schema**: User-specified (e.g., `diabetes_readmission`)
- **Volumes**: Raw data stored in `/Volumes/<catalog>/<schema>/raw/`
- **Model Registry**: Models registered as `<catalog>.<schema>.<model_name>` with aliases:
  - `champion`: Best production model
  - `challenger`: Candidate for promotion
- **Grants**: Read on data for analysts, Write on registry for ML team (example in workflow)

## Databricks Workflows (Lakeflow)

**Job Name**: `readmission_etl_and_train`

**DAG**:
1. `ingest_bronze`: Read CSV, create Bronze table
2. `transform_silver`: Apply Silver rules, MERGE deduplication
3. `transform_gold`: Feature engineering, label creation
4. `train_model`: LightGBM and baseline training
5. `register_model`: Log to MLflow, register in UC
6. `batch_score`: Score on Gold, write predictions to Delta

**Retries**: 1 (on task failure)
**Timeout**: 3600 seconds
**Parameters**: `catalog`, `schema`, `volume_path`, `environment` (dev/prod)

## Local Development

**Testing**: 
- Local SparkSession with Delta Lake (Delta in-memory or file-based)
- PySpark + delta-spark package
- Tests run with `pytest tests/`

**Data Flow**:
1. Create test DataFrames (small, in-memory)
2. Apply transformations (Bronze → Silver → Gold)
3. Assert output schema, row counts, and data quality

## Deployment Checklist

- [ ] Databricks workspace created (Free Edition or higher)
- [ ] Unity Catalog enabled (may require Standard/Premium)
- [ ] Service principal or personal PAT for auth
- [ ] `config.yaml` with catalog, schema, volume path
- [ ] Data files (`diabetic_data.csv`, `IDs_mapping.csv`) uploaded to UC Volume
- [ ] `pyproject.toml` dependencies installed on cluster
- [ ] Notebooks deployed and run in order, or Workflow created and triggered
