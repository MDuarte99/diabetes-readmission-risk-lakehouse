# Architecture

## Pipeline Overview

```mermaid
flowchart LR
    A["CSV in UC Volume<br/>(diabetic_data.csv)"] --> B["<b>Bronze</b><br/>raw Delta table<br/>ingestion metadata"]
    B --> C["<b>Silver</b><br/>cleaned, deduplicated<br/>ICD-9 grouped<br/>leakage rows removed<br/>data quality checks"]
    C --> D["<b>Gold</b><br/>one row per admission<br/>features + 30-day label"]
    D --> E["<b>Train</b><br/>LightGBM + baselines"]
    E --> F["<b>MLflow</b><br/>track metrics, SHAP plots<br/>model signature"]
    F --> G["<b>Unity Catalog<br/>Model Registry</b><br/>champion / challenger<br/>aliases"]
    G --> H["<b>Batch Score</b><br/>predictions to Delta"]
    D --> I["<b>Databricks SQL</b><br/>analytics & dashboards"]
    
    subgraph Workflow["Databricks Workflow (Lakeflow)"]
        B --> C --> D --> E --> G --> H
    end
    
    style B fill:#e1f5ff
    style C fill:#b3e5fc
    style D fill:#81d4fa
    style E fill:#fff9c4
    style F fill:#ffe0b2
    style G fill:#ffccbc
    style H fill:#c8e6c9
    style I fill:#d1c4e9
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
