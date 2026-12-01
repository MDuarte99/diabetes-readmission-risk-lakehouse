# Readmission Risk Lakehouse

End-to-end learning project: **30-day hospital readmission prediction** on Databricks. Demonstrates Medallion architecture (Delta Lake), PySpark tuning, LightGBM + baselines, MLflow + Unity Catalog governance, Databricks Workflows, and responsible ML documentation.

> **What this is not:** a clinical tool, production system, or validated medical model. Public, historical dataset (1999–2008). Demonstrates Databricks ML engineering patterns. See [Limitations](#limitations).

## Why This Project

Health systems increasingly predict readmission to prioritize follow-up care. Inspired by NYU Langone Health's work on readmission prediction and Databricks-based data governance. This is an independent learning exercise—no affiliation with NYU.

## Dataset

[Diabetes 130-US Hospitals (1999–2008)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) from UCI. ~100k encounters, target: `readmitted == '<30'` (30% positive, imbalanced).

Data not committed. See [Reproduce](#reproduce). Check dataset license on UCI page before reuse.

## High-Level Architecture

```mermaid
flowchart LR
    subgraph ING["Ingestion"]
        CSV["CSV<br/>UC Volume"]
    end
    subgraph MED["Medallion (Delta Lake)"]
        BRZ["Bronze<br/>raw + metadata<br/>append-only"]
        SLV["Silver<br/>cleaned, deduplicated<br/>ICD-9 grouped<br/>leakage removed"]
        GLD["Gold<br/>features + label<br/>ML-ready"]
    end
    subgraph ML["Machine Learning"]
        TRN["Train<br/>LightGBM + LogReg"]
        MET["Metrics<br/>PR-AUC, ROC-AUC,<br/>Brier, SHAP"]
    end
    subgraph GOV["Governance"]
        MLF["MLflow<br/>tracking + artifacts"]
        UC["Unity Catalog<br/>champion / challenger"]
    end
    subgraph SRV["Consumption"]
        SQL["Databricks SQL<br/>cohorts, analytics"]
        BAT["Batch Scoring<br/>predictions table"]
    end
    JOB["Lakeflow Job<br/>DAG · retries · timeouts"]

    CSV --> BRZ --> SLV --> GLD
    GLD --> TRN --> MET --> MLF --> UC --> BAT
    GLD --> SQL
    JOB -.->|orchestrates| MED
    JOB -.->|orchestrates| ML

    class CSV src
    class BRZ bronze
    class SLV silver
    class GLD gold
    class TRN,MET ml
    class MLF,UC gov
    class SQL,BAT serve
    class JOB orch
    classDef src fill:#f8fafc,stroke:#64748b,color:#0f172a,stroke-width:1px
    classDef bronze fill:#fef3e2,stroke:#b45309,color:#451a03,stroke-width:1px
    classDef silver fill:#e2e8f0,stroke:#475569,color:#0f172a,stroke-width:1px
    classDef gold fill:#fef9c3,stroke:#a16207,color:#422006,stroke-width:1px
    classDef ml fill:#e0e7ff,stroke:#4338ca,color:#1e1b4b,stroke-width:1px
    classDef gov fill:#ccfbf1,stroke:#0f766e,color:#042f2e,stroke-width:1px
    classDef serve fill:#dcfce7,stroke:#15803d,color:#052e16,stroke-width:1px
    classDef orch fill:#f1f5f9,stroke:#334155,color:#0f172a,stroke-dasharray:4 3
    style ING fill:#ffffff,stroke:#cbd5e1,color:#334155
    style MED fill:#ffffff,stroke:#cbd5e1,color:#334155
    style ML fill:#ffffff,stroke:#cbd5e1,color:#334155
    style GOV fill:#ffffff,stroke:#cbd5e1,color:#334155
    style SRV fill:#ffffff,stroke:#cbd5e1,color:#334155
```

## What It Demonstrates

| Skill | Evidence | File(s) |
|---|---|---|
| **Delta Lake** | MERGE dedup, time travel, RESTORE, OPTIMIZE Z-order | `notebooks/05_delta_operations.py`, `src/silver/transform.py` |
| **PySpark & tuning** | Custom split (window fn), broadcast vs shuffle join, `explain()`, timings | `src/train/model.py`, `notebooks/04_tuning_demo.py` |
| **Medallion** | Bronze → Silver → Gold with lineage, governance, QA | `src/bronze/`, `src/silver/`, `src/gold/` |
| **Databricks SQL** | Analytics queries, moving averages, NOT EXISTS vs NOT IN, cohorts | `sql/01_*.sql` – `sql/04_*.sql` |
| **Healthcare ML** | Class imbalance, PR-AUC, calibration, SHAP, leakage prevention, subgroup analysis | `src/train/`, `docs/MODEL_CARD.md` |
| **MLflow + UC** | Log params/metrics/artifacts, register with signature, champion/challenger aliases | `src/registry/`, `notebooks/08_model_registration.py` |
| **Workflows** | DAG with dependencies, retries, timeouts, batch scoring | `resources/workflow.json`, `notebooks/09_batch_scoring.py` |
| **Testing** | pytest with local SparkSession, 7 transformation tests | `tests/unit/test_transformations.py` |

See `docs/JD_MAP.md` for detailed requirement-to-file mapping.

## Project Navigation

```
├── README.md                          ← You are here
├── NEXT_STEPS.md                      ← How to run on Databricks
├── config.yaml                        ← UC catalog, schema, paths (edit this)
├── Makefile                           ← make test, make lint, make format
├── pyproject.toml                     ← Dependencies (PySpark, LightGBM, MLflow, SHAP)
│
├── docs/
│   ├── ARCHITECTURE.md                ← Medallion design, table schemas, tuning plan
│   ├── MODEL_CARD.md                  ← Model intent, limits, fairness checks, caveats
│   ├── WALKTHROUGH.md                 ← 5–8 min interview script (read this!)
│   ├── JD_MAP.md                      ← Job requirements → code files (10/11 coverage)
│   └── INTERVIEW_NOTES.md             ← Q&A from phases 0–3
│
├── src/                               ← Python modules (importable)
│   ├── bronze/ingest.py               ← CSV → Bronze Delta table
│   ├── silver/transform.py            ← Clean, dedup, leakage removal, QA
│   ├── gold/features.py               ← Feature engineering + label creation
│   ├── train/
│   │   ├── model.py                   ← LightGBM + LogReg train/eval
│   │   ├── metrics.py                 ← PR-AUC, ROC-AUC, Brier, calibration plots
│   │   └── shap_analysis.py           ← SHAP feature importance
│   └── registry/
│       ├── mlflow_client.py           ← MLflow logging + UC registration
│       └── promote.py                 ← Automatic promotion logic
│
├── notebooks/                         ← Run these on Databricks in order
│   ├── 01_bronze_ingest.py            ← Ingest CSV, create Bronze
│   ├── 02_silver_transform.py         ← Clean, dedup (TODO: implement MERGE)
│   ├── 03_gold_features.py            ← Feature engineering, label
│   ├── 04_tuning_demo.py              ← PySpark: broadcast vs shuffle join
│   ├── 05_delta_operations.py         ← Delta: time travel, RESTORE, OPTIMIZE
│   ├── 06_sql_analytics.py            ← Databricks SQL queries
│   ├── 07_model_training.py           ← Train LightGBM, compute metrics
│   ├── 08_model_registration.py       ← Log to MLflow, register to UC, promote
│   └── 09_batch_scoring.py            ← Score Gold, write predictions
│
├── sql/                               ← Databricks SQL queries
│   ├── 01_readmission_rate_by_demographics.sql
│   ├── 02_moving_average_by_admission_date.sql
│   ├── 03_not_exists_vs_not_in.sql
│   └── 04_cohort_analysis.sql
│
├── resources/                         ← Deployment
│   ├── workflow.json                  ← Lakeflow DAG (6 tasks, retries)
│   ├── WORKFLOW.md                    ← How to deploy & monitor
│   └── promotion_policy.md            ← Champion/challenger rules
│
├── tests/
│   └── unit/test_transformations.py   ← 7 pytest tests (Bronze, Silver, Gold)
│
└── .gitignore                         ← Never commit data or credentials
```

## Results

| Model | PR-AUC | ROC-AUC | Recall @ 30% threshold | Brier Score |
|---|---|---|---|---|
| Logistic Regression | TBD | TBD | TBD | TBD |
| LightGBM | TBD | TBD | TBD | TBD |

Still `TBD`: no training run has been logged to MLflow yet, so there are no numbers to
report here honestly. **2026-12-01**: a code review of `src/train/model.py` found two bugs
before any numbers were quoted — LightGBM was missing `objective: "binary"` (it was
silently training a regression objective, which would have made the Brier score and
calibration meaningless even though PR-AUC/ROC-AUC ranking still worked), and early
stopping was watching the test set instead of a separate validation split (mildly
optimistic bias). Both are fixed now — see `docs/MODEL_CARD.md` → "Known Issues & Fixes"
for the full writeup. Numbers go in this table only after re-running
`notebooks/07_model_training.py` with the fix; any pre-fix numbers are invalid and will
not be backfilled here.

**Data split**: by `patient_nbr` → train / validation / test, no patient in more than one
split (prevents entity leakage). Validation is used only for LightGBM early stopping.

**PySpark tuning** (scaled-up copy): Shuffle join vs Broadcast join: `TBD`s vs `TBD`s. See `notebooks/04_tuning_demo.py` for measured timings.

**To fill table**: Run `notebooks/07_model_training.py` and `notebooks/09_batch_scoring.py` on Databricks. Metrics auto-logged to MLflow. Copy PR-AUC/ROC-AUC from MLflow UI or run output.
 
## Getting Started

### Local Development (Optional)

```bash
git clone https://github.com/<your-user>/diabetes-readmission-risk-lakehouse.git
cd diabetes-readmission-risk-lakehouse
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
make test        # Run pytest with local PySpark (requires Java)
make lint        # Ruff + Black
make format      # Auto-format with Black
```

### On Databricks (Main Flow)

**1. Setup**
- Create Databricks workspace (Free Edition works for core features)
- Create UC schema: `CREATE SCHEMA main.diabetes_readmission;`
- Create UC volume and upload `diabetic_data.csv` + `IDs_mapping.csv`

**2. Clone & Configure**
- Use Databricks Repos to clone this repository
- Edit `config.yaml`: set your catalog, schema, volume path
- Ensure cluster has PySpark, LightGBM, MLflow, SHAP installed

**3. Run Pipeline**
- **Option A (Manual)**: Run `notebooks/01_*.py` through `09_*.py` in order
- **Option B (Automated)**: Deploy workflow: `databricks jobs create --json @resources/workflow.json`

**4. Results**
- Model metrics logged to MLflow
- Predictions saved to `diabetes_gold_predictions` Delta table
- Update README results table with measured PR-AUC, ROC-AUC

See `NEXT_STEPS.md` for detailed deployment instructions.
## Limitations

- **Historical data**: 1999–2008 US hospitals. Not representative of current practice or other populations.
- **Tabular only**: No clinical notes (text-based models like NYUTron require MIMIC-IV, which needs credentialed access).
- **No external validation**: Only tested on the same dataset. No prospective or independent validation.
- **Fairness**: Subgroup checks limited to dataset fields (age, gender). No external demographics or social determinants.
- **Model performance**: PR-AUC and ROC-AUC typically modest (0.65–0.75) on this data. Real readmission is multi-factorial.
- **Privacy**: Dataset is public + de-identified, but project follows sensitive-data practices (no data in git, UC governance). See model card for HIPAA/LGPD notes.

**What this is not:**
- ❌ A validated clinical model
- ❌ Approved for patient care
- ❌ Generalizable without external validation
- ❌ Production-ready (no drift monitoring, A/B testing, compliance gates)

## Code Quality

- ✅ Type hints, docstrings, unit tests
- ✅ Linting (ruff), formatting (black)
- ✅ Responsible documentation (MODEL_CARD.md, caveats, limitations)
- ✅ Leakage prevention, imbalance handling
- ✅ Reproducible by patient_nbr split

## Next Steps (Out of Scope)

- **NLP on clinical notes** (MIMIC-IV requires credentialed access)
- **Vector Search / RAG** (requires external knowledge base)
- **Drift monitoring** (beyond PSI; requires production pipeline)
- **Terraform IaC** (Workflows defined as JSON, can be wrapped by Terraform)
- **Model Serving** (not on Free tier; use batch scoring instead)

## Interview Prep

- Read `docs/WALKTHROUGH.md` (5–8 min talking points)
- Review `docs/JD_MAP.md` (requirement coverage)
- Run on Databricks, capture screenshots + metrics
- Reference `docs/MODEL_CARD.md` for responsible AI discussion

## Acknowledgments

- **Dataset**: UCI Machine Learning Repository, Diabetes 130-US Hospitals (1999–2008)
- **Inspiration**: NYU Langone Health work on readmission prediction (NYUTron, *Nature* 2023) and Databricks governance patterns
- **Tools**: Databricks, Delta Lake, PySpark, LightGBM, MLflow, SHAP

## License

Code: **MIT**  
Dataset: UCI terms (see dataset page for details)
 
