# Readmission Risk Lakehouse
 
End-to-end learning project that predicts 30-day hospital readmission on Databricks: Medallion pipeline on Delta Lake, LightGBM model, MLflow tracking and Unity Catalog model registry, orchestrated with Databricks Workflows.
 
> **What this is not:** a clinical tool, a production system, or a validated medical model. It uses a public, historical dataset (1999 to 2008) and exists to practice and demonstrate data and ML engineering on the Databricks platform. Every number below is measured in this repository; anything not measured is listed under [Limitations](#limitations) or [Next steps](#next-steps).
 
## Why this project
 
Health systems increasingly predict readmission risk to help care teams prioritize follow-up. Public work from NYU Langone Health (the NYUTron language model for readmission prediction, and its use of Databricks and Unity Catalog for governed data) motivated the problem framing. This repository is an independent, small-scale exercise on public data. It has no affiliation with, or endorsement from, NYU Langone Health.
 
## Dataset
 
[Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/) (UCI Machine Learning Repository): about 100k inpatient encounters with a `readmitted` field (`<30`, `>30`, `NO`). The target here is `readmitted == '<30'`.
 
The data file is **not** committed. See [Reproduce](#reproduce) for how to obtain it. Check the dataset's license and citation requirements on the UCI page before reuse.
 
## Architecture
 
```mermaid
flowchart LR
    A[CSV in UC Volume] --> B[Bronze\nraw Delta]
    B --> C[Silver\ncleaned, deduplicated]
    C --> D[Gold\nfeatures + label]
    D --> E[Train\nLightGBM + baselines]
    E --> F[MLflow tracking]
    F --> G[Unity Catalog\nmodel registry\nchampion / challenger]
    G --> H[Batch scoring\nDelta table]
    D --> I[Databricks SQL\nanalytics]
    subgraph Workflow
    B --> C --> D --> E --> G --> H
    end
```
 
| Layer | Content |
| --- | --- |
| Bronze | Raw ingest with ingestion metadata, no cleaning |
| Silver | Types, `?` to null, ICD-9 grouping, deduplication, leakage rows removed (death and hospice discharges), data quality checks |
| Gold | One row per admission, features and the 30-day label |
 
## What it demonstrates
 
| Skill | Where |
| --- | --- |
| Delta Lake (MERGE, time travel, RESTORE, OPTIMIZE) | `notebooks/` and `src/` (Phase 1) |
| PySpark and tuning (broadcast join, `explain()`, skew) | `notebooks/` (Phase 1), timings in [Results](#results) |
| Medallion architecture | Bronze, Silver, Gold tables |
| Databricks SQL | `sql/` |
| Healthcare ML (imbalance, calibration, leakage, SHAP) | `src/train/`, `docs/MODEL_CARD.md` |
| MLflow and Unity Catalog registry (aliases) | `src/registry/` |
| Databricks Workflows as code | `resources/` |
| Tests and CI | `tests/`, `.github/workflows/` |
 
A requirement-to-file map with honest status (done, partial, not done) is in `docs/JD_MAP.md`.
 
## Results
 
> Fill this table only with numbers produced by the code in this repository, including the split used and the run ID. Leave a cell as `TBD` until measured.
 
| Model | PR-AUC | ROC-AUC | Recall at alert budget | Brier score |
| --- | --- | --- | --- | --- |
| Logistic regression (baseline) | TBD | TBD | TBD | TBD |
| LightGBM | TBD | TBD | TBD | TBD |
 
Split: by `patient_nbr`, so the same patient never appears in both train and test.
 
Spark tuning demo (scaled-up copy): shuffle join vs broadcast join, `TBD` seconds vs `TBD` seconds, measured on `TBD`.
 
## Reproduce
 
Requirements: Python 3.11+, a Databricks workspace (Free Edition works for the core pipeline; check current feature limits), and the dataset file.
 
```bash
git clone https://github.com/<your-user>/readmission-risk-lakehouse.git
cd readmission-risk-lakehouse
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test        # local PySpark + Delta unit tests
```
 
1. Download `diabetic_data.csv` and `IDs_mapping.csv` from the UCI page above.
2. Upload them to a Unity Catalog Volume, for example `/Volumes/<catalog>/<schema>/raw/`.
3. Set your catalog and schema in `config.yaml`.
4. Run the notebooks in order, or deploy and run the workflow in `resources/`.
Do not commit data files or credentials.
 
## Repository structure
 
```
src/            transformations, training, registry code
notebooks/      Databricks notebooks (Bronze to Gold, tuning demo)
sql/            Databricks SQL queries
resources/      Workflow / job definitions as code
tests/          pytest with a local SparkSession
docs/           ARCHITECTURE, MODEL_CARD, PRIVACY, JD_MAP, WALKTHROUGH, ADRs
```
 
## Limitations
 
- Historical data (1999 to 2008) from US hospitals; not representative of current practice or of other populations.
- Tabular data only; there are no clinical notes, so this does not replicate text-based approaches such as NYUTron.
- No external or prospective validation, and no clinical evaluation.
- Subgroup and fairness checks are limited to the fields available in the dataset.
- Privacy: the dataset is de-identified and public, but the project follows sensitive-data habits anyway (no data in git, governance through Unity Catalog). `docs/PRIVACY.md` describes what would change under HIPAA or LGPD; the author has not worked under HIPAA.
## Next steps
 
- Text model on clinical notes (for example MIMIC-IV-Note, which requires credentialed access).
- Retrieval-augmented generation and Vector Search over de-identified guideline text, and a Genie space on the Gold tables.
- Drift monitoring beyond PSI and a retraining trigger.
- Infrastructure as code beyond job definitions.
## Acknowledgments and sources
 
- Dataset: UCI Machine Learning Repository, Diabetes 130-US Hospitals (1999-2008).
- Inspiration: public NYU Langone Health materials on NYUTron (published in *Nature*, 2023) and on its Databricks-based data strategy.
## License
 
MIT (code only). The dataset keeps its own license.
 
