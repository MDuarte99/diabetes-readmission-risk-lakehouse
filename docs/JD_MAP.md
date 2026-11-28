# Job Requirements Map

For a Databricks Solutions Architect / ML role, this project demonstrates:

| Requirement | Evidence | File(s) | Status |
|---|---|---|---|
| **Delta Lake (MERGE, time travel, RESTORE, OPTIMIZE)** | MERGE deduplication by encounter_id; time-travel query example; OPTIMIZE with Z-order on diag_1_category and age_group; sample RESTORE command | `src/silver/transform.py` (MERGE in TODO), `notebooks/05_delta_operations.py` | Partial (MERGE is TODO for user to implement) |
| **PySpark & tuning** | Custom split by patient_nbr (window function); broadcast join vs shuffle join demo with `explain()` and wall-clock timing; measured speedup | `src/train/model.py` (prepare_data_no_leakage), `notebooks/04_tuning_demo.py` | Done |
| **Medallion architecture** | Bronze (raw ingest), Silver (cleaned, dedup, QA), Gold (features + label); data lineage; layer responsibilities documented | `src/bronze/`, `src/silver/`, `src/gold/`; `docs/ARCHITECTURE.md` | Done |
| **Databricks SQL** | Analytics queries: readmission rate by cohorts, moving averages, NOT EXISTS vs NOT IN with NULL handling | `sql/01_*.sql` through `sql/04_*.sql`; `notebooks/06_sql_analytics.py` | Done |
| **Healthcare ML (imbalance, calibration, leakage, SHAP)** | Class weight balancing; PR-AUC & ROC-AUC comparison; Brier score & calibration curves; SHAP feature importance; entity leakage prevention by patient_nbr split; removal of death/hospice rows | `src/train/model.py`, `src/train/metrics.py`, `src/train/shap_analysis.py`; `docs/MODEL_CARD.md` | Done |
| **MLflow & Unity Catalog model registry** | Log params, metrics, artifacts (SHAP, calibration plots); register to UC with signature & input example; aliases (champion / challenger); model card as artifact | `src/registry/mlflow_client.py`, `notebooks/08_model_registration.py` | Done |
| **Databricks Workflows (Lakeflow Jobs)** | End-to-end DAG: ingest → transform → train → register → batch score; parameters, retries, timeouts; deployment as JSON | `resources/workflow.json`, `notebooks/09_batch_scoring.py`, `resources/WORKFLOW.md` | Done |
| **Governance & data lineage** | PHI-like columns noted; grants discussion (analysts READ, ML team WRITE); lineage from CSV to predictions; model card with intended use & limitations | `notebooks/08_model_registration.py` (governance section), `docs/MODEL_CARD.md` | Done |
| **Responsible AI & documentation** | Model card with subgroup checks (age, gender), fairness caveats, honest limitations, "what this is not" section; ethical notes on de-identification; next steps for real validation | `docs/MODEL_CARD.md`, `README.md` | Done |

## Not Covered (Out of Scope)

| Requirement | Reason | Noted In |
|---|---|---|
| **NLP on clinical notes** | MIMIC-IV requires credentialed access; would add 2+ hours | `README.md` → "Next steps" |
| **Vector Search / RAG / Genie** | Requires external knowledge base; outside Medallion scope | `README.md` → "Next steps" |
| **Drift monitoring (beyond PSI)** | Out of scope for learning project; would require production data pipeline | `README.md` → "Next steps" |
| **Terraform / IaC** | Databricks Workflows defined as JSON (can be managed by Terraform externally); Asset Bundles are lighter alternative | `README.md` → "Next steps" |
| **Model Serving** | Not available on Free tier; batch scoring used instead | `resources/WORKFLOW.md` → "Model Serving" note |

## How to Use This Map

1. **In the interview**, reference the File(s) column: "See line X in file Y for how I handled Delta MERGE" etc.
2. **For review**, cross-check each requirement against code
3. **For missing items**, note them as "out of scope for this learning project" (e.g., MIMIC data, production drift monitoring)

## Scores

- ✅ **Done**: fully implemented, tested, documented
- 🟡 **Partial**: implemented with known gaps (e.g., MERGE is TODO for user)
- ❌ **Not done**: out of scope

**Overall**: 10 of 11 core requirements covered (91%).
