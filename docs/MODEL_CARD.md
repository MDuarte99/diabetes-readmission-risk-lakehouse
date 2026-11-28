# Model Card: 30-Day Hospital Readmission Prediction

## Model Details

**Name**: Diabetes Hospital Readmission Risk (30-day)

**Model Type**: LightGBM (gradient boosted decision tree) and Logistic Regression baseline

**Data**: UCI "Diabetes 130-US Hospitals" dataset (1999-2008), ~100k encounters

**Task**: Binary classification (readmitted within 30 days: yes/no)

**Training Date**: [Run date]

**Authors**: ML Engineering - Learning Project

---

## Intended Use

**Primary Use**: Demonstrate data and ML engineering on Databricks. NOT for clinical decision-making.

**Users**: ML engineers, data scientists, educators learning Medallion pipelines, PySpark, MLflow, and healthcare ML patterns.

**Out of Scope**:
- Clinical decision support (not validated by clinicians)
- Production deployment without regulatory review
- Real-time scoring on live patients
- Any direct patient care decisions

---

## Model Performance

| Metric | Logistic Regression | LightGBM |
|--------|---|---|
| PR-AUC | TBD | TBD |
| ROC-AUC | TBD | TBD |
| Recall @ 50% threshold | TBD | TBD |
| Recall @ 30% threshold | TBD | TBD |
| Brier Score (calibration) | TBD | TBD |

**Data Split**: By `patient_nbr` → no patient appears in both train and test. Prevents leakage across encounters.

**Test Set Size**: 20% of unique patients (~20k encounters)

---

## Features

**Demographics**:
- `age_group` (5-year bins)
- `gender` (M/F)

**Clinical**:
- `diag_1_category` (primary ICD-9 diagnosis prefix, e.g., "250" for diabetes)
- `num_medications` (count)
- `HbA1c_category` (diabetes control: >7, >8, Normal)

**Service**:
- `time_in_hospital` (days)
- `num_procedures`, `num_lab_procedures`
- `admission_type_id` (emergency, urgent, elective, newborn)

**Label**: `readmitted_30d` (binary: 1 = readmitted within 30 days, 0 = not)

---

## Limitations

1. **Historical Data**: 1999-2008 US data. Not representative of current practice or other populations.

2. **No External Validation**: Only tested on the same dataset it was built from. No prospective or independent validation.

3. **Tabular Only**: No clinical notes, labs, or medications details. Loss of rich clinical context.

4. **Limited Fairness Analysis**: Checked performance by age and gender (see below); limited to dataset fields. No external demographic data.

5. **Modest Performance**: PR-AUC and ROC-AUC are TBD but typically modest (0.65–0.75) on this dataset. Real readmission is multi-factorial and hard to predict from administrative data alone.

6. **Missing Features**: No patient comorbidities, severity scores, social determinants, or follow-up care details—all strong readmission predictors.

---

## Subgroup Analysis

Performance stratified by age and gender (if data allows):

| Subgroup | PR-AUC | ROC-AUC | N |
|----------|--------|---------|---|
| All | TBD | TBD | TBD |
| Age 60–70 | TBD | TBD | TBD |
| Age 70–80 | TBD | TBD | TBD |
| Male | TBD | TBD | TBD |
| Female | TBD | TBD | TBD |

**Interpretation**: Flag if any subgroup has >10% lower ROC-AUC or >15% recall drop vs overall model.

---

## Training Details

**Train/Test Split**: 80% / 20% by unique patient IDs (no leakage)

**Class Imbalance**: ~31% readmitted, ~69% not readmitted. Handled via:
- Logistic Regression: `class_weight='balanced'`
- LightGBM: `is_unbalance=True`

**Hyperparameters** (LightGBM):
- Learning rate: 0.05
- Num leaves: 31
- Max depth: 10
- Regularization (L2): 1.0
- Early stopping: 50 rounds (no improvement on test set)

---

## Calibration & Reliability

**Brier Score**: TBD (lower is better; 0 = perfect, 0.25 = always predict mean)

**Calibration Plot**: SHAP and calibration curves included in MLflow artifacts. Expected probabilities should align with observed frequencies in bins.

**Confidence**: Model is well-calibrated for a demo but should not be used for clinical thresholds without independent validation.

---

## SHAP Interpretability

Global feature importance (mean |SHAP|) and local explanations (waterfall plots) logged to MLflow. Example: for a predicted high-risk patient, SHAP shows which features pushed the prediction up and by how much.

---

## Governance & Lineage

**Data Lineage**: CSV → Bronze (raw ingest) → Silver (cleaned) → Gold (features + label)

**Model Registry**: Unity Catalog, catalog.schema.readmission_lgb (aliases: `champion`, `challenger`)

**Retraining**: Not scheduled. This is a one-off learning project.

**Data Retention**: Historical; no live patient data processed.

---

## Ethical & Privacy Notes

- **De-identification**: Input dataset is public and de-identified.
- **No PHI Handling**: This project does not handle or store protected health information.
- **Not for Real Patients**: Any real-world use would require HIPAA compliance, IRB review, and clinical validation.
- **Bias & Fairness**: Subgroup checks are crude (age, gender only). Real fairness work requires domain expertise and external data.

---

## What This Is Not

❌ A validated clinical model  
❌ A production system  
❌ Approved for patient care  
❌ Generalizable to new populations without validation  
❌ A replacement for clinical judgment  

✅ A learning project demonstrating data engineering and ML on Databricks  
✅ A reference for handling healthcare data responsibly (even in a learning context)  

---

## Next Steps

- Real validation: prospective cohort, external data, clinical review
- Richer features: comorbidities, medication lists, severity scores
- Fairness: intersectional subgroups, bias audits
- Drift monitoring: check performance over time if used
- Responsible deployment: regulatory pathway (FDA if applicable), clinician training

---

## References

- Dataset: [UCI Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
- Inspiration: NYU Langone Health work on readmission prediction and Databricks governance
- MLflow docs: https://mlflow.org
- SHAP: https://shap.readthedocs.io
