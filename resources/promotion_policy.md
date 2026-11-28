# Model Promotion Policy

## Overview

Models are stored in Unity Catalog model registry with two aliases:
- **champion**: the current production model
- **challenger**: the candidate model being evaluated

## Promotion Criteria

A challenger is promoted to champion if it **beats the champion by at least 1% PR-AUC**.

```
promotion_metric = pr_auc
min_improvement = 0.01

if challenger_pr_auc >= champion_pr_auc + min_improvement:
    promote(challenger -> champion)
```

## Why PR-AUC?

Readmission is a rare-positive task (~30% positive class). PR-AUC:
- Prioritizes precision at recall levels that matter clinically
- Doesn't get fooled by imbalanced datasets
- Directly reflects the precision-recall tradeoff

## Alias Management

```sql
-- Promote v2 to champion
ALTER MODEL main.diabetes.readmission_lgb SET ALIAS champion FOR VERSION 2;

-- Get current champion
SELECT * FROM main.diabetes.readmission_lgb@champion;

-- Get challenger
SELECT * FROM main.diabetes.readmission_lgb@challenger;
```

## Governance

**Who can promote?**
- MLflow jobs (automated)
- ML team lead (manual promotion script)

**What gets promoted?**
- LightGBM models only (not sklearn baselines, to keep it simple)
- Must have all metrics: pr_auc, roc_auc, brier, calibration

**Approval?**
- Automated if criteria met; no manual gate for this learning project
- In production, add: clinical review, data drift checks, A/B test gates

## Batch Scoring

Batch scoring reads the **champion** model (not challenger):

```python
champion_model = mlflow.pyfunc.load_model("models:/catalog.schema.model@champion")
predictions = champion_model.predict(X_new)
```

## Retraining Trigger

Not scheduled for this learning project. Manual re-training when:
- New data available (Gold table refreshed)
- Feature engineering changes
- Performance drift detected

## Monitoring

Log to MLflow:
- Model version
- Champion & challenger PR-AUC, ROC-AUC
- Promotion decision (approved/rejected + reason)

Track in `docs/WALKTHROUGH.md` for interview.
