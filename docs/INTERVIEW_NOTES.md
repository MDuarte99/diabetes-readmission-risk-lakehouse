# Interview Notes

## Phase 0: Medallion Architecture & Databricks Free Tier

### Q1: Why does Silver remove death and hospice discharge rows?
**Your answer**: (Deferred to interviewer answer)

**Correct answer**: Data leakage. Patients who died or went to hospice cannot have a valid 30-day readmission label—they're not alive or in the system to be readmitted. Including them teaches the model spurious correlations (e.g., "predict death instead of readmission"), corrupting the target.

**Key insight**: Leakage rows bias metrics and produce models that won't generalize to new patients who survive discharge.

---

### Q2: Why avoid partitioning Bronze but add it to Silver/Gold?
**Your answer**: "We avoid partitioning the Bronze layer to prioritize fast, append-only ingestion and prevent the small-file problem, while adding partitions in Silver or Gold to optimize downstream analytical queries and targeted updates."

**Evaluation**: ✅ Correct. You identified:
- Bronze: fast ingestion, small-file management
- Silver/Gold: analytical query optimization

**Nuance to add**: 
- Bronze partitioning overhead isn't justified on small data (100k rows).
- Silver/Gold partition column should match downstream query patterns (e.g., `discharge_month` if analysts filter by date range).
- Partition count: aim for 2-10 partitions; too many cause overhead, too few lose pruning benefit.

**Tradeoff summary**: Write speed (Bronze) vs read speed (Silver/Gold). Early layers optimize ingestion; later layers optimize queries.

---

## Phase 2: Databricks SQL & Window Functions

(Skipped interview questions per user request.)

---

## Phase 3: Model Training & Metrics

### Q1: Why use PR-AUC over ROC-AUC for imbalanced classification (31% readmitted)?
**Your answer**: "PR-AUC is better for low-prevalence problems because it evaluates how well a model identifies rare positive cases without flooding clinicians with false alarms. ROC-AUC looks deceptively high even when a model performs poorly in practice."

**Evaluation**: ✅ Correct. You identified:
- Low-prevalence focus: PR-AUC penalizes false positives harder
- Clinical consequence: ROC-AUC can hide poor precision
- Practical implication: clinicians care about precision at high recall, not just aggregate ranking

**Nuance**: ROC-AUC @ 31% positive: AUC can be 0.7+ even for a model that's not much better than predicting mean. PR-AUC @ 31% positive: harder to game; forces precision-recall tradeoff to be explicit.

### Q2: Leakage from random split instead of patient_nbr?
**Your answer**: "Entity (group) data leakage. Encounters from the same patient end up in both train and test sets."

**Evaluation**: ✅ Correct. Named it precisely: group/entity leakage. Consequence: test set is not independent; model learns patient-specific patterns (e.g., "this patient always gets readmitted") that won't generalize.

**Key insight**: Leakage happens because a patient's encounters are not independent events. Train learns signal from patient A's first encounter; test sees patient A's second encounter—model appears to generalize but is actually memorizing.

---
