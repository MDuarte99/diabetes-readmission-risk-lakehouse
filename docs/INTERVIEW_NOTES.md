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
