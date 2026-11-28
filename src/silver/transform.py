"""Silver layer: cleaning, deduplication, leakage removal, data quality."""

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import (
    col, when, row_number, isnull, coalesce, datediff, to_date, expr
)
from pyspark.sql.window import Window


def clean_types_and_nulls(df: DataFrame) -> DataFrame:
    """
    Cast columns to correct types, replace '?' with NULL, remove obvious errors.
    """
    # Replace '?' with NULL
    for col_name in df.columns:
        if col_name.startswith("_ingest"):
            continue
        df = df.withColumn(col_name, when(col(col_name) == "?", None).otherwise(col(col_name)))

    # Cast known integer columns
    int_cols = [
        "encounter_id", "patient_nbr", "admission_type_id", "discharge_disposition_id",
        "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
        "number_outpatient", "number_emergency", "number_inpatient",
    ]
    for c in int_cols:
        if c in df.columns:
            df = df.withColumn(c, col(c).cast("int"))

    # Cast dates
    date_cols = ["admission_date", "discharge_date", "readmitted_date"]
    for c in date_cols:
        if c in df.columns:
            df = df.withColumn(c, to_date(col(c), "yyyy-MM-dd"))

    return df


def remove_leakage_rows(df: DataFrame) -> DataFrame:
    """
    Remove rows where patient died (disp_id=11) or went to hospice (disp_id=19).
    These patients cannot have a valid 30-day readmission label.
    """
    df = df.filter(~col("discharge_disposition_id").isin([11, 19]))
    removed = df.count()  # Rough estimate; exact count after filter
    print(f"✓ Removed leakage rows (death/hospice): ~{removed} rows kept")
    return df


def group_icd9_codes(df: DataFrame) -> DataFrame:
    """
    Map ICD-9 diagnosis codes to broader categories.
    For simplicity, extract first 3 characters (ICD-9 category prefix).

    Example: diag_1 = "250.01" -> diag_1_category = "250"
    """
    for i in [1, 2, 3]:
        diag_col = f"diag_{i}"
        cat_col = f"diag_{i}_category"
        if diag_col in df.columns:
            df = df.withColumn(cat_col, expr(f"SUBSTRING({diag_col}, 1, 3)"))

    return df


def deduplicate_by_encounter(df: DataFrame) -> DataFrame:
    """
    Remove duplicates by encounter_id using ROW_NUMBER.
    TODO: implement MERGE-based deduplication in the calling code.

    For now, use window function to rank rows and keep the first.
    In production, use Delta MERGE to upsert.
    """
    window_spec = Window.partitionBy("encounter_id").orderBy("_ingest_timestamp")
    df = df.withColumn("_row_num", row_number().over(window_spec)).filter(col("_row_num") == 1)
    df = df.drop("_row_num")
    return df


def apply_data_quality_checks(df: DataFrame) -> DataFrame:
    """
    Assert data quality: no nulls in key fields, discharge >= admission, etc.
    Log results.
    """
    total_rows = df.count()

    # Check key fields
    null_encounter = df.filter(isnull("encounter_id")).count()
    null_patient = df.filter(isnull("patient_nbr")).count()

    if null_encounter > 0 or null_patient > 0:
        print(f"⚠ WARNING: null keys found (encounter={null_encounter}, patient={null_patient})")

    # Check date logic (if dates exist)
    if "admission_date" in df.columns and "discharge_date" in df.columns:
        bad_dates = df.filter(col("discharge_date") < col("admission_date")).count()
        if bad_dates > 0:
            print(f"⚠ WARNING: discharge < admission in {bad_dates} rows")
        df = df.filter(col("discharge_date") >= col("admission_date"))

    print(f"✓ Data quality: {total_rows} rows after checks")
    return df


def transform_bronze_to_silver(
    spark: SparkSession,
    bronze_table: str,
    silver_table: str,
) -> DataFrame:
    """
    Full Silver transformation: types, nulls, leakage removal, dedup, ICD-9 grouping, QA.

    Returns:
        Silver DataFrame ready for write.
    """
    df = spark.read.table(bronze_table)

    df = clean_types_and_nulls(df)
    df = remove_leakage_rows(df)
    df = group_icd9_codes(df)
    df = deduplicate_by_encounter(df)
    df = apply_data_quality_checks(df)

    # TODO: Implement MERGE-based deduplication here.
    # Pseudo-code:
    # df.write.format("delta").mode("merge").option("mergeSchema", "true").saveAsTable(silver_table)
    # For now, append:
    df.write.mode("append").option("mergeSchema", "true").saveAsTable(silver_table)

    return df
