"""Gold layer: feature engineering and label creation."""

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import (
    col, when, to_date, datediff, coalesce, expr, case
)


def engineer_features(df: DataFrame) -> DataFrame:
    """
    Create engineered features from Silver table.

    Features:
      - Demographics: age_group, gender
      - Clinical: num_medications, diag_1_category, HbA1c_result
      - Service: time_in_hospital, num_procedures, num_lab_procedures
      - Encounter: admission_type_id (as categorical)

    Returns:
        DataFrame with feature columns.
    """
    # Age grouping (parse age ranges like "[60,70)" to midpoint)
    df = df.withColumn(
        "age_group",
        when(col("age") == "[0,10)", 5)
        .when(col("age") == "[10,20)", 15)
        .when(col("age") == "[20,30)", 25)
        .when(col("age") == "[30,40)", 35)
        .when(col("age") == "[40,50)", 45)
        .when(col("age") == "[50,60)", 55)
        .when(col("age") == "[60,70)", 65)
        .when(col("age") == "[70,80)", 75)
        .otherwise(85),  # 80+
    )

    # Gender (keep as is, or encode: M=0, F=1)
    df = df.withColumn("gender", col("gender"))

    # HbA1c result categories (normalize)
    df = df.withColumn(
        "HbA1c_category",
        when(col("HbA1c_result") == ">7", 1)
        .when(col("HbA1c_result") == ">8", 1)
        .when(col("HbA1c_result") == "Normal", 0)
        .otherwise(None),
    )

    # Service intensity: total procedures
    df = df.withColumn(
        "total_procedures",
        coalesce(col("num_procedures"), 0) + coalesce(col("num_lab_procedures"), 0),
    )

    # Medication count is already a feature
    # Keep time_in_hospital, num_medications, diag_1_category

    return df


def create_readmission_label(df: DataFrame) -> DataFrame:
    """
    Create 30-day readmission label.

    Logic:
      - readmitted == '<30' -> readmitted_30d = 1
      - readmitted == '>30' or 'NO' -> readmitted_30d = 0

    Returns:
        DataFrame with readmitted_30d column (int: 0 or 1).
    """
    df = df.withColumn(
        "readmitted_30d",
        when(col("readmitted") == "<30", 1).otherwise(0),
    )

    # Verify label distribution
    label_dist = df.groupBy("readmitted_30d").count().collect()
    for row in label_dist:
        print(f"Label {row['readmitted_30d']}: {row['count']} rows")

    return df


def select_gold_columns(df: DataFrame) -> DataFrame:
    """
    Select final Gold table columns: encounter key, features, and label.

    Gold columns:
      - encounter_id, patient_nbr (key)
      - admission_date, discharge_date, length_of_stay
      - age_group, gender (demographics)
      - diag_1_category (primary diagnosis)
      - num_medications, total_procedures (clinical intensity)
      - HbA1c_category (diabetes control)
      - readmitted_30d (label)
    """
    gold_cols = [
        "encounter_id",
        "patient_nbr",
        "admission_date",
        "discharge_date",
        "time_in_hospital",
        "age_group",
        "gender",
        "diag_1_category",
        "num_medications",
        "total_procedures",
        "num_lab_procedures",
        "num_procedures",
        "admission_type_id",
        "HbA1c_category",
        "readmitted_30d",
    ]

    # Keep only columns that exist
    gold_cols = [c for c in gold_cols if c in df.columns]
    df = df.select(*gold_cols)

    return df


def transform_silver_to_gold(
    spark: SparkSession,
    silver_table: str,
    gold_table: str,
) -> DataFrame:
    """
    Full transformation: Silver -> Gold.
    One row per admission with features and label.
    """
    df = spark.read.table(silver_table)

    df = engineer_features(df)
    df = create_readmission_label(df)
    df = select_gold_columns(df)

    df.write.mode("overwrite").option("mergeSchema", "true").saveAsTable(gold_table)

    row_count = df.count()
    print(f"✓ Gold created: {row_count} rows, table={gold_table}")

    return df
