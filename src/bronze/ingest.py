"""Bronze layer: raw ingest from UC Volume with ingestion metadata."""

from datetime import datetime
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import lit, current_timestamp


def ingest_csv_to_bronze(
    spark: SparkSession,
    csv_path: str,
    target_table: str,
    catalog: str,
    schema: str,
) -> DataFrame:
    """
    Read CSV from UC Volume, add ingestion metadata, write to Bronze Delta table.

    Args:
        spark: SparkSession
        csv_path: UC path to CSV (e.g., /Volumes/main/diabetes/raw/diabetic_data.csv)
        target_table: Fully qualified table name (e.g., main.diabetes.diabetes_bronze)
        catalog: UC catalog name
        schema: UC schema name

    Returns:
        Bronze DataFrame with _ingest_timestamp, _ingest_file, _ingest_batch_id
    """
    batch_id = datetime.now().isoformat()

    df = spark.read.csv(csv_path, header=True, inferSchema=False)

    df_bronze = (
        df
        .withColumn("_ingest_timestamp", current_timestamp())
        .withColumn("_ingest_file", lit(csv_path))
        .withColumn("_ingest_batch_id", lit(batch_id))
    )

    df_bronze.write.mode("append").option("mergeSchema", "true").saveAsTable(target_table)

    row_count = df_bronze.count()
    print(f"✓ Bronze ingested: {row_count} rows, table={target_table}, batch_id={batch_id}")

    return df_bronze
