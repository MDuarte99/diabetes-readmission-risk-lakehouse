"""pytest tests for Medallion transformations (local PySpark + Delta)."""

import pytest
from pyspark.sql import SparkSession, Row
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, DateType, TimestampType
)

from src.bronze.ingest import ingest_csv_to_bronze
from src.silver.transform import (
    clean_types_and_nulls, remove_leakage_rows, group_icd9_codes, deduplicate_by_encounter
)
from src.gold.features import engineer_features, create_readmission_label


@pytest.fixture(scope="session")
def spark():
    """Create a local SparkSession for testing."""
    return (
        SparkSession.builder
        .master("local[1]")
        .appName("test-readmission-pipeline")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .getOrCreate()
    )


class TestBronzeIngest:
    """Tests for Bronze ingest layer."""

    def test_clean_types_and_nulls(self, spark):
        """Test that ? is replaced with NULL and types are cast."""
        schema = StructType([
            StructField("encounter_id", StringType()),
            StructField("patient_nbr", StringType()),
            StructField("diag_1", StringType()),
        ])
        data = [
            Row(encounter_id="123", patient_nbr="456", diag_1="250.01"),
            Row(encounter_id="124", patient_nbr="?", diag_1="?"),
        ]
        df = spark.createDataFrame(data, schema)

        df_clean = clean_types_and_nulls(df)

        assert df_clean.count() == 2
        assert df_clean.filter("patient_nbr IS NULL").count() == 1
        assert df_clean.filter("diag_1 IS NULL").count() == 1


class TestSilverTransform:
    """Tests for Silver layer transformations."""

    def test_remove_leakage_rows(self, spark):
        """Test that rows with discharge_disposition 11 (death) or 19 (hospice) are removed."""
        schema = StructType([
            StructField("encounter_id", IntegerType()),
            StructField("patient_nbr", IntegerType()),
            StructField("discharge_disposition_id", IntegerType()),
        ])
        data = [
            Row(encounter_id=1, patient_nbr=100, discharge_disposition_id=1),
            Row(encounter_id=2, patient_nbr=101, discharge_disposition_id=11),  # death
            Row(encounter_id=3, patient_nbr=102, discharge_disposition_id=19),  # hospice
            Row(encounter_id=4, patient_nbr=103, discharge_disposition_id=5),
        ]
        df = spark.createDataFrame(data, schema)

        df_clean = remove_leakage_rows(df)

        assert df_clean.count() == 2
        assert df_clean.filter("discharge_disposition_id IN (11, 19)").count() == 0

    def test_group_icd9_codes(self, spark):
        """Test ICD-9 code grouping (extract prefix)."""
        schema = StructType([
            StructField("encounter_id", IntegerType()),
            StructField("diag_1", StringType()),
        ])
        data = [
            Row(encounter_id=1, diag_1="250.01"),
            Row(encounter_id=2, diag_1="414.8"),
        ]
        df = spark.createDataFrame(data, schema)

        df_grouped = group_icd9_codes(df)

        assert "diag_1_category" in df_grouped.columns
        result = df_grouped.select("diag_1_category").collect()
        assert result[0]["diag_1_category"] == "250"
        assert result[1]["diag_1_category"] == "414"

    def test_deduplicate_by_encounter(self, spark):
        """Test deduplication by encounter_id."""
        from pyspark.sql.functions import to_timestamp, lit

        schema = StructType([
            StructField("encounter_id", IntegerType()),
            StructField("patient_nbr", IntegerType()),
            StructField("_ingest_timestamp", TimestampType()),
        ])
        # Simulate two rows with same encounter_id, different timestamps
        data = [
            Row(encounter_id=1, patient_nbr=100, _ingest_timestamp=None),
            Row(encounter_id=1, patient_nbr=100, _ingest_timestamp=None),
            Row(encounter_id=2, patient_nbr=101, _ingest_timestamp=None),
        ]
        df = spark.createDataFrame(data, schema)

        df_dedup = deduplicate_by_encounter(df)

        assert df_dedup.count() == 2  # 1 from encounter_id=1 + 1 from encounter_id=2


class TestGoldFeatures:
    """Tests for Gold layer feature engineering."""

    def test_create_readmission_label(self, spark):
        """Test readmission label creation."""
        schema = StructType([
            StructField("encounter_id", IntegerType()),
            StructField("readmitted", StringType()),
        ])
        data = [
            Row(encounter_id=1, readmitted="<30"),
            Row(encounter_id=2, readmitted=">30"),
            Row(encounter_id=3, readmitted="NO"),
        ]
        df = spark.createDataFrame(data, schema)

        df_labeled = create_readmission_label(df)

        result = df_labeled.select("readmitted_30d").collect()
        assert result[0]["readmitted_30d"] == 1  # <30
        assert result[1]["readmitted_30d"] == 0  # >30
        assert result[2]["readmitted_30d"] == 0  # NO

    def test_engineer_features(self, spark):
        """Test feature engineering: age grouping, etc."""
        schema = StructType([
            StructField("encounter_id", IntegerType()),
            StructField("age", StringType()),
            StructField("num_procedures", IntegerType()),
            StructField("num_lab_procedures", IntegerType()),
            StructField("HbA1c_result", StringType()),
        ])
        data = [
            Row(encounter_id=1, age="[60,70)", num_procedures=1, num_lab_procedures=2, HbA1c_result=">7"),
            Row(encounter_id=2, age="[0,10)", num_procedures=0, num_lab_procedures=0, HbA1c_result="Normal"),
        ]
        df = spark.createDataFrame(data, schema)

        df_features = engineer_features(df)

        result = df_features.select("age_group", "total_procedures", "HbA1c_category").collect()
        assert result[0]["age_group"] == 65
        assert result[0]["total_procedures"] == 3
        assert result[0]["HbA1c_category"] == 1
