import os
import time
import pytest
import pandas as pd
from src.pipeline.lakehouse import (
    ingest_to_bronze,
    build_silver_layer,
    query_lakehouse,
    log_lineage,
    get_lineage_history
)


def test_ingest_to_bronze_creates_partition_and_metadata(sample_raw_df, temp_lakehouse_dirs):
    partition_date = "2026-10-19"
    source_batch = "batch_test_001"

    parquet_path = ingest_to_bronze(
        sample_raw_df,
        partition_date=partition_date,
        source_batch=source_batch
    )

    assert os.path.exists(parquet_path)
    assert f"ingest_date={partition_date}" in parquet_path

    ingested_df = pd.read_parquet(parquet_path)
    assert len(ingested_df) == len(sample_raw_df)
    assert "_ingested_at" in ingested_df.columns
    assert "_source_batch" in ingested_df.columns
    assert (ingested_df["_source_batch"] == source_batch).all()


def test_build_silver_layer_deduplication(sample_raw_df, temp_lakehouse_dirs):
    # Create two duplicate rows with different timestamps
    df_with_dupes = pd.concat([sample_raw_df, sample_raw_df.iloc[[0]]], ignore_index=True)
    bronze_path = ingest_to_bronze(df_with_dupes, partition_date="2026-10-19", source_batch="batch_dupes")

    silver_path = build_silver_layer(bronze_path)
    assert os.path.exists(silver_path)

    silver_df = pd.read_parquet(silver_path)
    # The duplicate customerID should be deduplicated by DuckDB QUALIFY ROW_NUMBER()
    assert len(silver_df) == len(sample_raw_df)
    assert silver_df["customerID"].duplicated().sum() == 0


def test_build_silver_layer_totalcharges_whitespace_sanitization(sample_raw_df, temp_lakehouse_dirs):
    df_anomaly = sample_raw_df.copy()
    df_anomaly.loc[0, "TotalCharges"] = "   "
    target_id = sample_raw_df.loc[0, "customerID"]
    bronze_path = ingest_to_bronze(df_anomaly, partition_date="2026-10-19", source_batch="batch_whitespace")

    silver_path = build_silver_layer(bronze_path)
    silver_df = pd.read_parquet(silver_path).set_index("customerID")

    # Whitespace in TotalCharges should be cleanly converted to 0.0 float
    assert pd.api.types.is_float_dtype(silver_df["TotalCharges"])
    assert silver_df.loc[target_id, "TotalCharges"] == 0.0


def test_query_lakehouse_select_success(sample_raw_df, temp_lakehouse_dirs):
    bronze_path = ingest_to_bronze(sample_raw_df, partition_date="2026-10-19", source_batch="batch_query")
    build_silver_layer(bronze_path)

    res = query_lakehouse("SELECT customerID, tenure, MonthlyCharges FROM silver_customers ORDER BY tenure ASC")
    assert isinstance(res, pd.DataFrame)
    assert len(res) == 3
    assert list(res.columns) == ["customerID", "tenure", "MonthlyCharges"]


def test_query_lakehouse_blocks_mutation_ddl(sample_raw_df, temp_lakehouse_dirs):
    bronze_path = ingest_to_bronze(sample_raw_df, partition_date="2026-10-19", source_batch="batch_security")
    build_silver_layer(bronze_path)

    with pytest.raises(PermissionError, match="only SELECT"):
        query_lakehouse("DROP VIEW silver_customers")

    with pytest.raises(PermissionError, match="only SELECT"):
        query_lakehouse("CREATE TABLE hack AS SELECT 1")

    with pytest.raises(PermissionError, match="only SELECT"):
        query_lakehouse("DELETE FROM silver_customers")


def test_query_lakehouse_blocks_external_access(sample_raw_df, temp_lakehouse_dirs, tmp_path):
    bronze_path = ingest_to_bronze(sample_raw_df, partition_date="2026-10-19", source_batch="batch_security_ext")
    build_silver_layer(bronze_path)

    bad_export = str(tmp_path / "bad_export.parquet").replace("\\", "/")
    with pytest.raises(Exception):
        # Even if packaged inside a query, external filesystem access is disabled
        query_lakehouse(f"COPY (SELECT * FROM silver_customers) TO '{bad_export}'")

    assert not os.path.exists(bad_export)


def test_lineage_logging_and_retrieval(temp_lakehouse_dirs):
    log_lineage(
        stage="TEST_STAGE",
        source_artifacts=["source.csv"],
        target_artifacts=["target.parquet"],
        records_in=100,
        records_out=95,
        metadata={"test_key": "test_val"}
    )

    history = get_lineage_history()
    assert isinstance(history, pd.DataFrame)
    assert len(history) >= 1
    assert history.iloc[0]["stage"] == "TEST_STAGE"
    assert history.iloc[0]["records_in"] == 100
    assert history.iloc[0]["records_out"] == 95


def test_build_silver_layer_reads_all_bronze_batches_latest_wins(sample_raw_df, temp_lakehouse_dirs):
    ingest_to_bronze(sample_raw_df, partition_date="2026-10-18", source_batch="batch_old")
    time.sleep(0.05)  # make sure the second batch has a later _ingested_at

    updated = sample_raw_df.iloc[[0]].copy()
    updated["MonthlyCharges"] = 99.99
    ingest_to_bronze(updated, partition_date="2026-10-19", source_batch="batch_new")

    silver_df = pd.read_parquet(build_silver_layer()).set_index("customerID")

    # 3 + 1 Bronze rows -> 3 unique customers; the newest record wins
    first_id = sample_raw_df.loc[0, "customerID"]
    assert len(silver_df) == len(sample_raw_df)
    assert silver_df.loc[first_id, "MonthlyCharges"] == 99.99
    assert silver_df.loc[first_id, "_source_batch"] == "batch_new"

    history = get_lineage_history()
    silver_event = history[history["stage"] == "BRONZE_TO_SILVER"].iloc[0]
    assert silver_event["records_in"] == 4
    assert silver_event["records_out"] == 3
    assert len(silver_event["source_artifacts"]) == 2
    assert silver_event["metadata"]["bronze_files_read"] == 2
