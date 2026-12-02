
from src.pipeline.data_contracts import (
    SilverTelcoSchema,
    validate_raw_feed,
    validate_silver_feed
)


def test_raw_feed_valid_data(sample_raw_df):
    results = validate_raw_feed(sample_raw_df)
    assert results["is_valid"] is True
    assert len(results["warnings"]) == 0
    assert results["total_records"] == 3
    assert results["columns_count"] == 21


def test_raw_feed_missing_column(sample_raw_df):
    corrupted_df = sample_raw_df.drop(columns=["MonthlyCharges"])
    results = validate_raw_feed(corrupted_df)
    assert results["is_valid"] is False
    assert any("MonthlyCharges" in w for w in results["warnings"])


def test_raw_feed_duplicate_primary_key(sample_raw_df):
    corrupted_df = sample_raw_df.copy()
    corrupted_df.loc[1, "customerID"] = corrupted_df.loc[0, "customerID"]
    results = validate_raw_feed(corrupted_df)
    assert results["is_valid"] is False
    assert any("duplicates" in w for w in results["warnings"])


def test_raw_feed_null_primary_key(sample_raw_df):
    corrupted_df = sample_raw_df.copy()
    corrupted_df.loc[0, "customerID"] = None
    results = validate_raw_feed(corrupted_df)
    assert results["is_valid"] is False
    assert any("nulls" in w for w in results["warnings"])


def test_raw_feed_negative_tenure(sample_raw_df):
    corrupted_df = sample_raw_df.copy()
    corrupted_df.loc[0, "tenure"] = -10
    results = validate_raw_feed(corrupted_df)
    assert results["is_valid"] is False
    assert any("negative tenure" in w for w in results["warnings"])


def test_raw_feed_non_positive_monthly_charges(sample_raw_df):
    corrupted_df = sample_raw_df.copy()
    corrupted_df.loc[0, "MonthlyCharges"] = 0.0
    results = validate_raw_feed(corrupted_df)
    assert results["is_valid"] is False
    assert any("non-positive MonthlyCharges" in w for w in results["warnings"])


def test_raw_feed_totalcharges_whitespace_anomaly(sample_raw_df):
    df_with_blank = sample_raw_df.copy()
    df_with_blank.loc[0, "TotalCharges"] = "   "
    results = validate_raw_feed(df_with_blank)
    # TotalCharges whitespace is a known data quality flag scheduled for Silver cleaning
    assert any("whitespace in TotalCharges" in w for w in results["warnings"])


def test_raw_feed_invalid_contract_category(sample_raw_df):
    corrupted_df = sample_raw_df.copy()
    corrupted_df.loc[0, "Contract"] = "Indefinite"
    results = validate_raw_feed(corrupted_df)
    assert any("Unrecognized contract categories" in w for w in results["warnings"])


def test_silver_feed_valid_data(sample_silver_df):
    results = validate_silver_feed(sample_silver_df)
    assert results["is_valid"] is True
    assert len(results["warnings"]) == 0
    assert results["total_records"] == 3


def test_silver_feed_non_numeric_totalcharges(sample_silver_df):
    corrupted_df = sample_silver_df.copy()
    corrupted_df["TotalCharges"] = corrupted_df["TotalCharges"].astype(str)
    results = validate_silver_feed(corrupted_df)
    assert results["is_valid"] is False
    assert any("not numeric" in w for w in results["warnings"])


def test_silver_feed_missing_audit_columns(sample_silver_df):
    corrupted_df = sample_silver_df.drop(columns=["_ingested_at"])
    results = validate_silver_feed(corrupted_df)
    assert any("Missing lakehouse audit metadata" in w for w in results["warnings"])


def test_silver_telco_schema_validation_passes(sample_silver_df):
    validated = SilverTelcoSchema.validate(sample_silver_df)
    assert len(validated) == len(sample_silver_df)
