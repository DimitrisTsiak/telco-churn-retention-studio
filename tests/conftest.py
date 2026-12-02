import os
import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_raw_df():
    """Provides a synthetic valid raw dataset matching RawTelcoSchema."""
    return pd.DataFrame({
        "customerID": ["7590-VHVEG", "5575-GNVDE", "3668-QPYBK"],
        "gender": ["Female", "Male", "Male"],
        "SeniorCitizen": [0, 0, 0],
        "Partner": ["Yes", "No", "No"],
        "Dependents": ["No", "No", "No"],
        "tenure": [1, 34, 2],
        "PhoneService": ["No", "Yes", "Yes"],
        "MultipleLines": ["No phone service", "No", "No"],
        "InternetService": ["DSL", "DSL", "DSL"],
        "OnlineSecurity": ["No", "Yes", "Yes"],
        "OnlineBackup": ["Yes", "No", "Yes"],
        "DeviceProtection": ["No", "Yes", "No"],
        "TechSupport": ["No", "No", "No"],
        "StreamingTV": ["No", "No", "No"],
        "StreamingMovies": ["No", "No", "No"],
        "Contract": ["Month-to-month", "One year", "Month-to-month"],
        "PaperlessBilling": ["Yes", "No", "Yes"],
        "PaymentMethod": ["Electronic check", "Mailed check", "Mailed check"],
        "MonthlyCharges": [29.85, 56.95, 53.85],
        "TotalCharges": ["29.85", "1889.5", "108.15"],
        "Churn": ["No", "No", "Yes"]
    })


@pytest.fixture
def sample_silver_df():
    """Provides a synthetic valid Silver dataset matching SilverTelcoSchema."""
    return pd.DataFrame({
        "customerID": ["7590-VHVEG", "5575-GNVDE", "3668-QPYBK"],
        "gender": ["Female", "Male", "Male"],
        "SeniorCitizen": [0, 0, 0],
        "Partner": ["Yes", "No", "No"],
        "Dependents": ["No", "No", "No"],
        "tenure": [1, 34, 2],
        "PhoneService": ["No", "Yes", "Yes"],
        "MultipleLines": ["No phone service", "No", "No"],
        "InternetService": ["DSL", "DSL", "DSL"],
        "OnlineSecurity": ["No", "Yes", "Yes"],
        "OnlineBackup": ["Yes", "No", "Yes"],
        "DeviceProtection": ["No", "Yes", "No"],
        "TechSupport": ["No", "No", "No"],
        "StreamingTV": ["No", "No", "No"],
        "StreamingMovies": ["No", "No", "No"],
        "Contract": ["Month-to-month", "One year", "Month-to-month"],
        "PaperlessBilling": ["Yes", "No", "Yes"],
        "PaymentMethod": ["Electronic check", "Mailed check", "Mailed check"],
        "MonthlyCharges": [29.85, 56.95, 53.85],
        "TotalCharges": [29.85, 1889.50, 108.15],
        "Churn": ["No", "No", "Yes"],
        "_ingested_at": ["2026-10-19T12:00:00Z", "2026-10-19T12:00:00Z", "2026-10-19T12:00:00Z"],
        "_source_batch": ["batch_001", "batch_001", "batch_001"]
    })


@pytest.fixture
def temp_lakehouse_dirs(tmp_path, monkeypatch):
    """Isolates Lakehouse directories to tmp_path to prevent side-effects on production data."""
    import src.pipeline.lakehouse as lakehouse

    bronze_dir = str(tmp_path / "bronze")
    silver_dir = str(tmp_path / "silver")
    gold_dir = str(tmp_path / "gold")
    lineage_path = str(tmp_path / "lineage_manifest.jsonl")

    monkeypatch.setattr(lakehouse, "BRONZE_DIR", bronze_dir)
    monkeypatch.setattr(lakehouse, "SILVER_DIR", silver_dir)
    monkeypatch.setattr(lakehouse, "GOLD_DIR", gold_dir)
    monkeypatch.setattr(lakehouse, "LINEAGE_MANIFEST_PATH", lineage_path)

    os.makedirs(bronze_dir, exist_ok=True)
    os.makedirs(silver_dir, exist_ok=True)
    os.makedirs(gold_dir, exist_ok=True)

    return {
        "bronze": bronze_dir,
        "silver": silver_dir,
        "gold": gold_dir,
        "lineage": lineage_path
    }


@pytest.fixture
def temp_db_path(tmp_path, monkeypatch):
    """Points SQLite DB_PATH to a temporary database file."""
    import src.retention.db as db

    temp_db = str(tmp_path / "campaigns_test.db")
    monkeypatch.setattr(db, "DB_PATH", temp_db)
    return temp_db


class MockSHAPExplanation:
    """Mock object mimicking shap.Explanation with a .values attribute."""
    def __init__(self, values):
        self.values = np.array(values)


@pytest.fixture
def mock_shap_explanation():
    return MockSHAPExplanation
