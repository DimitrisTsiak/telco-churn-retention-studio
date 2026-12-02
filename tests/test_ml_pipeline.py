import pytest
import pandas as pd
import numpy as np
import optuna

from src.modeling.preprocessing import build_preprocessor
from src.modeling.tune_rf import objective as rf_objective
from src.modeling.tune_xgb import objective as xgb_objective


@pytest.fixture
def sample_ml_data():
    """Generates synthetic dataset for ML pipeline and objective testing."""
    np.random.seed(42)
    n = 30
    df = pd.DataFrame({
        "tenure": np.random.randint(1, 72, size=n),
        "MonthlyCharges": np.random.uniform(20.0, 120.0, size=n),
        "TotalCharges": np.random.uniform(20.0, 5000.0, size=n),
        "gender": np.random.choice(["Male", "Female"], size=n),
        "Contract": np.random.choice(["Month-to-month", "One year", "Two year"], size=n),
        "InternetService": np.random.choice(["DSL", "Fiber optic", "No"], size=n)
    })
    y = pd.Series(np.random.choice([0, 1], size=n, p=[0.7, 0.3]))
    num_features = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_features = ["gender", "Contract", "InternetService"]
    return df, y, num_features, cat_features


def test_column_transformer_preprocessing(sample_ml_data):
    X, y, num_features, cat_features = sample_ml_data

    preprocessor = build_preprocessor(num_features, cat_features)

    X_processed = preprocessor.fit_transform(X)
    assert X_processed.shape[0] == len(X)
    assert not np.isnan(X_processed).any()
    # 3 numeric + encoded categorical columns
    cat_encoder = preprocessor.named_transformers_['cat']
    encoded_cat_names = cat_encoder.get_feature_names_out(cat_features)
    assert X_processed.shape[1] == len(num_features) + len(encoded_cat_names)


def test_rf_objective_execution(sample_ml_data):
    X, y, num_features, cat_features = sample_ml_data

    study = optuna.create_study(direction="maximize")
    trial = study.ask()

    score = rf_objective(trial, X, y, num_features, cat_features)
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0


def test_xgb_objective_execution(sample_ml_data):
    X, y, num_features, cat_features = sample_ml_data

    study = optuna.create_study(direction="maximize")
    trial = study.ask()

    score = xgb_objective(trial, X, y, num_features, cat_features, scale_pos_weight=2.0)
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0
