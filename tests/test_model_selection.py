import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.modeling.model_selection import (
    CV_SCORING,
    baseline_coefficients,
    build_candidates,
    build_preprocessor,
    cross_validate_candidates,
    evaluate_on_test,
    select_best,
)


@pytest.fixture
def synthetic_data():
    rng = np.random.default_rng(0)
    n = 200
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n)
    tenure = rng.integers(1, 72, size=n)
    monthly = rng.uniform(20.0, 120.0, size=n)
    X = pd.DataFrame({
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": tenure * monthly,
        "Contract": contract,
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], size=n),
    })
    y = pd.Series((rng.random(n) < np.where(contract == "Month-to-month", 0.6, 0.1)).astype(int))
    return X, y


def _baseline(feature_cols):
    return Pipeline([
        ("preprocessor", build_preprocessor(feature_cols)),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])


def test_build_candidates_includes_baseline_and_recomputes_class_weight(synthetic_data):
    X, y = synthetic_data
    candidates = build_candidates(list(X.columns), y)
    assert set(candidates) == {"Logistic Regression (baseline)", "Random Forest", "XGBoost"}
    expected_weight = float((y == 0).sum() / (y == 1).sum())
    assert candidates["XGBoost"].named_steps["model"].get_params()["scale_pos_weight"] == pytest.approx(expected_weight)


def test_cross_validation_reports_mean_std_and_five_folds(synthetic_data):
    X, y = synthetic_data
    results = cross_validate_candidates({"baseline": _baseline(list(X.columns))}, X, y, n_splits=5)
    for metric in CV_SCORING:
        assert len(results["baseline"][metric]["folds"]) == 5
        assert 0.0 <= results["baseline"][metric]["mean"] <= 1.0
        assert results["baseline"][metric]["std"] >= 0.0
    # The synthetic signal is strong enough for the baseline to beat random ranking
    assert results["baseline"]["roc_auc"]["mean"] > 0.6


def test_select_best_uses_highest_mean_cv_score():
    cv_results = {
        "A": {"roc_auc": {"mean": 0.80, "std": 0.01}},
        "B": {"roc_auc": {"mean": 0.85, "std": 0.02}},
        "C": {"roc_auc": {"mean": 0.83, "std": 0.01}},
    }
    assert select_best(cv_results) == "B"


def test_evaluate_and_coefficients(synthetic_data):
    X, y = synthetic_data
    pipeline = _baseline(list(X.columns)).fit(X, y)
    metrics = evaluate_on_test(pipeline, X, y)
    cm = metrics["confusion_matrix"]
    assert cm["tp"] + cm["fp"] + cm["tn"] + cm["fn"] == len(y)

    coefs = baseline_coefficients(pipeline, top_n=3)
    assert len(coefs) == 3
    assert list(coefs.columns) == ["feature", "coefficient", "odds_ratio"]
    # Sorted by absolute coefficient size
    assert coefs["coefficient"].abs().is_monotonic_decreasing
