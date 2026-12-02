import os
import numpy as np
import pandas as pd
import pytest

import src.pipeline.lakehouse as lakehouse

SMALL_PARAMS = {"n_estimators": 20, "max_depth": 2, "learning_rate": 0.1}


def _make_silver(n=80, seed=0):
    """Synthetic Silver table with a churn signal (month-to-month customers churn more)."""
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n)
    churn = np.where(rng.random(n) < np.where(contract == "Month-to-month", 0.6, 0.1), "Yes", "No")
    churn[:5] = "Yes"
    churn[5:10] = "No"
    tenure = rng.integers(1, 72, size=n)
    monthly = rng.uniform(20.0, 120.0, size=n).round(2)

    def yes_no(size):
        return rng.choice(["Yes", "No"], size=size)

    return pd.DataFrame({
        "customerID": [f"{i:04d}-TEST" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], size=n),
        "SeniorCitizen": rng.integers(0, 2, size=n),
        "Partner": yes_no(n),
        "Dependents": yes_no(n),
        "tenure": tenure,
        "PhoneService": yes_no(n),
        "MultipleLines": yes_no(n),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], size=n),
        "OnlineSecurity": yes_no(n),
        "OnlineBackup": yes_no(n),
        "DeviceProtection": yes_no(n),
        "TechSupport": yes_no(n),
        "StreamingTV": yes_no(n),
        "StreamingMovies": yes_no(n),
        "Contract": contract,
        "PaperlessBilling": yes_no(n),
        "PaymentMethod": rng.choice(["Electronic check", "Mailed check"], size=n),
        "MonthlyCharges": monthly,
        "TotalCharges": (tenure * monthly).round(2),
        "Churn": churn.astype(object),
        "_ingested_at": "2026-11-17T12:00:00+00:00",
        "_source_batch": "batch_test",
    })


def _write_silver(df, dirs):
    path = os.path.join(dirs["silver"], "customers.parquet")
    df.to_parquet(path, index=False)
    return path


class _IdentityPreprocessor:
    def transform(self, X):
        return X


class _ConstantModel:
    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 0.3), np.full(len(X), 0.7)])


def test_gold_layer_excludes_churned_and_scores_out_of_fold(temp_lakehouse_dirs, monkeypatch):
    monkeypatch.setattr(lakehouse, "_load_champion_params", lambda: SMALL_PARAMS)

    def _deployed_model_must_not_be_used():
        raise AssertionError("Labeled customers must be scored out-of-fold, not by the deployed model")

    monkeypatch.setattr(lakehouse, "_load_deployed_model", _deployed_model_must_not_be_used)

    silver = _make_silver()
    result = lakehouse.build_gold_layer(_write_silver(silver, temp_lakehouse_dirs))
    gold = pd.read_parquet(result["fact_predictions_path"])

    active_ids = set(silver.loc[silver["Churn"] == "No", "customerID"])
    assert set(gold["customerID"]) == active_ids
    assert (gold["Churn"] != "Yes").all()
    assert result["churned_excluded"] == int((silver["Churn"] == "Yes").sum())
    assert (gold["ScoreSource"] == "out_of_fold_cv").all()
    assert gold["ChurnProbability"].between(0.0, 1.0).all()
    assert 0.0 <= result["oof_roc_auc"] <= 1.0

    cohorts = pd.read_parquet(result["agg_mart_path"])
    assert cohorts["total_customers"].sum() == len(active_ids)


def test_gold_layer_scores_unlabeled_customers_with_deployed_model(temp_lakehouse_dirs, monkeypatch):
    monkeypatch.setattr(lakehouse, "_load_champion_params", lambda: SMALL_PARAMS)
    monkeypatch.setattr(lakehouse, "_load_deployed_model", lambda: (_ConstantModel(), _IdentityPreprocessor()))

    silver = _make_silver()
    new_ids = list(silver["customerID"].iloc[-5:])
    silver.loc[silver.index[-5:], "Churn"] = None  # new batch, outcome not yet known

    result = lakehouse.build_gold_layer(_write_silver(silver, temp_lakehouse_dirs))
    gold = pd.read_parquet(result["fact_predictions_path"]).set_index("customerID")

    assert set(new_ids).issubset(gold.index)
    new_rows = gold.loc[new_ids]
    assert (new_rows["ScoreSource"] == "champion_model").all()
    assert (new_rows["ChurnProbability"] == 0.7).all()
    assert (new_rows["RiskTier"] == "High Risk").all()


def test_out_of_fold_scoring_requires_both_classes():
    silver = _make_silver()
    silver["Churn"] = "No"
    feature_cols = [c for c in silver.columns if c not in lakehouse.NON_FEATURE_COLS]
    with pytest.raises(ValueError, match="at least 2 churned"):
        lakehouse.score_out_of_fold(silver, feature_cols, SMALL_PARAMS)
