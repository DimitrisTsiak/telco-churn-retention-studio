import json
import os

import numpy as np
import pandas as pd
import pytest

from src.modeling.splits import create_splits, get_model_data, get_or_create_splits


@pytest.fixture
def dataset_csv(tmp_path):
    """Small synthetic raw dataset (same columns/format as the Telco CSV) written to disk."""
    rng = np.random.default_rng(1)
    n = 200
    tenure = rng.integers(0, 72, size=n)
    monthly = rng.uniform(20.0, 120.0, size=n).round(2)
    total = (tenure * monthly).round(2).astype(str)
    total[:3] = " "  # blank TotalCharges anomaly, like the real data
    df = pd.DataFrame({
        "customerID": [f"{i:04d}-ABCDE" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], size=n),
        "tenure": tenure,
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], size=n),
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "Churn": np.where(rng.random(n) < 0.27, "Yes", "No"),
    })
    path = tmp_path / "telco.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_create_splits_sizes_folds_and_stratification(dataset_csv):
    df = pd.read_csv(dataset_csv)
    a = create_splits(df, test_size=0.2, n_folds=5, random_state=42)

    assert len(a) == len(df)
    assert (a["split"] == "test").sum() == 40
    assert set(a.loc[a["split"] == "test", "cv_fold"]) == {-1}
    assert set(a.loc[a["split"] == "train", "cv_fold"]) == {0, 1, 2, 3, 4}

    churn = (df["Churn"] == "Yes").to_numpy()
    overall = churn.mean()
    assert abs(churn[(a["split"] == "test").to_numpy()].mean() - overall) < 0.03
    for k in range(5):
        assert abs(churn[(a["cv_fold"] == k).to_numpy()].mean() - overall) < 0.05


def test_splits_are_saved_once_and_reloaded_identically(dataset_csv, tmp_path):
    splits_dir = str(tmp_path / "splits")
    first = get_or_create_splits(dataset_csv, splits_dir)
    assert os.path.exists(os.path.join(splits_dir, "split_assignments.csv"))
    with open(os.path.join(splits_dir, "split_metadata.json")) as f:
        meta = json.load(f)
    assert meta["n_train"] == 160 and meta["n_test"] == 40 and meta["n_folds"] == 5

    second = get_or_create_splits(dataset_csv, splits_dir)
    pd.testing.assert_frame_equal(first.reset_index(drop=True), second.reset_index(drop=True))


def test_changed_dataset_is_rejected(dataset_csv, tmp_path):
    splits_dir = str(tmp_path / "splits")
    get_or_create_splits(dataset_csv, splits_dir)

    df = pd.read_csv(dataset_csv)
    df.loc[0, "Churn"] = "No" if df.loc[0, "Churn"] == "Yes" else "Yes"
    df.to_csv(dataset_csv, index=False)

    with pytest.raises(RuntimeError, match="dataset has changed"):
        get_or_create_splits(dataset_csv, splits_dir)


def test_model_data_matches_saved_split(dataset_csv, tmp_path):
    splits_dir = str(tmp_path / "splits")
    data = get_model_data(dataset_csv, splits_dir)
    saved = pd.read_csv(os.path.join(splits_dir, "split_assignments.csv"), dtype={"customerID": str})

    assert set(data.ids_test) == set(saved.loc[saved["split"] == "test", "customerID"])
    assert set(data.ids_train) == set(saved.loc[saved["split"] == "train", "customerID"])
    assert set(data.ids_train).isdisjoint(data.ids_test)
    assert len(data.X_train) == len(data.y_train) == 160
    assert "customerID" not in data.X_train.columns and "Churn" not in data.X_train.columns
    assert data.X_train["TotalCharges"].dtype.kind == "f"

    # Folds: 5 disjoint validation sets that together cover the training set exactly once
    val_positions = np.concatenate([val for _, val in data.cv_folds])
    assert len(data.cv_folds) == 5
    assert sorted(val_positions) == list(range(len(data.X_train)))
    for train_pos, val_pos in data.cv_folds:
        assert set(train_pos).isdisjoint(val_pos)
        assert len(train_pos) + len(val_pos) == len(data.X_train)
        # Fold membership matches the saved cv_fold column
        fold_ids = saved.set_index("customerID").loc[data.ids_train.iloc[val_pos], "cv_fold"]
        assert fold_ids.nunique() == 1
