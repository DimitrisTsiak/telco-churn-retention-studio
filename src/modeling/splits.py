"""Single source of truth for the train/test split and the cross-validation folds.

Every fine-tuning, training and model-comparison script loads the same saved split, so all
models are tuned on the same 5 folds and evaluated on the same held-out test customers.

Saved artifacts (models/splits/):
- split_assignments.csv : one row per customer
      customerID | row_index | split ('train' / 'test') | cv_fold (0-4 for train rows, -1 for test rows)
- split_metadata.json   : seed, sizes, churn rates and a fingerprint of the dataset the split was made from

Create (or inspect) the split from the project root:
    uv run python -m src.modeling.splits             # create if missing, then print a summary
    uv run python -m src.modeling.splits --recreate  # overwrite with a fresh split (only if the dataset changed)
"""
import argparse
import datetime
import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
SPLITS_DIR = os.path.join(BASE_DIR, "models", "splits")

TEST_SIZE = 0.20
N_FOLDS = 5
RANDOM_STATE = 42
NUM_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]


@dataclass
class ModelData:
    """Train/test data and CV folds, all taken from the saved split."""
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    ids_train: pd.Series
    ids_test: pd.Series
    cv_folds: list          # [(train_positions, validation_positions), ...] relative to X_train; usable as cv=
    num_features: list
    cat_features: list


def load_dataset(path: str = None) -> pd.DataFrame:
    """Load the raw dataset and apply the cleaning shared by all models."""
    df = pd.read_csv(path or DATASET_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(" ", np.nan), errors="coerce").fillna(0)
    return df.reset_index(drop=True)


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """SHA-256 of customer IDs and labels (in row order). Ignores line endings and file formatting."""
    payload = "\n".join(df["customerID"].astype(str) + "," + df["Churn"].astype(str))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def create_splits(df: pd.DataFrame, test_size: float = TEST_SIZE, n_folds: int = N_FOLDS,
                  random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Stratified train/test split, then stratified K folds inside the training set."""
    df = df.reset_index(drop=True)
    y = (df["Churn"] == "Yes").astype(int).to_numpy()
    rows = np.arange(len(df), dtype=np.int64)  # explicit: numpy < 2 defaults to int32 on Windows

    train_rows, _ = train_test_split(rows, test_size=test_size, random_state=random_state, stratify=y)
    train_rows = np.sort(train_rows)

    assignments = pd.DataFrame({
        "customerID": df["customerID"].astype(str),
        "row_index": rows,
        "split": "test",
        "cv_fold": -1,
    })
    assignments.loc[train_rows, "split"] = "train"

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    for fold, (_, val_pos) in enumerate(skf.split(train_rows, y[train_rows])):
        assignments.loc[train_rows[val_pos], "cv_fold"] = fold
    return assignments


def _paths(splits_dir: str = None):
    splits_dir = splits_dir or SPLITS_DIR
    return (splits_dir,
            os.path.join(splits_dir, "split_assignments.csv"),
            os.path.join(splits_dir, "split_metadata.json"))


def save_splits(assignments: pd.DataFrame, df: pd.DataFrame, splits_dir: str = None,
                test_size: float = TEST_SIZE, n_folds: int = N_FOLDS, random_state: int = RANDOM_STATE) -> dict:
    splits_dir, assignments_path, metadata_path = _paths(splits_dir)
    os.makedirs(splits_dir, exist_ok=True)
    assignments.to_csv(assignments_path, index=False)

    churn = (df["Churn"] == "Yes").astype(int).to_numpy()
    is_train = (assignments["split"] == "train").to_numpy()
    metadata = {
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset_fingerprint": dataset_fingerprint(df),
        "test_size": test_size,
        "n_folds": n_folds,
        "random_state": random_state,
        "n_total": int(len(df)),
        "n_train": int(is_train.sum()),
        "n_test": int((~is_train).sum()),
        "train_churn_rate": round(float(churn[is_train].mean()), 4),
        "test_churn_rate": round(float(churn[~is_train].mean()), 4),
        "fold_sizes": {str(k): int((assignments["cv_fold"] == k).sum()) for k in range(n_folds)},
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata


def get_or_create_splits(dataset_path: str = None, splits_dir: str = None, recreate: bool = False) -> pd.DataFrame:
    """Load the saved split; create and save it if it does not exist yet.

    Raises if the dataset no longer matches the one the split was created from, instead of
    silently re-splitting (which would make results incomparable across models).
    """
    df = load_dataset(dataset_path)
    _, assignments_path, metadata_path = _paths(splits_dir)

    if recreate or not os.path.exists(assignments_path):
        assignments = create_splits(df)
        metadata = save_splits(assignments, df, splits_dir)
        print(f"Created split: {metadata['n_train']} train / {metadata['n_test']} test, "
              f"{metadata['n_folds']} CV folds -> {assignments_path}")
        return assignments

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    if metadata.get("dataset_fingerprint") != dataset_fingerprint(df):
        raise RuntimeError(
            "The dataset has changed since the saved split was created. Re-create it with "
            "`python -m src.modeling.splits --recreate`, then re-run fine-tuning and training for all models."
        )
    return pd.read_csv(assignments_path, dtype={"customerID": str})


def get_model_data(dataset_path: str = None, splits_dir: str = None) -> ModelData:
    """Return train/test features, labels, customer IDs and CV folds from the saved split."""
    df = load_dataset(dataset_path)
    assignments = get_or_create_splits(dataset_path, splits_dir)

    # Align assignments to the dataset by customerID (not by position)
    aligned = assignments.set_index("customerID").reindex(df["customerID"].astype(str))
    if aligned["split"].isna().any():
        raise RuntimeError("Some customers in the dataset are missing from the saved split. Re-create the split.")

    is_train = (aligned["split"] == "train").to_numpy()
    X = df.drop(columns=["customerID", "Churn"])
    y = (df["Churn"] == "Yes").astype(int)

    fold_ids = aligned["cv_fold"].to_numpy()[is_train]
    n_folds = int(fold_ids.max()) + 1
    cv_folds = [(np.where(fold_ids != k)[0], np.where(fold_ids == k)[0]) for k in range(n_folds)]

    num_features = [c for c in NUM_FEATURES if c in X.columns]
    cat_features = [c for c in X.columns if c not in num_features]

    return ModelData(
        X_train=X[is_train], X_test=X[~is_train],
        y_train=y[is_train], y_test=y[~is_train],
        ids_train=df.loc[is_train, "customerID"], ids_test=df.loc[~is_train, "customerID"],
        cv_folds=cv_folds, num_features=num_features, cat_features=cat_features,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create or inspect the shared train/test split and CV folds.")
    parser.add_argument("--recreate", action="store_true", help="Overwrite the saved split with a fresh one.")
    args = parser.parse_args()

    get_or_create_splits(recreate=args.recreate)
    with open(_paths()[2], "r", encoding="utf-8") as f:
        print(json.dumps(json.load(f), indent=2))
