import optuna
import os
import json
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.modeling.preprocessing import build_preprocessor
from src.modeling.splits import get_model_data


def objective(trial, X_train, y_train, num_features, cat_features, cv=5):
    n_estimators = trial.suggest_int("n_estimators", 10, 500)
    max_depth = trial.suggest_int("max_depth", 3, 15)
    min_samples_split = trial.suggest_int("min_samples_split", 2, 10)

    preprocessor = build_preprocessor(num_features, cat_features)
    pipe = Pipeline([('preprocessor', preprocessor), ('rf', RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        class_weight = 'balanced',
        random_state=42
    ))])


    scores = cross_val_score(pipe, X_train, y_train, scoring="roc_auc", n_jobs=-1, cv=cv)
    mean_score = scores.mean()
    return mean_score


def load_data():
    """Training data and CV folds from the shared, saved 80/20 split (see src/modeling/splits.py)."""
    print("Loading dataset and saved split...")
    data = get_model_data()
    print(f"Train set: {data.X_train.shape[0]} samples, {len(data.cv_folds)} saved CV folds.")
    return data.X_train, data.y_train, data.num_features, data.cat_features, data.cv_folds


if __name__ == "__main__":
    X_train, y_train, num_features, cat_features, cv_folds = load_data()
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(
        lambda trial: objective(trial, X_train, y_train, num_features, cat_features, cv=cv_folds),
        n_trials=100
    )

    models_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    with open(os.path.join(models_dir, "rf_optuna_best_params.json"), "w") as fp:
        json.dump(study.best_params, fp)


