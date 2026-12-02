import optuna
import os
import json
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.modeling.preprocessing import build_preprocessor
from src.modeling.splits import get_model_data


def objective(trial, X_train, y_train, num_features, cat_features, scale_pos_weight, cv=5):
    n_estimators = trial.suggest_int("n_estimators", 50, 400)
    max_depth = trial.suggest_int("max_depth", 3, 9)
    learning_rate = trial.suggest_float("learning_rate", 0.01, 0.2, log=True)
    subsample = trial.suggest_float("subsample", 0.6, 1.0)
    colsample_bytree = trial.suggest_float("colsample_bytree", 0.6, 1.0)
    min_child_weight = trial.suggest_int("min_child_weight", 1, 8)

    preprocessor = build_preprocessor(num_features, cat_features)

    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('xgb', XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            scale_pos_weight=scale_pos_weight,
            eval_metric='logloss',
            random_state=42,
            n_jobs=1
        ))
    ])

    # cv: the saved CV folds (shared by all models); an int is accepted for quick tests
    scores = cross_val_score(pipe, X_train, y_train, scoring="roc_auc", n_jobs=-1, cv=cv)
    return scores.mean()


def load_data():
    """Training data and CV folds from the shared, saved 80/20 split (see src/modeling/splits.py)."""
    print("Loading dataset and saved split...")
    data = get_model_data()
    scale_pos_weight = float((data.y_train == 0).sum() / (data.y_train == 1).sum())
    print(f"Train set: {data.X_train.shape[0]} samples, {len(data.cv_folds)} saved CV folds. "
          f"Churn ratio weight (scale_pos_weight): {scale_pos_weight:.2f}")
    return data.X_train, data.y_train, data.num_features, data.cat_features, scale_pos_weight, data.cv_folds


if __name__ == "__main__":
    X_train, y_train, num_features, cat_features, scale_pos_weight, cv_folds = load_data()

    optuna.logging.set_verbosity(optuna.logging.INFO)
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))

    study.optimize(
        lambda trial: objective(trial, X_train, y_train, num_features, cat_features, scale_pos_weight, cv=cv_folds),
        n_trials=100
    )

    print("\n" + "="*50)
    print("OPTUNA OPTIMIZATION COMPLETED")
    print(f"Best ROC-AUC: {study.best_value:.4f}")
    print("Best Parameters:")
    print(json.dumps(study.best_params, indent=2))
    print("="*50)

    models_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)
    out_path = os.path.join(models_dir, "xgb_optuna_best_params.json")

    # Save optimal parameters with scale_pos_weight
    best_params = study.best_params.copy()
    best_params["scale_pos_weight"] = scale_pos_weight

    with open(out_path, "w") as fp:
        json.dump(best_params, fp, indent=2)

    print(f"Saved best parameters to {out_path}")
