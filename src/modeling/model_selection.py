"""Model selection: logistic regression baseline vs. Random Forest vs. XGBoost.

Protocol
--------
1. The shared, saved stratified 80/20 train/test split (src/modeling/splits.py, models/splits/).
2. Cross-validation on the same 5 saved folds of the 80% training set for every candidate
   (the same folds the hyperparameters were tuned on).
   The model with the highest mean CV ROC-AUC is selected. The test set plays no part in selection.
3. Every candidate is refit on the full training set and evaluated once on the 20% test set,
   to confirm that the CV estimates hold on unseen data.

Outputs
-------
- reports/model_selection_report.md     (human-readable report)
- reports/model_selection_results.json  (all numbers, machine-readable)
- models/logreg_baseline.joblib                  (fitted baseline pipeline incl. preprocessing)

Run:  uv run python -m src.modeling.model_selection
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:  # allow `python src/modeling/model_selection.py`
    sys.path.insert(0, str(BASE_DIR))

from src.modeling.preprocessing import build_preprocessor  # noqa: E402
from src.modeling.splits import N_FOLDS, RANDOM_STATE, TEST_SIZE, get_model_data  # noqa: E402

MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "reports"
CV_FOLDS = N_FOLDS
SELECTION_METRIC = "roc_auc"

# CV metric key -> display name
CV_SCORING = {
    "roc_auc": "ROC-AUC",
    "average_precision": "PR-AUC",
    "f1": "F1",
    "precision": "Precision",
    "recall": "Recall",
}


def _load_params(filename: str) -> dict:
    path = MODELS_DIR / filename
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def build_candidates(feature_cols: list, y_train: pd.Series) -> dict:
    """Return the candidate pipelines. Each pipeline includes its own preprocessing,
    so preprocessing is re-fit inside every CV fold (no leakage across folds)."""
    from xgboost import XGBClassifier

    rf_params = _load_params("rf_optuna_best_params.json") or {"n_estimators": 300, "max_depth": 8, "min_samples_split": 5}
    xgb_params = _load_params("xgb_optuna_best_params.json")
    # Class-imbalance weight computed from the training set of the saved split
    xgb_params["scale_pos_weight"] = float((y_train == 0).sum() / (y_train == 1).sum())

    return {
        "Logistic Regression (baseline)": Pipeline([
            ("preprocessor", build_preprocessor(feature_cols)),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", build_preprocessor(feature_cols)),
            ("model", RandomForestClassifier(**rf_params, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "XGBoost": Pipeline([
            ("preprocessor", build_preprocessor(feature_cols)),
            ("model", XGBClassifier(**xgb_params, eval_metric="logloss", random_state=RANDOM_STATE)),
        ]),
    }


def cross_validate_candidates(candidates: dict, X_train, y_train, cv=None, n_splits: int = CV_FOLDS) -> dict:
    """Cross-validate every candidate on the training set. Returns mean/std per metric for each candidate.

    cv: the saved folds from src.modeling.splits (used by run_model_selection). If omitted, fresh
    stratified folds are created (handy for tests on synthetic data).
    """
    if cv is None:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, pipeline in candidates.items():
        print(f"Cross-validating {name}...")
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=list(CV_SCORING))
        results[name] = {
            metric: {
                "mean": round(float(scores[f"test_{metric}"].mean()), 4),
                "std": round(float(scores[f"test_{metric}"].std()), 4),
                "folds": [round(float(v), 4) for v in scores[f"test_{metric}"]],
            }
            for metric in CV_SCORING
        }
    return results


def select_best(cv_results: dict, metric: str = SELECTION_METRIC) -> str:
    """Pick the candidate with the highest mean CV score on the selection metric."""
    return max(cv_results, key=lambda name: cv_results[name][metric]["mean"])


def evaluate_on_test(pipeline, X_test, y_test) -> dict:
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "average_precision": round(float(average_precision_score(y_test, y_prob)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
    }


def baseline_coefficients(pipeline: Pipeline, top_n: int = 10) -> pd.DataFrame:
    """Largest logistic-regression coefficients, as odds ratios (interpretable baseline)."""
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    names = [n.split("__", 1)[-1] for n in names]
    coefs = pipeline.named_steps["model"].coef_[0]
    df = pd.DataFrame({"feature": names, "coefficient": coefs, "odds_ratio": np.exp(coefs)})
    df = df.reindex(df["coefficient"].abs().sort_values(ascending=False).index).head(top_n)
    return df.round(3).reset_index(drop=True)


def write_report(path: Path, split_info: dict, cv_results: dict, test_results: dict, selected: str, coef_df: pd.DataFrame):
    sel = cv_results[selected][SELECTION_METRIC]
    baseline = "Logistic Regression (baseline)"
    base = cv_results[baseline][SELECTION_METRIC]
    gap = round(sel["mean"] - base["mean"], 4)

    lines = [
        "# Model Selection Report",
        "",
        "Logistic regression baseline vs. Random Forest vs. XGBoost, all evaluated with the same protocol.",
        "",
        "## Protocol",
        "",
        f"- Shared, saved stratified **80/20 train/test split** (`models/splits/`, random_state={RANDOM_STATE}): "
        f"{split_info['n_train']:,} training / {split_info['n_test']:,} test customers "
        f"(churn rate {split_info['train_churn_rate']:.1%} / {split_info['test_churn_rate']:.1%}).",
        f"- **{CV_FOLDS}-fold stratified cross-validation** on the training set, using the same saved folds "
        "for every model (and for hyperparameter tuning). "
        "Preprocessing is part of each pipeline, so it is re-fit inside every fold.",
        f"- **Selection rule:** highest mean CV {CV_SCORING[SELECTION_METRIC]}. The test set is not used for selection.",
        "- All candidates are then refit on the full training set and scored once on the test set (threshold 0.5).",
        "",
        "## 1. Cross-validation results (training set, mean ± std over folds)",
        "",
        "| Model | " + " | ".join(CV_SCORING.values()) + " |",
        "| :--- |" + " :---: |" * len(CV_SCORING),
    ]
    for name, res in cv_results.items():
        label = f"**{name}** (selected)" if name == selected else name
        cells = [f"{res[m]['mean']:.4f} ± {res[m]['std']:.4f}" for m in CV_SCORING]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines += [
        "",
        f"**Selected model: {selected}** (CV ROC-AUC {sel['mean']:.4f} ± {sel['std']:.4f}).",
        "",
    ]
    if selected != baseline:
        within = gap <= sel["std"]
        lines.append(
            f"The selected model beats the logistic regression baseline by {gap:.4f} ROC-AUC. "
            + ("This gap is within one standard deviation of the fold scores, so the improvement over the "
               "simpler, more interpretable baseline is small and may not be meaningful."
               if within else
               "This gap is larger than one standard deviation of the fold scores.")
        )
    else:
        lines.append("The logistic regression baseline performs best: the more complex models add no measurable value here.")

    lines += [
        "",
        "## 2. Held-out test set (20%, evaluated once after selection)",
        "",
        "| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | TP | FP | TN | FN |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, r in test_results.items():
        cm = r["confusion_matrix"]
        label = f"**{name}**" if name == selected else name
        lines.append(
            f"| {label} | {r['roc_auc']:.4f} | {r['average_precision']:.4f} | {r['f1']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['accuracy']:.4f} | {cm['tp']} | {cm['fp']} | {cm['tn']} | {cm['fn']} |"
        )

    lines += [
        "",
        "## 3. Baseline interpretation: largest logistic regression coefficients",
        "",
        "Odds ratio > 1 increases churn odds, < 1 decreases them (numeric features are standardized, "
        "so their odds ratios are per one standard deviation). Read signs with care for correlated features: "
        "TotalCharges is roughly tenure × MonthlyCharges, and MonthlyCharges is largely determined by the "
        "services a customer has, so these coefficients share effects and can take counter-intuitive signs.",
        "",
        "| Feature | Coefficient | Odds ratio |",
        "| :--- | :---: | :---: |",
    ]
    for _, row in coef_df.iterrows():
        lines.append(f"| {row['feature']} | {row['coefficient']:+.3f} | {row['odds_ratio']:.3f} |")

    lines += [
        "",
        "## Caveats",
        "",
        "- The Random Forest and XGBoost hyperparameters were tuned with Optuna on these same CV folds, so their "
        "CV scores carry a small optimistic bias from tuning; the logistic regression baseline is untuned. "
        "The test set was used by none of the tuning or selection steps, so the test scores are unbiased.",
        "- Precision, recall and F1 use a 0.5 threshold. ROC-AUC and PR-AUC are threshold-independent and are "
        "the better basis for comparing models.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_model_selection():
    data = get_model_data()
    X_train, X_test, y_train, y_test = data.X_train, data.X_test, data.y_train, data.y_test
    split_info = {
        "n_train": len(X_train),
        "n_test": len(X_test),
        "train_churn_rate": float(y_train.mean()),
        "test_churn_rate": float(y_test.mean()),
    }
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

    candidates = build_candidates(list(X_train.columns), y_train)
    cv_results = cross_validate_candidates(candidates, X_train, y_train, cv=data.cv_folds)
    selected = select_best(cv_results)
    print(f"\nSelected by {CV_FOLDS}-fold CV {CV_SCORING[SELECTION_METRIC]}: {selected}")

    test_results = {}
    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        test_results[name] = evaluate_on_test(pipeline, X_test, y_test)

    baseline_pipeline = candidates["Logistic Regression (baseline)"]
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(baseline_pipeline, MODELS_DIR / "logreg_baseline.joblib")
    coef_df = baseline_coefficients(baseline_pipeline)

    summary = pd.DataFrame({
        name: {
            "CV ROC-AUC": f"{cv_results[name]['roc_auc']['mean']:.4f} ± {cv_results[name]['roc_auc']['std']:.4f}",
            "CV PR-AUC": f"{cv_results[name]['average_precision']['mean']:.4f}",
            "Test ROC-AUC": f"{test_results[name]['roc_auc']:.4f}",
            "Test PR-AUC": f"{test_results[name]['average_precision']:.4f}",
        }
        for name in candidates
    }).T
    print("\n" + summary.to_string())

    results = {
        "protocol": {"test_size": TEST_SIZE, "cv_folds": CV_FOLDS, "random_state": RANDOM_STATE,
                     "selection_metric": SELECTION_METRIC, **split_info},
        "selected_model": selected,
        "cross_validation": cv_results,
        "test_set": test_results,
        "baseline_top_coefficients": coef_df.to_dict(orient="records"),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "model_selection_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(OUTPUT_DIR / "model_selection_report.md", split_info, cv_results, test_results, selected, coef_df)
    print(f"\nReport written to {OUTPUT_DIR / 'model_selection_report.md'}")
    return results


if __name__ == "__main__":
    run_model_selection()
