# Model Comparison & Evaluation Suite

This directory contains the performance comparison reports and figures for the churn prediction models. The scripts that generate them live in `src/modeling/`.

## Files

- **`src/modeling/compare_models.py`**: Evaluation script that loads serialized models (`XGBoost Classifier` and `Random Forest Classifier`) and evaluates them against the holdout test set (`models/test_dataset_with_predictions.csv`).
- **`model_comparison_report.md`**: Full benchmark report with metrics table, confusion matrices, and business analysis.

- **`src/modeling/model_selection.py`**: Model selection with a **logistic regression baseline**, Random Forest and XGBoost under one protocol: the shared, saved stratified **80/20 train/test split** (`src/modeling/splits.py`), **5-fold cross-validation on the same saved folds** of the training set to pick the model (highest mean CV ROC-AUC), then a single evaluation of every candidate on the 20% test set. Writes `model_selection_report.md`, `model_selection_results.json` and saves the fitted baseline to `models/logreg_baseline.joblib`.

## Running Model Selection

```bash
uv run python -m src.modeling.model_selection
```

## Re-running the Comparison

Run the comparison script via `uv`:

```bash
uv run python -m src.modeling.compare_models
```
