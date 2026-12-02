# Model Selection Report

Logistic regression baseline vs. Random Forest vs. XGBoost, all evaluated with the same protocol.

## Protocol

- Shared, saved stratified **80/20 train/test split** (`models/splits/`, random_state=42): 5,634 training / 1,409 test customers (churn rate 26.5% / 26.5%).
- **5-fold stratified cross-validation** on the training set, using the same saved folds for every model (and for hyperparameter tuning). Preprocessing is part of each pipeline, so it is re-fit inside every fold.
- **Selection rule:** highest mean CV ROC-AUC. The test set is not used for selection.
- All candidates are then refit on the full training set and scored once on the test set (threshold 0.5).

## 1. Cross-validation results (training set, mean ± std over folds)

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (baseline) | 0.8458 ± 0.0079 | 0.6596 ± 0.0171 | 0.6299 ± 0.0099 | 0.5190 ± 0.0102 | 0.8013 ± 0.0103 |
| Random Forest | 0.8483 ± 0.0087 | 0.6640 ± 0.0210 | 0.6336 ± 0.0150 | 0.5249 ± 0.0127 | 0.7993 ± 0.0203 |
| **XGBoost** (selected) | 0.8496 ± 0.0081 | 0.6717 ± 0.0207 | 0.6306 ± 0.0117 | 0.5213 ± 0.0119 | 0.7980 ± 0.0131 |

**Selected model: XGBoost** (CV ROC-AUC 0.8496 ± 0.0081).

The selected model beats the logistic regression baseline by 0.0038 ROC-AUC. This gap is within one standard deviation of the fold scores, so the improvement over the simpler, more interpretable baseline is small and may not be meaningful.

## 2. Held-out test set (20%, evaluated once after selection)

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | TP | FP | TN | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (baseline) | 0.8415 | 0.6329 | 0.6136 | 0.5043 | 0.7834 | 0.7381 | 293 | 288 | 747 | 81 |
| Random Forest | 0.8412 | 0.6489 | 0.6253 | 0.5156 | 0.7941 | 0.7473 | 297 | 279 | 756 | 77 |
| **XGBoost** | 0.8467 | 0.6633 | 0.6290 | 0.5163 | 0.8048 | 0.7480 | 301 | 282 | 753 | 73 |

## 3. Baseline interpretation: largest logistic regression coefficients

Odds ratio > 1 increases churn odds, < 1 decreases them (numeric features are standardized, so their odds ratios are per one standard deviation). Read signs with care for correlated features: TotalCharges is roughly tenure × MonthlyCharges, and MonthlyCharges is largely determined by the services a customer has, so these coefficients share effects and can take counter-intuitive signs.

| Feature | Coefficient | Odds ratio |
| :--- | :---: | :---: |
| tenure | -1.138 | 0.320 |
| Contract_Two year | -0.808 | 0.446 |
| InternetService_Fiber optic | +0.668 | 1.950 |
| MonthlyCharges | -0.663 | 0.515 |
| InternetService_DSL | -0.655 | 0.519 |
| Contract_Month-to-month | +0.621 | 1.862 |
| TotalCharges | +0.471 | 1.601 |
| PaperlessBilling_Yes | +0.336 | 1.399 |
| OnlineSecurity_No internet service | -0.309 | 0.734 |
| TechSupport_No internet service | -0.309 | 0.734 |

## Caveats

- The Random Forest and XGBoost hyperparameters were tuned with Optuna on these same CV folds, so their CV scores carry a small optimistic bias from tuning; the logistic regression baseline is untuned. The test set was used by none of the tuning or selection steps, so the test scores are unbiased.
- Precision, recall and F1 use a 0.5 threshold. ROC-AUC and PR-AUC are threshold-independent and are the better basis for comparing models.
