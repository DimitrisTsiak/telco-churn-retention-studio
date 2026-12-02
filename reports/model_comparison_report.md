# Model Comparison & Performance Report

This benchmark compares all serialized machine learning models available in the `models/` directory, evaluated on the held-out test set of the shared 80/20 split (`models/splits/`, 1409 customers).

## 1. Summary Metrics Comparison

| Model | ROC-AUC | Precision | Recall | F1 Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Classifier** | **0.8467** | 0.5163 | 0.8048 | 0.6290 | 0.7480 |
| **Random Forest Classifier** | **0.8412** | 0.5156 | 0.7941 | 0.6253 | 0.7473 |

## 2. Confusion Matrix & Classification Breakdown

### XGBoost Classifier
- **True Positives (Correctly identified churners):** 301
- **False Negatives (Missed churners):** 73
- **False Positives (False alarms):** 282
- **True Negatives (Correctly identified non-churners):** 753

```text
              precision    recall  f1-score   support

    No Churn       0.91      0.73      0.81      1035
       Churn       0.52      0.80      0.63       374

    accuracy                           0.75      1409
   macro avg       0.71      0.77      0.72      1409
weighted avg       0.81      0.75      0.76      1409
```

### Random Forest Classifier
- **True Positives (Correctly identified churners):** 297
- **False Negatives (Missed churners):** 77
- **False Positives (False alarms):** 279
- **True Negatives (Correctly identified non-churners):** 756

```text
              precision    recall  f1-score   support

    No Churn       0.91      0.73      0.81      1035
       Churn       0.52      0.79      0.63       374

    accuracy                           0.75      1409
   macro avg       0.71      0.76      0.72      1409
weighted avg       0.80      0.75      0.76      1409
```

## 3. Key Observations & Business Implications

- **ROC-AUC Champion**: XGBoost Classifier has the highest ROC-AUC (`0.8467`), i.e. the best overall ranking of churners above non-churners across all thresholds.
- **Recall Priority for Retention**: missing an at-risk customer means lost revenue, so recall matters. XGBoost Classifier has the highest recall (`80.48%`, catching 301 of 374 churners).
- **Precision vs Recall Trade-off**: XGBoost Classifier has the highest precision (`0.5163`), meaning the fewest unnecessary retention discounts.
