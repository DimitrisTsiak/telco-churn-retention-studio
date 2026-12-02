import os
import pandas as pd
import numpy as np
import joblib
import json
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.modeling.preprocessing import build_preprocessor
from src.modeling.splits import get_model_data

DEFAULT_CHAMPION_PARAMS = {
    "n_estimators": 310,
    "max_depth": 3,
    "learning_rate": 0.0243,
    "subsample": 0.654,
    "colsample_bytree": 0.909,
    "min_child_weight": 5,
    "scale_pos_weight": 2.78
}


def train_xgboost_model():
    print("Loading dataset and saved 80/20 split (see src/modeling/splits.py)...")
    data = get_model_data()
    X_train, X_test, y_train, y_test = data.X_train, data.X_test, data.y_train, data.y_test
    num_features, cat_features = data.num_features, data.cat_features

    print(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    preprocessor = build_preprocessor(num_features, cat_features)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Feature names
    cat_encoder = preprocessor.named_transformers_['cat']
    encoded_cat_names = cat_encoder.get_feature_names_out(cat_features)
    all_feature_names = num_features + list(encoded_cat_names)

    # Load Optuna best parameters
    optuna_params_path = os.path.join(BASE_DIR, "models", "xgb_optuna_best_params.json")
    if os.path.exists(optuna_params_path):
        print(f"Loading parameters from {optuna_params_path}:")
        with open(optuna_params_path, "r") as f:
            params = json.load(f)
    else:
        print("Optuna parameters not found, using tuned defaults:")
        scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
        params = DEFAULT_CHAMPION_PARAMS.copy()
        params["scale_pos_weight"] = scale_pos_weight

    print(json.dumps(params, indent=2))

    # Initialize and fit XGBClassifier
    model = XGBClassifier(
        **params,
        eval_metric='logloss',
        random_state=42
    )
    print("Training XGBoost Classifier...")
    model.fit(X_train_processed, y_train)

    # Predict on test set
    y_pred = model.predict(X_test_processed)
    y_prob = model.predict_proba(X_test_processed)[:, 1]

    # Evaluation
    print("\n" + "="*50)
    print("XGBOOST MODEL EVALUATION ON 20% TEST SET")
    print("="*50)
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))
    auc = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC Score: {auc:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save artifacts
    models_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(models_dir, "xgboost_churn_model.joblib")
    preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")
    feature_names_path = os.path.join(models_dir, "feature_names.joblib")
    test_data_path = os.path.join(models_dir, "test_dataset_with_predictions.csv")
    train_transformed_path = os.path.join(models_dir, "train_dataset_transformed.csv")
    test_transformed_path = os.path.join(models_dir, "test_dataset_transformed.csv")

    joblib.dump(model, model_path)
    joblib.dump(preprocessor, preprocessor_path)
    joblib.dump(all_feature_names, feature_names_path)

    # Save transformed train and test datasets used to train/evaluate the models
    train_transformed_df = pd.DataFrame(X_train_processed, columns=all_feature_names)
    train_transformed_df.insert(0, "customerID", data.ids_train.values)
    train_transformed_df["Churn"] = y_train.values
    train_transformed_df.to_csv(train_transformed_path, index=False)

    test_transformed_df = pd.DataFrame(X_test_processed, columns=all_feature_names)
    test_transformed_df.insert(0, "customerID", data.ids_test.values)
    test_transformed_df["Churn"] = y_test.values
    test_transformed_df.to_csv(test_transformed_path, index=False)

    # Save test dataset with XGBoost predictions & probabilities
    test_df = X_test.copy()
    test_df['customerID'] = data.ids_test
    test_df['GroundTruth'] = y_test
    test_df['Predicted'] = y_pred
    test_df['ChurnProbability'] = y_prob
    test_df['ClassificationResult'] = np.where(
        (y_test == 1) & (y_pred == 1), 'True Positive',
        np.where((y_test == 0) & (y_pred == 0), 'True Negative',
        np.where((y_test == 0) & (y_pred == 1), 'False Positive', 'False Negative'))
    )
    test_df.to_csv(test_data_path, index=False)

    print(f"\nArtifacts saved successfully:")
    print(f"- Model: {model_path}")
    print(f"- Preprocessor: {preprocessor_path}")
    print(f"- Feature Names: {feature_names_path}")
    print(f"- Test Dataset: {test_data_path}")
    print(f"- Transformed Train Dataset: {train_transformed_path}")
    print(f"- Transformed Test Dataset: {test_transformed_path}")


if __name__ == "__main__":
    train_xgboost_model()
