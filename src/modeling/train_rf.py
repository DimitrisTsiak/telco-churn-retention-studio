import os
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix


import sys

# Allow running both as `python -m src.modeling.<script>` and as `python src/modeling/<script>.py`
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.modeling.preprocessing import build_preprocessor
from src.modeling.splits import get_model_data


def train_churn_model():
    print("Loading dataset and saved 80/20 split (see src/modeling/splits.py)...")
    data = get_model_data()
    X_train, X_test, y_train, y_test = data.X_train, data.X_test, data.y_train, data.y_test
    num_features, cat_features = data.num_features, data.cat_features
    
    print(f"Train set size: {X_train.shape[0]} | Test set size: {X_test.shape[0]}")
    
    preprocessor = build_preprocessor(num_features, cat_features)
    
    # Fit preprocessor on training set and transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Extract feature names after one-hot encoding
    cat_encoder = preprocessor.named_transformers_['cat']
    encoded_cat_names = cat_encoder.get_feature_names_out(cat_features)
    all_feature_names = num_features + list(encoded_cat_names)
    
    # Train Random Forest Classifier
    print("Training Random Forest Classifier...")
    optuna_params_path = os.path.join(BASE_DIR, 
                                      "models",
                                      "rf_optuna_best_params.json")
    if os.path.exists(optuna_params_path):
        print("Loading parameters from models/rf_optuna_best_params.json:")
        with open(optuna_params_path, "r") as f:
            params = json.load(f)

        model = RandomForestClassifier(
            **params,
            class_weight='balanced',
            random_state=42
        )
    else:
        print("rf_optuna_best_params.json not found, using default parameters:")

        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_split=5,
            class_weight='balanced',
            random_state=42
        )
    model.fit(X_train_processed, y_train)
    
    # Make predictions on the test dataset
    y_pred = model.predict(X_test_processed)
    y_prob = model.predict_proba(X_test_processed)[:, 1]
    
    # Evaluation
    print("\n" + "="*50)
    print("MODEL EVALUATION ON 20% TEST SET")
    print("="*50)
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save artifacts
    models_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, "rf_churn_model.joblib")
    preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")
    
    joblib.dump(model, model_path)
    joblib.dump(preprocessor, preprocessor_path)
    
    # Save processed test dataset with ground truth & predictions for evaluation and explainability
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
    
    test_data_path = os.path.join(models_dir, "test_dataset_with_predictions.csv")
    test_df.to_csv(test_data_path, index=False)

    # Save transformed train and test datasets used to train/evaluate the models
    train_transformed_path = os.path.join(models_dir, "train_dataset_transformed.csv")
    test_transformed_path = os.path.join(models_dir, "test_dataset_transformed.csv")

    train_transformed_df = pd.DataFrame(X_train_processed, columns=all_feature_names)
    train_transformed_df.insert(0, "customerID", data.ids_train.values)
    train_transformed_df["Churn"] = y_train.values
    train_transformed_df.to_csv(train_transformed_path, index=False)

    test_transformed_df = pd.DataFrame(X_test_processed, columns=all_feature_names)
    test_transformed_df.insert(0, "customerID", data.ids_test.values)
    test_transformed_df["Churn"] = y_test.values
    test_transformed_df.to_csv(test_transformed_path, index=False)
    
    # Save feature names list
    joblib.dump(all_feature_names, os.path.join(models_dir, "feature_names.joblib"))
    
    print(f"\nArtifacts saved successfully:")
    print(f"- Model: {model_path}")
    print(f"- Preprocessor: {preprocessor_path}")
    print(f"- Test Dataset: {test_data_path}")
    print(f"- Transformed Train Dataset: {train_transformed_path}")
    print(f"- Transformed Test Dataset: {test_transformed_path}")

if __name__ == "__main__":
    train_churn_model()
