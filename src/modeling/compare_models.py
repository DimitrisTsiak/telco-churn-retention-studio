from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "reports"


def load_model_safely(model_name: str, filename: str):
    """Load model from local models folder, with fallback to Hugging Face Hub if available."""
    local_path = MODELS_DIR / filename
    if local_path.exists():
        return joblib.load(local_path)

    # Hugging Face fallback for XGBoost artifacts
    try:
        from huggingface_hub import hf_hub_download
        downloaded = hf_hub_download(repo_id="DimitrisT/telco-churn-xgboost", filename=filename)
        return joblib.load(downloaded)
    except Exception as exc:
        raise FileNotFoundError(f"Could not load {model_name} from {local_path} or Hugging Face: {exc}")


def run_model_comparison():
    print("=" * 70)
    print("TELCO CHURN MODEL COMPARISON & BENCHMARKING")
    print("=" * 70)

    # Load Preprocessor & Test Dataset
    preprocessor_path = MODELS_DIR / "preprocessor.joblib"
    test_data_path = MODELS_DIR / "test_dataset_with_predictions.csv"

    if not preprocessor_path.exists():
        from huggingface_hub import hf_hub_download
        preprocessor_path = hf_hub_download(repo_id="DimitrisT/telco-churn-xgboost", filename="preprocessor.joblib")

    preprocessor = joblib.load(preprocessor_path)
    test_df = pd.read_csv(test_data_path)

    y_test = test_df["GroundTruth"].values
    non_feature_cols = ["customerID", "GroundTruth", "Predicted", "ChurnProbability", "ClassificationResult"]
    X_test_raw = test_df.drop(columns=[col for col in non_feature_cols if col in test_df.columns])
    X_test_proc = preprocessor.transform(X_test_raw)

    print(f"Loaded test dataset: {len(test_df)} samples, {X_test_proc.shape[1]} processed features.")
    print(f"Ground Truth Distribution: {np.bincount(y_test)} (0: No Churn, 1: Churn)\n")

    # Discover and Load Available Models
    available_models = {}

    model_registry = [
        ("XGBoost Classifier", "xgboost_churn_model.joblib"),
        ("Random Forest Classifier", "rf_churn_model.joblib")
    ]

    for model_name, filename in model_registry:
        try:
            model = load_model_safely(model_name, filename)
            available_models[model_name] = model
            print(f"Loaded: {model_name} ({filename})")
        except Exception as e:
            print(f"Skipping {model_name}: {e}")

    if not available_models:
        raise RuntimeError("No models found in models directory.")

    # Compute Evaluation Metrics
    metrics_list = []
    reports = {}

    for name, model in available_models.items():
        y_pred = model.predict(X_test_proc)
        y_prob = model.predict_proba(X_test_proc)[:, 1]

        auc = roc_auc_score(y_test, y_prob)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        metrics_list.append({
            "Model": name,
            "ROC-AUC": round(auc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1 Score": round(f1, 4),
            "Accuracy": round(acc, 4),
            "True Positive": int(tp),
            "False Positive": int(fp),
            "True Negative": int(tn),
            "False Negative": int(fn)
        })

        reports[name] = classification_report(y_test, y_pred, target_names=["No Churn", "Churn"])

    # Display Results
    metrics_df = pd.DataFrame(metrics_list)
    print("\n" + "=" * 70)
    print(f"MODEL PERFORMANCE SUMMARY (HELD-OUT TEST SET, {len(test_df)} CUSTOMERS)")
    print("=" * 70)
    print(metrics_df[["Model", "ROC-AUC", "Precision", "Recall", "F1 Score", "Accuracy"]].to_string(index=False))

    # Generate Markdown Report
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_md_path = OUTPUT_DIR / "model_comparison_report.md"
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("# Model Comparison & Performance Report\n\n")
        f.write(f"This benchmark compares all serialized machine learning models available in the `models/` directory, evaluated on the held-out test set of the shared 80/20 split (`models/splits/`, {len(test_df)} customers).\n\n")

        f.write("## 1. Summary Metrics Comparison\n\n")
        f.write("| Model | ROC-AUC | Precision | Recall | F1 Score | Accuracy |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        for row in metrics_list:
            f.write(f"| **{row['Model']}** | **{row['ROC-AUC']:.4f}** | {row['Precision']:.4f} | {row['Recall']:.4f} | {row['F1 Score']:.4f} | {row['Accuracy']:.4f} |\n")

        f.write("\n## 2. Confusion Matrix & Classification Breakdown\n\n")
        for row in metrics_list:
            name = row["Model"]
            f.write(f"### {name}\n")
            f.write(f"- **True Positives (Correctly identified churners):** {row['True Positive']}\n")
            f.write(f"- **False Negatives (Missed churners):** {row['False Negative']}\n")
            f.write(f"- **False Positives (False alarms):** {row['False Positive']}\n")
            f.write(f"- **True Negatives (Correctly identified non-churners):** {row['True Negative']}\n\n")
            f.write("```text\n")
            f.write(reports[name])
            f.write("```\n\n")

        f.write("## 3. Key Observations & Business Implications\n\n")
        best_auc = max(metrics_list, key=lambda r: r["ROC-AUC"])
        best_recall = max(metrics_list, key=lambda r: r["Recall"])
        best_precision = max(metrics_list, key=lambda r: r["Precision"])
        f.write(f"- **ROC-AUC Champion**: {best_auc['Model']} has the highest ROC-AUC (`{best_auc['ROC-AUC']:.4f}`), i.e. the best overall ranking of churners above non-churners across all thresholds.\n")
        f.write(f"- **Recall Priority for Retention**: missing an at-risk customer means lost revenue, so recall matters. {best_recall['Model']} has the highest recall (`{best_recall['Recall']:.2%}`, catching {best_recall['True Positive']} of {best_recall['True Positive'] + best_recall['False Negative']} churners).\n")
        f.write(f"- **Precision vs Recall Trade-off**: {best_precision['Model']} has the highest precision (`{best_precision['Precision']:.4f}`), meaning the fewest unnecessary retention discounts.\n")

    print(f"\nReport generated successfully: {report_md_path}")
    return metrics_df


if __name__ == "__main__":
    run_model_comparison()
