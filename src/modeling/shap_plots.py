import os
import joblib
import shap
import xgboost as xgb
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "reports", "figures", "explainability")
os.makedirs(PLOTS_DIR, exist_ok=True)

# Load artifacts
model = joblib.load(os.path.join(MODELS_DIR, "xgboost_churn_model.joblib"))
preprocessor = joblib.load(os.path.join(MODELS_DIR, "preprocessor.joblib"))
feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.joblib"))
test_df = pd.read_csv(os.path.join(MODELS_DIR, "test_dataset_with_predictions.csv"))

X_test_raw = test_df.drop(columns=['customerID', 'GroundTruth', 'Predicted', 'ChurnProbability', 'ClassificationResult'])
X_test_proc = preprocessor.transform(X_test_raw)

# Native TreeSHAP computation via XGBoost engine
dtest = xgb.DMatrix(X_test_proc, feature_names=feature_names)
contribs = model.get_booster().predict(dtest, pred_contribs=True)
shap_values = contribs[:, :-1]
base_values = contribs[:, -1]

shap_explanation = shap.Explanation(
    values=shap_values,
    base_values=base_values,
    data=X_test_proc,
    feature_names=feature_names
)

# Global Summary Plot
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test_proc, feature_names=feature_names, show=False)
plt.title("XGBoost Global Feature Importance (SHAP Summary)", fontsize=12, fontweight='bold', pad=15)
plt.tight_layout()
global_plot_path = os.path.join(PLOTS_DIR, "xgb_global_shap_summary.png")
plt.savefig(global_plot_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved global SHAP summary plot: {global_plot_path}")

# Local Waterfall Plot for a high risk sample
high_risk_idx = test_df[test_df['ChurnProbability'] > 0.70].index[0]
cust_id = test_df.loc[high_risk_idx, 'customerID']

fig, ax = plt.subplots(figsize=(8, 5))
shap.plots.waterfall(shap_explanation[high_risk_idx], max_display=8, show=False)
plt.title(f"XGBoost Local SHAP Waterfall - Account {cust_id}", fontsize=11, fontweight='bold')
plt.tight_layout()
local_plot_path = os.path.join(PLOTS_DIR, f"xgb_sample_{cust_id}_waterfall.png")
plt.savefig(local_plot_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved local SHAP waterfall plot: {local_plot_path}")
