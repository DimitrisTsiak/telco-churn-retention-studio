import os
import pandas as pd
import numpy as np
import joblib
import shap
import xgboost as xgb
import matplotlib.pyplot as plt
import streamlit as st
import altair as alt

from huggingface_hub import hf_hub_download
from dotenv import load_dotenv
from pathlib import Path

# Import modules from src
from src.retention.generator import RetentionOfferGenerator
from src.retention.db import init_db, log_campaign, get_customer_campaign_history
from src.pipeline.data_contracts import validate_silver_feed
from src.pipeline.lakehouse import (
    ingest_to_bronze,
    build_silver_layer,
    build_gold_layer,
    query_lakehouse,
    get_lakehouse_metrics,
    ensure_lakehouse_dirs,
    get_lineage_history,
    list_bronze_files
)

# Page Configuration
st.set_page_config(
    page_title="Customer Churn & Retention Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment variables & initialize
load_dotenv()
init_db()
ensure_lakehouse_dirs()

# Minimal CSS styling
st.markdown("""
<style>
    .main-header { font-size: 1.8rem; font-weight: 700; color: #1E3A8A; margin-bottom: 0.8rem; }
    .risk-high { background-color: #FEE2E2; color: #991B1B; font-weight: 600; border-radius: 4px; padding: 2px 6px; }
    .risk-low { background-color: #D1FAE5; color: #065F46; font-weight: 600; border-radius: 4px; padding: 2px 6px; }
</style>
""", unsafe_allow_html=True)


# Cache data loaders
@st.cache_data
def load_raw_dataset():
    csv_path = Path(__file__).resolve().parent / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    return pd.read_csv(csv_path)


@st.cache_data
def get_cached_silver_validation_report(df: pd.DataFrame):
    return validate_silver_feed(df)


@st.cache_data
def get_or_build_gold_layer_cached():
    gold_fact = os.path.join("data", "gold", "fact_churn_predictions.parquet")
    silver_path = os.path.join("data", "silver", "customers.parquet")

    if not os.path.exists(silver_path):
        build_silver_layer()

    if not os.path.exists(gold_fact):
        return build_gold_layer()

    df_gold = pd.read_parquet(gold_fact)

    if "ScoreSource" not in df_gold.columns:
        return build_gold_layer()

    return {
        "total_scored": len(df_gold),
        "high_risk_count": int((df_gold["RiskTier"] == "High Risk").sum()),
        "revenue_at_risk": round(df_gold.loc[df_gold["PredictedChurn"] == "Yes", "MonthlyCharges"].sum(), 2)
    }


HF_REPO_ID = "DimitrisT/telco-churn-xgboost"


def load_artifact(filename: str, local_dir: Path):
    """Load model artifact from Hugging Face Hub  with fallback to local directory or on-demand training."""
    try:
        downloaded = hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
        return joblib.load(downloaded)
    except Exception:
        local_path = local_dir / filename
        if local_path.exists():
            return joblib.load(local_path)
        
    
        try:
            from src.modeling.train_xgb import train_xgboost_model
            train_xgboost_model()
            if local_path.exists():
                return joblib.load(local_path)
        except Exception:
            pass

        raise FileNotFoundError(
            f"Artifact '{filename}' could not be fetched from Hugging Face ({HF_REPO_ID}) "
            f"nor found locally at {local_path}."
        )


def load_test_dataset(local_dir: Path, model, preprocessor) -> pd.DataFrame:
    """Load test dataset with predictions: Hugging Face Hub (priority 1) -> local file (priority 2) -> dynamic model scoring (fallback)."""

    local_path = local_dir / "test_dataset_with_predictions.csv"
    if local_path.exists():
        return pd.read_csv(local_path)

    from src.modeling.splits import get_model_data
    data = get_model_data()
    X_test_raw = data.X_test.copy()
    X_test_proc = preprocessor.transform(X_test_raw)
    y_prob = model.predict_proba(X_test_proc)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)

    test_df = X_test_raw.copy()
    test_df["customerID"] = data.ids_test.values
    test_df["GroundTruth"] = data.y_test.values
    test_df["Predicted"] = y_pred
    test_df["ChurnProbability"] = np.round(y_prob, 4)
    test_df["ClassificationResult"] = np.where(
        (data.y_test.values == 1) & (y_pred == 1), "True Positive",
        np.where((data.y_test.values == 0) & (y_pred == 0), "True Negative",
        np.where((data.y_test.values == 0) & (y_pred == 1), "False Positive", "False Negative"))
    )
    return test_df.reset_index(drop=True)


# Load machine learning artifacts for the operational studio
@st.cache_resource
def load_ml_artifacts():
    BASE_DIR = Path(__file__).resolve().parent
    MODEL_DIR = BASE_DIR / "models"

    # Load preprocessor, feature names, and model (Hugging Face Hub with local fallback)
    preprocessor = load_artifact("preprocessor.joblib", MODEL_DIR)
    feature_names = load_artifact("feature_names.joblib", MODEL_DIR)
    model = load_artifact("xgboost_churn_model.joblib", MODEL_DIR)

    # Load test dataset with predictions (HF priority -> local file -> dynamic model scoring)
    test_df = load_test_dataset(MODEL_DIR, model, preprocessor)
    
    non_feature_cols = ['customerID', 'GroundTruth', 'Predicted', 'ChurnProbability', 'ClassificationResult']
    X_test_raw = test_df.drop(columns=[c for c in non_feature_cols if c in test_df.columns])
    X_test_proc = preprocessor.transform(X_test_raw)
    
    dtest = xgb.DMatrix(X_test_proc, feature_names=feature_names)
    contribs = model.get_booster().predict(dtest, pred_contribs=True)
    shap_churn = shap.Explanation(
        values=contribs[:, :-1],
        base_values=contribs[:, -1],
        data=X_test_proc,
        feature_names=feature_names
    )
    test_df['ChurnProbability'] = model.predict_proba(X_test_proc)[:, 1]
    
    return model, preprocessor, feature_names, test_df, shap_churn


raw_df = load_raw_dataset()
if not list_bronze_files():
    ingest_to_bronze(raw_df)
generator = RetentionOfferGenerator()

# Sidebar: Pipeline Architecture & Contribution Overview
st.sidebar.title("Pipeline Architecture")
st.sidebar.markdown("""
1. **Bronze (Ingestion)**  
   *Raw batches stored as-is, append-only.*

2. **Silver (Cleaning & Quality)**  
   *Combines all batches, removes duplicates, casts types and checks the data contract.*

3. **Gold (Analytics)**  
   *Scores active customers and estimates monthly revenue at risk.*

4. **Retention Studio**  
   *Explains a customer's risk (SHAP) and drafts a retention offer (Gemini).*

---
**Built with:** DuckDB | Parquet | XGBoost | SHAP | Gemini
""")

# Main Header
st.markdown('<div class="main-header">Customer Churn & Retention Platform</div>', unsafe_allow_html=True)

# Navigation Tabs
tab_bronze, tab_silver, tab_gold, tab_retention = st.tabs([
    "1. Data Ingestion (Bronze)",
    "2. Data Processing & SQL (Silver)",
    "3. Risk Analytics (Gold)",
    "4. Retention Studio"
])


# -------------------------------------------------------------
# TAB: BRONZE LAYER
# -------------------------------------------------------------

with tab_bronze:
    st.subheader("Data Ingestion")
    st.caption(
        "Writes the raw customer file to a new Bronze batch (Parquet, partitioned by ingestion date) "
        "with `_ingested_at` and `_source_batch` columns. Data is stored as-is; it is cleaned and "
        "validated when the Silver layer is built."
    )

    # Summary metrics
    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Total Records", f"{len(raw_df):,}")

    with c2:
        st.metric("Features", len(raw_df.columns))

    with c3:
        st.metric("Bronze Batches", f"{len(list_bronze_files()):,}")

    st.dataframe(raw_df.head(6), width='stretch')

    st.divider()

    # Ingest directly without blocking validation
    if st.button("Ingest Batch to Bronze Partition", type="primary"):
        try:
            target_path = ingest_to_bronze(raw_df)
            st.success("Batch successfully written to Bronze partition.")
            st.code(target_path)
        except Exception as exc:
            st.error(f"Bronze ingestion failed: {exc}")

# -------------------------------------------------------------
# TAB: SILVER LAYER & SQL
# -------------------------------------------------------------
with tab_silver:
    st.subheader("Silver Layer: Cleaning, Quality Checks & SQL")
    st.caption(
        "Combines all Bronze batches and keeps the latest record per customer, casts types, turns blank "
        "TotalCharges into 0 and validates the result against the Silver Pandera contract."
    )

    silver_path = os.path.join("data", "silver", "customers.parquet")
    if not os.path.exists(silver_path):
        build_silver_layer()

    # Load Silver table and run validation
    silver_df = pd.read_parquet(silver_path)
    silver_validation = get_cached_silver_validation_report(silver_df)

    metrics = get_lakehouse_metrics()
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Silver Records", f"{len(silver_df):,}")
    with m2:
        st.metric("Optimized Size", f"{metrics['silver_size_kb']} KB")
    with m3:
        st.metric("Storage Saved", f"-{metrics['compression_pct']}%")
    with m4:
        status_label = "PASSED" if silver_validation["is_valid"] else "FAILED"
        st.metric("Contract Validation", status_label)

    # Rebuild & Validate Silver Layer button
    col_btn, _ = st.columns([1.5, 3.5])
    with col_btn:
        if st.button("Rebuild & Validate Silver Layer", type="secondary"):
            with st.spinner("Transforming Bronze to Silver and verifying data contracts..."):
                try:
                    build_silver_layer()
                    st.cache_data.clear()
                    st.success("Silver layer rebuilt and validated successfully!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Silver build/validation failed: {e}")

    # Validation report
    st.subheader("Silver Data Contract Validation")

    passed_checks = silver_validation["passed_checks"]
    issues = silver_validation["warnings"]

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Checks Passed", len(passed_checks))

    with col2:
        st.metric("Issues / Warnings", len(issues))

    if silver_validation["is_valid"]:
        st.success("All Silver data contract checks passed.")
    else:
        st.error(
            "Validation failed. Fix the contract violations and rebuild the Silver layer "
            "before relying on the Gold results."
        )

    # Display individual checks
    with st.expander("View Silver validation details", expanded=True):
        st.markdown("**Passed checks**")

        if passed_checks:
            for check in passed_checks:
                st.markdown(f"- {check}")
        else:
            st.info("No checks passed.")

        st.markdown("**Issues and warnings**")

        if issues:
            for issue in issues:
                st.markdown(f"- {issue}")
        else:
            st.success("No issues or warnings reported.")

        # Null summary
        st.markdown("**Null values by column**")

        null_summary = silver_validation["null_summary"]
        null_df = pd.DataFrame(
            {
                "Column": list(null_summary.keys()),
                "Null Count": list(null_summary.values()),
            }
        )

        null_df = null_df[null_df["Null Count"] > 0]

        if not null_df.empty:
            st.dataframe(null_df, hide_index=True, width='stretch')
        else:
            st.success("No null values detected in the Silver layer.")

        # Column data types
        with st.expander("View verified Silver schema"):
            type_summary = silver_validation["type_summary"]
            types_df = pd.DataFrame(
                {
                    "Column": list(type_summary.keys()),
                    "Data Type": list(type_summary.values()),
                }
            )
            st.dataframe(types_df, hide_index=True, width='stretch')

    with st.expander("View Pipeline Audit & Lineage History", expanded=False):
        lineage_df = get_lineage_history()
        if not lineage_df.empty:
            st.caption("Append-only log of pipeline runs: input and output files and row counts for each step.")
            display_lineage = lineage_df.copy()
            display_lineage["source"] = display_lineage["source_artifacts"].apply(
                lambda x: ", ".join(x) if isinstance(x, list) else str(x)
            )
            display_lineage["target"] = display_lineage["target_artifacts"].apply(
                lambda x: ", ".join(x) if isinstance(x, list) else str(x)
            )
            cols_to_show = ["run_id", "stage", "timestamp", "records_in", "records_out", "status", "source", "target"]
            st.dataframe(display_lineage[cols_to_show], hide_index=True, width='stretch')
        else:
            st.info("No lineage records logged yet. Ingest Bronze or build Silver/Gold to begin recording audit events.")

    st.divider()

    st.subheader("SQL Console")
    st.caption("Read-only DuckDB queries over the tables `silver_customers`, `gold_predictions` and `gold_cohorts`. Only SELECT statements are allowed.")
    query_presets = {
        "Churn Rate by Contract": "SELECT Contract, COUNT(*) AS accounts, ROUND(AVG(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)*100, 2) AS churn_rate_pct, ROUND(AVG(MonthlyCharges), 2) AS avg_bill FROM silver_customers GROUP BY Contract ORDER BY churn_rate_pct DESC",
        "High-Value Segments": "SELECT InternetService, PaymentMethod, COUNT(*) AS accounts, ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_bill, ROUND(AVG(TotalCharges), 2) AS avg_total_charges FROM silver_customers GROUP BY InternetService, PaymentMethod ORDER BY avg_monthly_bill DESC LIMIT 5",
        "Tenure Distribution": "SELECT CASE WHEN tenure <= 12 THEN '0-12m' WHEN tenure <= 24 THEN '13-24m' WHEN tenure <= 48 THEN '25-48m' ELSE '49m+' END AS cohort, COUNT(*) AS count, ROUND(AVG(MonthlyCharges), 2) AS avg_bill FROM silver_customers GROUP BY 1 ORDER BY cohort"
    }

    q_col1, _ = st.columns([1, 2])
    with q_col1:
        selected_preset = st.selectbox("Query Preset", list(query_presets.keys()))



    sql_input = st.text_area("SQL Query", value=query_presets[selected_preset], height=70, label_visibility="collapsed")

    if st.button("Run Query", type="primary"):
        try:
            res_df = query_lakehouse(sql_input)
            st.dataframe(res_df, width='stretch')
        except Exception as e:
            st.error(f"SQL Error: {e}")


# -------------------------------------------------------------
# TAB: GOLD LAYER
# -------------------------------------------------------------
with tab_gold:
    st.subheader("Cohort Churn Risk & Revenue Analytics")
    st.caption("Churn risk for active customers, grouped by contract and internet service, with the monthly revenue of customers predicted to churn.")
    st.caption(
        "Only active customers are scored (already-churned accounts are excluded). "
        "Every score is out-of-sample: labeled customers receive 5-fold out-of-fold cross-validated predictions, "
        "so no customer is scored by a model that was trained on them."
    )

    gold_stats = get_or_build_gold_layer_cached()
    g1, g2, g3 = st.columns(3)
    with g1:
        st.metric("Active Accounts Scored", f"{gold_stats['total_scored']:,}")
    with g2:
        st.metric("High-Risk Accounts", f"{gold_stats['high_risk_count']:,}")
    with g3:
        st.metric("Monthly Revenue at Risk", f"${gold_stats['revenue_at_risk']:,.2f}")

    cohort_df = query_lakehouse("SELECT Contract, InternetService, total_customers, avg_churn_risk_pct, monthly_revenue_at_risk FROM gold_cohorts")
    st.dataframe(cohort_df, width='stretch')

    chart_df = cohort_df.copy()
    chart_df["Cohort"] = chart_df["Contract"] + " - " + chart_df["InternetService"]
    pie_chart = (
        alt.Chart(chart_df)
        .mark_arc(outerRadius=130)
        .encode(
            theta=alt.Theta("monthly_revenue_at_risk:Q", title="Monthly Revenue at Risk ($)"),
            color=alt.Color("Cohort:N", legend=alt.Legend(title="Cohort")),
            tooltip=[
                alt.Tooltip("Cohort:N", title="Cohort"),
                alt.Tooltip("monthly_revenue_at_risk:Q", title="Monthly Revenue at Risk", format="$,.2f"),
                alt.Tooltip("total_customers:Q", title="Total Customers", format=","),
                alt.Tooltip("avg_churn_risk_pct:Q", title="Avg Churn Risk (%)", format=".1f"),
            ],
        )
        .properties(
            title="Monthly Revenue at Risk by Customer Cohort",
            height=380,
        )
    )
    st.altair_chart(pie_chart, width='stretch')


# -------------------------------------------------------------
# TAB: RETENTION STUDIO
# -------------------------------------------------------------
with tab_retention:
    st.subheader("Customer Success & Retention Studio")
    st.caption("Pick an active customer to see what drives their churn risk (SHAP) and draft a retention offer with Gemini.")

    model, preprocessor, feature_names, test_df, shap_churn = load_ml_artifacts()

    # Retention outreach only makes sense for customers who are still active.
    # test_df is the held-out test split, so these scores are out-of-sample for the deployed model.
    # (Original index is kept so it still lines up with the SHAP explanation rows.)
    active_df = test_df[test_df['GroundTruth'] == 0]
    st.caption(f"Showing {len(active_df):,} active customers from the held-out test set (already-churned accounts excluded).")

    # Compact control row
    r_col1, r_col2 = st.columns([1, 2])

    with r_col1:
        risk_filter = st.selectbox("Risk Filter", ["All Accounts", "High Risk (>60%)", "Low Risk (<30%)"])

    if risk_filter == "High Risk (>60%)":
        filtered_df = active_df[active_df['ChurnProbability'] > 0.60]
    elif risk_filter == "Low Risk (<30%)":
        filtered_df = active_df[active_df['ChurnProbability'] < 0.30]
    else:
        filtered_df = active_df

    with r_col2:
        selected_customer_id = st.selectbox("Customer ID", filtered_df['customerID'].tolist())

    cust_row = test_df[test_df['customerID'] == selected_customer_id].iloc[0]
    cust_idx = test_df[test_df['customerID'] == selected_customer_id].index[0]
    cust_shap = shap_churn[cust_idx]

    # Compact KPI summary row
    k1, k2, k3, k4 = st.columns(4)
    churn_prob = cust_row['ChurnProbability']
    risk_badge = f'<span class="risk-high">HIGH RISK ({churn_prob:.1%})</span>' if churn_prob > 0.5 else f'<span class="risk-low">LOW RISK ({churn_prob:.1%})</span>'

    with k1:
        st.markdown(f"**Status:** {risk_badge}", unsafe_allow_html=True)
    with k2:
        st.markdown(f"**Tenure:** {int(cust_row['tenure'])} months ({cust_row['Contract']})")
    with k3:
        st.markdown(f"**Monthly Bill:** ${cust_row['MonthlyCharges']:.2f}")
    with k4:
        st.markdown(f"**Service:** {cust_row['InternetService']}")

    st.divider()

    # Split: Waterfall attribution on left, GenAI on right
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("##### Key Risk Drivers")
        fig, _ = plt.subplots(figsize=(6, 4))
        shap.plots.waterfall(cust_shap, max_display=7, show=False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_right:
        st.markdown("##### Personalized Retention Offer")
        past_history = get_customer_campaign_history(selected_customer_id)
        if past_history:
            st.caption(f"Account has {len(past_history)} previous outreach record(s).")

        generate_btn = st.button("Generate Offer", type="primary", width='stretch')

        # Store the offer together with the customer it was generated for, so switching
        # customers never shows (or dispatches) another customer's offer.
        if generate_btn:
            with st.spinner("Generating offer..."):
                st.session_state['generated_offer'] = {
                    'customer_id': selected_customer_id,
                    'offer': generator.generate_offer(cust_row, cust_shap, feature_names),
                }

        saved_offer = st.session_state.get('generated_offer')
        if saved_offer and saved_offer['customer_id'] == selected_customer_id:
            offer = saved_offer['offer']

            st.markdown(f"**Incentive:** {offer.get('incentive_offer')}")
            final_subject = st.text_input("Subject", value=offer.get('email_subject'), label_visibility="collapsed")
            final_body = st.text_area("Email Body", value=offer.get('email_body'), height=170, label_visibility="collapsed")

            if st.button("Save & Dispatch Campaign", type="secondary", width='stretch'):
                drivers_str = ", ".join(offer.get('primary_risk_drivers', []))
                rec_id = log_campaign(
                    customer_id=selected_customer_id,
                    churn_prob=float(churn_prob),
                    risk_drivers=drivers_str,
                    incentive_offer=offer.get('incentive_offer', ''),
                    email_subject=final_subject,
                    email_body=final_body,
                    channel=offer.get('recommended_channel', 'Email'),
                    status='Dispatched'
                )
                st.success(f"Campaign logged to database (ID: {rec_id}).")
                st.rerun()

    # History Log
    history_records = get_customer_campaign_history(selected_customer_id)
    if history_records:
        st.markdown(f"##### Campaign History: {selected_customer_id}")
        st.dataframe(pd.DataFrame(history_records), width='stretch')
