import os
import glob
import json
import datetime
import duckdb
import pandas as pd
import numpy as np
import joblib
import uuid

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data")
BRONZE_DIR = os.path.join(DATA_DIR, "bronze")
SILVER_DIR = os.path.join(DATA_DIR, "silver")
GOLD_DIR = os.path.join(DATA_DIR, "gold")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LINEAGE_MANIFEST_PATH = os.path.join(DATA_DIR, "lineage_manifest.jsonl")

# Champion model configuration used for Gold-layer scoring
CHAMPION_REPO_ID = "DimitrisT/telco-churn-xgboost"
NON_FEATURE_COLS = ["customerID", "Churn", "_ingested_at", "_source_batch"]
CV_FOLDS = 5
RANDOM_STATE = 42


def ensure_lakehouse_dirs():
    """Ensure all medallion lakehouse directory layers exist."""
    os.makedirs(BRONZE_DIR, exist_ok=True)
    os.makedirs(SILVER_DIR, exist_ok=True)
    os.makedirs(GOLD_DIR, exist_ok=True)


def log_lineage(
    stage: str,
    source_artifacts: list,
    target_artifacts: list,
    records_in: int,
    records_out: int,
    metadata: dict = None,
    status: str = "SUCCESS"
) -> dict:
    """Record an audit trail event tracking input/output lineage across Lakehouse layers."""
    ensure_lakehouse_dirs()
    entry = {
        "run_id": f"run_{uuid.uuid4().hex[:10]}",
        "stage": stage,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_artifacts": [
            os.path.relpath(p, BASE_DIR).replace("\\", "/") if os.path.isabs(p) else str(p).replace("\\", "/")
            for p in source_artifacts
        ],
        "target_artifacts": [
            os.path.relpath(p, BASE_DIR).replace("\\", "/") if os.path.isabs(p) else str(p).replace("\\", "/")
            for p in target_artifacts
        ],
        "records_in": int(records_in),
        "records_out": int(records_out),
        "metadata": metadata or {},
        "status": status
    }
    with open(LINEAGE_MANIFEST_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def get_lineage_history() -> pd.DataFrame:
    """Read the complete pipeline lineage manifest as a pandas DataFrame."""
    if not os.path.exists(LINEAGE_MANIFEST_PATH):
        return pd.DataFrame(columns=[
            "run_id", "stage", "timestamp", "source_artifacts",
            "target_artifacts", "records_in", "records_out", "metadata", "status"
        ])
    records = []
    with open(LINEAGE_MANIFEST_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    continue
    if not records:
        return pd.DataFrame(columns=[
            "run_id", "stage", "timestamp", "source_artifacts",
            "target_artifacts", "records_in", "records_out", "metadata", "status"
        ])
    df = pd.DataFrame(records)
    if "timestamp" in df.columns:
        df = df.sort_values(by="timestamp", ascending=False).reset_index(drop=True)
    return df


def ingest_to_bronze(raw_df: pd.DataFrame, partition_date: str = None, source_batch: str = None) -> str:
    """Ingest raw batch dataset into the Bronze layer as partitioned Parquet with metadata."""
    ensure_lakehouse_dirs()
    if not partition_date:
        partition_date = datetime.date.today().strftime("%Y-%m-%d")

    if not source_batch:
        source_batch = f"batch_{uuid.uuid4().hex[:12]}"

    partition_dir = os.path.join(BRONZE_DIR, f"ingest_date={partition_date}")
    os.makedirs(partition_dir, exist_ok=True)
    target_parquet = os.path.join(partition_dir, f"{source_batch}.parquet")

    # Add ingestion audit metadata
    bronze_df = raw_df.copy()
    bronze_df["_ingested_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    bronze_df["_source_batch"] = source_batch

    bronze_df.to_parquet(target_parquet, index=False, engine="pyarrow", compression="snappy")

    # Record lineage audit event
    raw_source = os.path.join(BASE_DIR, "dataset", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    log_lineage(
        stage="RAW_TO_BRONZE",
        source_artifacts=[raw_source],
        target_artifacts=[target_parquet],
        records_in=len(raw_df),
        records_out=len(bronze_df),
        metadata={"source_batch": source_batch, "partition_date": partition_date}
    )

    return target_parquet


def list_bronze_files() -> list:
    """All Parquet files in the Bronze layer (every partition, every batch), oldest partition first."""
    return sorted(glob.glob(os.path.join(BRONZE_DIR, "ingest_date=*", "*.parquet")))


def _sql_file_list(paths: list) -> str:
    """Format file paths as a DuckDB list literal."""
    quoted = ", ".join("'" + p.replace("\\", "/").replace("'", "''") + "'" for p in paths)
    return f"[{quoted}]"


def build_silver_layer(bronze_parquet_path: str = None) -> str:
    """Build the cleaned Silver table from Bronze with DuckDB and enforce the Silver data contract.

    By default every Bronze file (all partitions, all batches) is read. Customers that appear in
    several batches are deduplicated: the most recently ingested record wins. Pass
    `bronze_parquet_path` to build from a single Bronze file instead.
    """
    ensure_lakehouse_dirs()
    if bronze_parquet_path:
        bronze_files = [bronze_parquet_path]
    else:
        bronze_files = list_bronze_files()
        if not bronze_files:
            raise FileNotFoundError("No Bronze files found. Ingest raw data first.")

    target_silver = os.path.join(SILVER_DIR, "customers.parquet")
    con = duckdb.connect()

    bronze_source = f"read_parquet({_sql_file_list(bronze_files)}, union_by_name = true)"
    silver_sql_path = target_silver.replace("\\", "/")
    bronze_count = int(con.execute(f"SELECT COUNT(*) FROM {bronze_source}").fetchone()[0])

    # DuckDB SQL transformation: combine all batches, keep the latest record per customer,
    # cast types and handle blank TotalCharges
    clean_sql = f"""
        CREATE OR REPLACE TABLE silver_customers AS
        SELECT
            TRIM(customerID) AS customerID,
            gender,
            CAST(SeniorCitizen AS INTEGER) AS SeniorCitizen,
            Partner,
            Dependents,
            CAST(tenure AS INTEGER) AS tenure,
            PhoneService,
            MultipleLines,
            InternetService,
            OnlineSecurity,
            OnlineBackup,
            DeviceProtection,
            TechSupport,
            StreamingTV,
            StreamingMovies,
            Contract,
            PaperlessBilling,
            PaymentMethod,
            CAST(MonthlyCharges AS DOUBLE) AS MonthlyCharges,
            COALESCE(TRY_CAST(NULLIF(TRIM(TotalCharges), '') AS DOUBLE), 0.0) AS TotalCharges,
            Churn,
            _ingested_at,
            _source_batch
        FROM {bronze_source}
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY TRIM(customerID)
            ORDER BY TRY_CAST(_ingested_at AS TIMESTAMP) DESC NULLS LAST,
                     CAST(_ingested_at AS VARCHAR) DESC,
                     _source_batch DESC
        ) = 1
    """
    con.execute(clean_sql)
    con.execute(f"COPY silver_customers TO '{silver_sql_path}' (FORMAT PARQUET, COMPRESSION SNAPPY)")
    con.close()

    # Enforce Silver data contract post-transformation
    from src.pipeline.data_contracts import SilverTelcoSchema
    silver_df = pd.read_parquet(target_silver)
    SilverTelcoSchema.validate(silver_df)

    # Record lineage audit event
    silver_count = int(silver_df.shape[0])
    log_lineage(
        stage="BRONZE_TO_SILVER",
        source_artifacts=bronze_files,
        target_artifacts=[target_silver],
        records_in=bronze_count,
        records_out=silver_count,
        metadata={
            "bronze_files_read": len(bronze_files),
            "deduplicated_records": bronze_count - silver_count,
            "contract_enforced": "SilverTelcoSchema"
        }
    )

    return target_silver


def _load_champion_params() -> dict:
    """Load the tuned XGBoost hyperparameters of the champion model (local file -> Hugging Face -> tuned defaults)."""
    params_path = os.path.join(MODELS_DIR, "xgb_optuna_best_params.json")
    if os.path.exists(params_path):
        try:
            with open(params_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    try:
        from huggingface_hub import hf_hub_download
        downloaded = hf_hub_download(repo_id=CHAMPION_REPO_ID, filename="xgb_optuna_best_params.json")
        with open(downloaded, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        pass

    from src.modeling.train_xgb import DEFAULT_CHAMPION_PARAMS
    return DEFAULT_CHAMPION_PARAMS.copy()


def _load_deployed_model():
    """Load the deployed champion model and preprocessor (Hugging Face Hub with local fallback)."""
    try:
        from huggingface_hub import hf_hub_download
        model_path = hf_hub_download(repo_id=CHAMPION_REPO_ID, filename="xgboost_churn_model.joblib")
        prep_path = hf_hub_download(repo_id=CHAMPION_REPO_ID, filename="preprocessor.joblib")
    except Exception:
        model_path = os.path.join(MODELS_DIR, "xgboost_churn_model.joblib")
        prep_path = os.path.join(MODELS_DIR, "preprocessor.joblib")
        if not os.path.exists(model_path) or not os.path.exists(prep_path):
            try:
                from src.modeling.train_xgb import train_xgboost_model
                train_xgboost_model()
            except Exception:
                pass
    return joblib.load(model_path), joblib.load(prep_path)


def _build_champion_pipeline(feature_cols: list, params: dict):
    """Rebuild the champion pipeline (same preprocessing + hyperparameters as src/modeling/train_xgb.py)."""
    from sklearn.pipeline import Pipeline
    from xgboost import XGBClassifier
    from src.modeling.preprocessing import build_preprocessor

    preprocessor = build_preprocessor(feature_cols)
    model = XGBClassifier(**params, eval_metric="logloss", random_state=RANDOM_STATE)
    return Pipeline([("preprocessor", preprocessor), ("xgb", model)])


def score_out_of_fold(labeled_df: pd.DataFrame, feature_cols: list, params: dict, n_splits: int = CV_FOLDS) -> np.ndarray:
    """Return out-of-fold churn probabilities for labeled customers.

    Each customer is scored by a model trained on the other folds, so no customer
    is ever scored by a model that saw them during training.
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    y = (labeled_df["Churn"] == "Yes").astype(int).to_numpy()
    min_class_count = int(min(y.sum(), len(y) - y.sum()))
    if min_class_count < 2:
        raise ValueError("Out-of-fold scoring needs at least 2 churned and 2 retained customers.")

    cv = StratifiedKFold(n_splits=min(n_splits, min_class_count), shuffle=True, random_state=RANDOM_STATE)
    pipeline = _build_champion_pipeline(feature_cols, params)
    return cross_val_predict(pipeline, labeled_df[feature_cols], y, cv=cv, method="predict_proba")[:, 1]


def build_gold_layer(silver_parquet_path: str = None) -> dict:
    """Score active customers and compute analytical cohort marts in the Gold layer.

    - Customers who have already churned (Churn = 'Yes') are excluded: their revenue is already lost.
    - Labeled customers are scored with out-of-fold cross-validated predictions, so every score
      is out-of-sample (the model never saw that customer during training).
    - Unlabeled customers (e.g. a new batch without a Churn column value) are scored by the
      deployed champion model, which never saw them either.
    """
    ensure_lakehouse_dirs()
    if not silver_parquet_path:
        silver_parquet_path = os.path.join(SILVER_DIR, "customers.parquet")

    if not os.path.exists(silver_parquet_path):
        raise FileNotFoundError("Silver table does not exist. Build Silver layer first.")

    silver_df = pd.read_parquet(silver_parquet_path)
    feature_cols = [c for c in silver_df.columns if c not in NON_FEATURE_COLS]

    churn_label = silver_df["Churn"] if "Churn" in silver_df.columns else pd.Series(None, index=silver_df.index, dtype=object)
    labeled_mask = churn_label.isin(["Yes", "No"])
    unlabeled_mask = ~labeled_mask
    active_mask = ~(churn_label == "Yes").fillna(False).astype(bool)  # retained ('No') or not yet labeled

    probabilities = pd.Series(np.nan, index=silver_df.index, dtype=float)
    score_source = pd.Series(None, index=silver_df.index, dtype=object)
    oof_roc_auc = None

    # Labeled history: out-of-fold scores (each customer scored by a model that never trained on them)
    if labeled_mask.any():
        labeled_df = silver_df.loc[labeled_mask]
        oof_probs = score_out_of_fold(labeled_df, feature_cols, _load_champion_params())
        probabilities.loc[labeled_mask] = oof_probs
        score_source.loc[labeled_mask] = "out_of_fold_cv"

        from sklearn.metrics import roc_auc_score
        y_labeled = (labeled_df["Churn"] == "Yes").astype(int)
        oof_roc_auc = round(float(roc_auc_score(y_labeled, oof_probs)), 4)

    # New, unlabeled customers: score with the deployed champion model
    if unlabeled_mask.any():
        model, preprocessor = _load_deployed_model()
        X_new = preprocessor.transform(silver_df.loc[unlabeled_mask, feature_cols])
        probabilities.loc[unlabeled_mask] = model.predict_proba(X_new)[:, 1]
        score_source.loc[unlabeled_mask] = "champion_model"

    # Fact Table: only active customers can still be retained
    churned_excluded = int((~active_mask).sum())
    gold_predictions = silver_df.loc[active_mask].copy()
    y_prob = probabilities.loc[active_mask].to_numpy()
    gold_predictions["ChurnProbability"] = np.round(y_prob, 4)
    gold_predictions["PredictedChurn"] = np.where(y_prob >= 0.50, "Yes", "No")
    gold_predictions["RiskTier"] = np.where(y_prob >= 0.60, "High Risk", np.where(y_prob >= 0.30, "Medium Risk", "Low Risk"))
    gold_predictions["ScoreSource"] = score_source.loc[active_mask].to_numpy()
    gold_predictions["ScoredAt"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

    fact_predictions_path = os.path.join(GOLD_DIR, "fact_churn_predictions.parquet")
    gold_predictions.to_parquet(fact_predictions_path, index=False, engine="pyarrow", compression="snappy")

    # Aggregated Mart: agg_cohort_metrics.parquet via DuckDB
    con = duckdb.connect()
    fact_sql_path = fact_predictions_path.replace("\\", "/")
    agg_mart_path = os.path.join(GOLD_DIR, "agg_cohort_metrics.parquet")
    agg_sql_path = agg_mart_path.replace("\\", "/")

    agg_sql = f"""
        CREATE OR REPLACE TABLE agg_cohort_metrics AS
        SELECT
            Contract,
            InternetService,
            COUNT(*) AS total_customers,
            ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_bill,
            ROUND(SUM(MonthlyCharges), 2) AS total_monthly_revenue,
            SUM(CASE WHEN PredictedChurn = 'Yes' THEN 1 ELSE 0 END) AS predicted_churners,
            ROUND(AVG(ChurnProbability) * 100, 2) AS avg_churn_risk_pct,
            ROUND(SUM(CASE WHEN PredictedChurn = 'Yes' THEN MonthlyCharges ELSE 0 END), 2) AS monthly_revenue_at_risk
        FROM '{fact_sql_path}'
        GROUP BY Contract, InternetService
        ORDER BY monthly_revenue_at_risk DESC
    """
    con.execute(agg_sql)
    con.execute(f"COPY agg_cohort_metrics TO '{agg_sql_path}' (FORMAT PARQUET, COMPRESSION SNAPPY)")
    con.close()

    # Record lineage audit event
    revenue_at_risk = round(float(gold_predictions.loc[gold_predictions["PredictedChurn"] == "Yes", "MonthlyCharges"].sum()), 2)
    log_lineage(
        stage="SILVER_TO_GOLD",
        source_artifacts=[silver_parquet_path],
        target_artifacts=[fact_predictions_path, agg_mart_path],
        records_in=len(silver_df),
        records_out=len(gold_predictions),
        metadata={
            "model_champion": "XGBoost",
            "model_source": CHAMPION_REPO_ID,
            "scoring_method": f"{CV_FOLDS}-fold out-of-fold CV for labeled customers; champion model for unlabeled",
            "active_customers_scored": len(gold_predictions),
            "churned_customers_excluded": churned_excluded,
            "oof_roc_auc_labeled_history": oof_roc_auc,
            "high_risk_count": int((gold_predictions["RiskTier"] == "High Risk").sum()),
            "monthly_revenue_at_risk": revenue_at_risk
        }
    )

    return {
        "fact_predictions_path": fact_predictions_path,
        "agg_mart_path": agg_mart_path,
        "total_scored": len(gold_predictions),
        "high_risk_count": int((gold_predictions["RiskTier"] == "High Risk").sum()),
        "revenue_at_risk": revenue_at_risk,
        "churned_excluded": churned_excluded,
        "oof_roc_auc": oof_roc_auc
    }


def query_lakehouse(sql_query: str) -> pd.DataFrame:
    """Execute SQL query via DuckDB over the Lakehouse Parquet layers."""
    con = duckdb.connect()
    try:
        silver_path = os.path.join(SILVER_DIR, "customers.parquet").replace("\\", "/")
        gold_pred_path = os.path.join(GOLD_DIR, "fact_churn_predictions.parquet").replace("\\", "/")
        gold_agg_path = os.path.join(GOLD_DIR, "agg_cohort_metrics.parquet").replace("\\", "/")

        if os.path.exists(silver_path):
            con.execute(f"CREATE OR REPLACE TABLE silver_customers AS SELECT * FROM '{silver_path}'")
        if os.path.exists(gold_pred_path):
            con.execute(f"CREATE OR REPLACE TABLE gold_predictions AS SELECT * FROM '{gold_pred_path}'")
        if os.path.exists(gold_agg_path):
            con.execute(f"CREATE OR REPLACE TABLE gold_cohorts AS SELECT * FROM '{gold_agg_path}'")

        # Enforce SELECT only statments
        statements = con.extract_statements(sql_query)
        if not statements or any(s.type != duckdb.StatementType.SELECT for s in statements):
            raise PermissionError("Access Denied: only SELECT queries are permitted.")
        # Disable external access
        con.execute("SET enable_external_access = false")
        df = con.query(sql_query).df()

    finally:
        con.close()
    return df


def get_lakehouse_metrics() -> dict:
    """Get file size benchmarks and record counts across Lakehouse layers."""
    csv_raw_path = os.path.join(BASE_DIR, "dataset", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    csv_size_kb = os.path.getsize(csv_raw_path) / 1024 if os.path.exists(csv_raw_path) else 0

    silver_path = os.path.join(SILVER_DIR, "customers.parquet")
    silver_size_kb = os.path.getsize(silver_path) / 1024 if os.path.exists(silver_path) else 0

    gold_path = os.path.join(GOLD_DIR, "fact_churn_predictions.parquet")
    gold_size_kb = os.path.getsize(gold_path) / 1024 if os.path.exists(gold_path) else 0

    compression_pct = round((1 - (silver_size_kb / csv_size_kb)) * 100, 1) if csv_size_kb > 0 else 0

    return {
        "csv_size_kb": round(csv_size_kb, 1),
        "silver_size_kb": round(silver_size_kb, 1),
        "gold_size_kb": round(gold_size_kb, 1),
        "compression_pct": compression_pct
    }
