# Telco Customer Churn Lakehouse & Retention AI Platform

An end-to-end churn project on the public Telco Customer Churn dataset (7,043 customers). Raw data flows through a Bronze/Silver/Gold lakehouse built with DuckDB and Parquet, an XGBoost model scores each customer's churn risk, SHAP explains the individual predictions, and Google Gemini drafts a retention offer for a selected customer. A Streamlit app connects the stages.

## Pipeline

```
[ Raw CSV ]
     │  stored as-is, with ingestion metadata
     ▼
[ Bronze: append-only Parquet batches, partitioned by ingestion date ]
     │  DuckDB SQL: combine all batches, keep the latest record per customer, cast types
     ▼
[ Silver: cleaned customer table ]  <── Pandera contract checked on every build
     │  out-of-fold XGBoost scoring of active customers
     ▼
[ Gold: churn predictions + revenue-at-risk by cohort ]
     │
     ├──▶ SQL console (read-only DuckDB queries over Silver and Gold)
     └──▶ Retention Studio (SHAP explanation + Gemini offer draft)
```

- **Bronze:** each ingestion writes a new Parquet batch, partitioned by ingestion date, with `_ingested_at` and `_source_batch` columns. Existing files are never overwritten. Raw data is stored as-is, without validation.
- **Silver:** built with DuckDB from all Bronze batches. When a customer appears in several batches, the most recently ingested record is kept. Types are cast and blank `TotalCharges` values become 0. Stored as Parquet, about 80% smaller than the source CSV.
- **Data contract:** a Pandera schema validates the Silver table on every build (unique, non-null customer IDs; non-negative tenure and charges; allowed category values). The build raises an error if the contract fails.
- **Gold:** churn predictions for **active customers only** (`fact_churn_predictions.parquet`) and a cohort table by contract and internet service (`agg_cohort_metrics.parquet`). See *Scoring Methodology* below.
- **Lineage:** every pipeline step appends its input and output files and row counts to `data/lineage_manifest.jsonl`.
- **Modeling:** logistic regression baseline, Random Forest and XGBoost, tuned with Optuna and compared on one shared, saved train/test split. XGBoost is used for scoring.
- **Explainability:** SHAP values show which features push each customer's churn risk up or down.
- **Retention offers:** Gemini drafts an offer and email from the customer's profile and top SHAP drivers, within fixed discount limits. Past offers are stored in SQLite so the same offer is not sent twice.
- **App:** Streamlit, with tabs for ingestion, Silver quality checks and SQL, Gold risk analytics and the Retention Studio.

## Scoring Methodology

The source dataset is a labeled snapshot: some customers have already churned (`Churn = Yes`), the rest are still active. To keep the business numbers honest:

- **Already-churned customers are excluded from the Gold layer.** Their revenue is already lost, so they are not counted as "revenue at risk" and cannot be targeted by retention campaigns.
- **Every score is out-of-sample.** Labeled customers are scored with 5-fold out-of-fold cross-validated predictions (same preprocessing and tuned hyperparameters as the champion XGBoost model), so no customer is scored by a model that was trained on them. New, unlabeled customers are scored by the deployed champion model.
- **The Retention Studio only lists active customers from the held-out test set**, whose predictions are out-of-sample for the deployed model.


## Repository Structure

```
├── app.py                      # Streamlit multi-phase lakehouse dashboard
├── src/
│   ├── pipeline/               # Data engineering
│   │   ├── data_contracts.py   # Pandera schema contracts & validation
│   │   └── lakehouse.py        # Medallion lakehouse (Bronze/Silver/Gold) & DuckDB SQL engine
│   ├── modeling/               # Machine learning
│   │   ├── splits.py           # Shared, saved 80/20 train/test split + 5 CV folds
│   │   ├── preprocessing.py    # Shared feature preprocessing 
│   │   ├── tune_rf.py          # Optuna hyperparameter search for Random Forest
│   │   ├── tune_xgb.py         # Optuna hyperparameter search for XGBoost
│   │   ├── train_rf.py         # Random Forest training & evaluation
│   │   ├── train_xgb.py        # XGBoost (champion) training & evaluation
│   │   ├── model_selection.py  # Logistic regression baseline vs. RF vs. XGBoost (CV-based selection)
│   │   ├── compare_models.py   # Benchmark of the saved models on the held-out test set
│   │   └── shap_plots.py       # SHAP summary & waterfall plots for the XGBoost model
│   └── retention/              # Generative AI retention offers
│       ├── generator.py        # Gemini retention offer generator
│       ├── prompts.py          # Pydantic output schema & business prompt constraints
│       └── db.py               # SQLite campaign history logger
├── notebooks/
│   ├── 01_eda.ipynb                    # Exploratory data analysis
│   ├── 02_model_explainability.ipynb   # SHAP explainability walkthrough
│   ├── 03_retention_offer_demo.ipynb   # GenAI retention offer demo
│   └── 04_retention_targeting_economics.ipynb  # Profit-optimal contact cutoff under uncertain offer success
├── reports/                    # Model comparison/selection reports and figures
│   └── figures/                # EDA, explainability and targeting-economics plots
├── tests/                      # Pytest suite
├── dataset/                    # Raw Telco Customer Churn source dataset
├── data/                       # Lakehouse storage (bronze/silver/gold Parquet, lineage manifest, campaigns.db)
├── models/                     # Trained models, preprocessor, tuned params, saved splits
├── .env.example                # Template for environment variables (GEMINI_API_KEY)
└── requirements.txt            # Python project dependencies
```

## Model Training Pipeline

Run from the project root. All steps use the same saved split (`models/splits/`).

```bash
uv run python -m src.modeling.splits            # create the shared 80/20 split + 5 CV folds (once)
uv run python -m src.modeling.tune_rf           # hyperparameter search (Random Forest)
uv run python -m src.modeling.tune_xgb          # hyperparameter search (XGBoost)
uv run python -m src.modeling.train_rf          # train Random Forest
uv run python -m src.modeling.train_xgb         # train XGBoost (run last: the app uses its test predictions)
uv run python -m src.modeling.model_selection   # baseline vs. RF vs. XGBoost -> reports/
uv run python -m src.modeling.compare_models    # benchmark saved models -> reports/
uv run python -m src.modeling.shap_plots        # SHAP figures -> reports/figures/explainability/
uv run python -m pytest                       # run the test suite with the project's Python
```

## Setup & Execution

### 1. Environment Setup


Create virtual enviroment and install depedencies using uv:
```bash
uv sync
```

activate virtual environment:
```bash
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS / Linux
```

### 2. Configure Environment Variables

Create a `.env` file (or set secrets in Streamlit Cloud):
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Launch the Streamlit Platform

```bash
uv run streamlit run app.py
```
Open `http://localhost:8501`. The app has four tabs:
1. **Bronze:** ingest the raw file as a new Bronze batch.
2. **Silver:** rebuild Silver from all Bronze batches, review the data contract checks and lineage log, run SQL queries.
3. **Gold:** churn risk and monthly revenue at risk for active customers, by cohort.
4. **Retention Studio:** SHAP explanation and a Gemini-drafted retention offer for a selected customer.
