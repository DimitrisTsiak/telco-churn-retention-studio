import os
os.environ["DISABLE_PANDERA_IMPORT_WARNING"] = "True"

import pandas as pd
from pandera import Column, Check, DataFrameSchema


# Raw Ingestion Schema Contract
RawTelcoSchema = DataFrameSchema(
    columns={
        "customerID": Column(str, nullable=False, checks=Check.str_length(min_value=5, max_value=20)),
        "gender": Column(str, nullable=False, checks=Check.isin(["Male", "Female"])),
        "SeniorCitizen": Column(int, nullable=False, checks=Check.isin([0, 1])),
        "Partner": Column(str, nullable=False, checks=Check.isin(["Yes", "No"])),
        "Dependents": Column(str, nullable=False, checks=Check.isin(["Yes", "No"])),
        "tenure": Column(int, nullable=False, checks=Check.greater_than_or_equal_to(0)),
        "PhoneService": Column(str, nullable=False, checks=Check.isin(["Yes", "No"])),
        "MultipleLines": Column(str, nullable=False, checks=Check.isin(["Yes", "No", "No phone service"])),
        "InternetService": Column(str, nullable=False, checks=Check.isin(["DSL", "Fiber optic", "No"])),
        "OnlineSecurity": Column(str, nullable=False, checks=Check.isin(["Yes", "No", "No internet service"])),
        "OnlineBackup": Column(str, nullable=False, checks=Check.isin(["Yes", "No", "No internet service"])),
        "DeviceProtection": Column(str, nullable=False, checks=Check.isin(["Yes", "No", "No internet service"])),
        "TechSupport": Column(str, nullable=False, checks=Check.isin(["Yes", "No", "No internet service"])),
        "StreamingTV": Column(str, nullable=False, checks=Check.isin(["Yes", "No", "No internet service"])),
        "StreamingMovies": Column(str, nullable=False, checks=Check.isin(["Yes", "No", "No internet service"])),
        "Contract": Column(str, nullable=False, checks=Check.isin(["Month-to-month", "One year", "Two year"])),
        "PaperlessBilling": Column(str, nullable=False, checks=Check.isin(["Yes", "No"])),
        "PaymentMethod": Column(str, nullable=False),
        "MonthlyCharges": Column(float, nullable=False, checks=Check.greater_than(0.0)),
        "TotalCharges": Column(object, nullable=True),
        "Churn": Column(str, nullable=True, checks=Check.isin(["Yes", "No"]))
    },
    coerce=False,
    strict=False
)


# Silver Lakehouse Schema Contract (Cleaned & Typed)
SilverTelcoSchema = DataFrameSchema(
    columns={
        "customerID": Column(str, nullable=False, unique=True),
        "tenure": Column(int, nullable=False, checks=Check.greater_than_or_equal_to(0)),
        "MonthlyCharges": Column(float, nullable=False, checks=Check.greater_than(0.0)),
        "TotalCharges": Column(float, nullable=False, checks=Check.greater_than_or_equal_to(0.0)),
        "Contract": Column(str, nullable=False, checks=Check.isin(["Month-to-month", "One year", "Two year"])),
        "InternetService": Column(str, nullable=False, checks=Check.isin(["DSL", "Fiber optic", "No"]))
    },
    coerce=True,
    strict=False
)


def validate_raw_feed(df: pd.DataFrame) -> dict:
    """Validate raw customer feed against data contract schema."""
    results = {
        "is_valid": True,
        "total_records": len(df),
        "columns_count": len(df.columns),
        "passed_checks": [],
        "warnings": [],
        "null_summary": {},
        "type_summary": {}
    }

    # Column count check
    expected_cols = list(RawTelcoSchema.columns.keys())
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        results["is_valid"] = False
        results["warnings"].append(f"Missing expected columns: {missing_cols}")
    else:
        results["passed_checks"].append(f"All {len(expected_cols)} schema columns present")

    # Primary key check
    if "customerID" in df.columns:
        duplicate_ids = df["customerID"].duplicated().sum()
        null_ids = df["customerID"].isnull().sum()
        if duplicate_ids == 0 and null_ids == 0:
            results["passed_checks"].append("Primary Key (customerID) is non-null and unique")
        else:
            results["is_valid"] = False
            results["warnings"].append(f"customerID issues: {duplicate_ids} duplicates, {null_ids} nulls")

    # Range checks
    if "tenure" in df.columns:
        invalid_tenure = (df["tenure"] < 0).sum()
        if invalid_tenure == 0:
            results["passed_checks"].append("Value Check: tenure >= 0 for all records")
        else:
            results["is_valid"] = False
            results["warnings"].append(f"Found {invalid_tenure} negative tenure values")

    if "MonthlyCharges" in df.columns:
        invalid_charges = (df["MonthlyCharges"] <= 0).sum()
        if invalid_charges == 0:
            results["passed_checks"].append("Value Check: MonthlyCharges > 0.0 for all records")
        else:
            results["is_valid"] = False
            results["warnings"].append(f"Found {invalid_charges} non-positive MonthlyCharges values")

    # TotalCharges whitespace anomaly detection
    if "TotalCharges" in df.columns:
        blank_count = (df["TotalCharges"].astype(str).str.strip() == "").sum()
        if blank_count > 0:
            results["warnings"].append(
                f"Data Quality Flag: {blank_count} records contain whitespace in TotalCharges (scheduled for Silver cleaning)"
            )
        else:
            results["passed_checks"].append("TotalCharges contains no blank string anomalies")

    # Categorical integrity check
    if "Contract" in df.columns:
        valid_contracts = {"Month-to-month", "One year", "Two year"}
        invalid_contract_vals = set(df["Contract"].dropna().unique()) - valid_contracts
        if not invalid_contract_vals:
            results["passed_checks"].append("Categorical Check: Contract matches expected business domain values")
        else:
            results["warnings"].append(f"Unrecognized contract categories: {invalid_contract_vals}")

    # Null summary across dataframe
    results["null_summary"] = df.isnull().sum().to_dict()
    results["type_summary"] = {col: str(dtype) for col, dtype in df.dtypes.items()}

    return results


def validate_silver_feed(df: pd.DataFrame) -> dict:
    """Validate cleaned Silver customer dataset against data contract schema."""
    results = {
        "is_valid": True,
        "total_records": len(df),
        "columns_count": len(df.columns),
        "passed_checks": [],
        "warnings": [],
        "null_summary": {},
        "type_summary": {}
    }

    # Primary key uniqueness and non-null
    if "customerID" in df.columns:
        duplicate_ids = df["customerID"].duplicated().sum()
        null_ids = df["customerID"].isnull().sum()
        if duplicate_ids == 0 and null_ids == 0:
            results["passed_checks"].append("Primary Key (customerID): Non-null and unique across all records")
        else:
            results["is_valid"] = False
            results["warnings"].append(f"customerID anomaly: {duplicate_ids} duplicates, {null_ids} nulls")
    else:
        results["is_valid"] = False
        results["warnings"].append("Missing required primary key: customerID")

    # TotalCharges numeric casting & whitespace resolution check
    if "TotalCharges" in df.columns:
        if pd.api.types.is_numeric_dtype(df["TotalCharges"]):
            invalid_totals = (df["TotalCharges"] < 0).sum()
            null_totals = df["TotalCharges"].isnull().sum()
            if invalid_totals == 0 and null_totals == 0:
                results["passed_checks"].append("Data Sanitization: TotalCharges successfully cast to numeric (>= 0.0, 0 nulls, 0 blank anomalies)")
            else:
                results["is_valid"] = False
                results["warnings"].append(f"TotalCharges issues: {invalid_totals} negative, {null_totals} nulls")
        else:
            results["is_valid"] = False
            results["warnings"].append("TotalCharges is not numeric type in Silver layer")

    # MonthlyCharges range check
    if "MonthlyCharges" in df.columns:
        invalid_charges = (df["MonthlyCharges"] <= 0).sum()
        null_charges = df["MonthlyCharges"].isnull().sum()
        if invalid_charges == 0 and null_charges == 0:
            results["passed_checks"].append("Value Check: MonthlyCharges > 0.0 for all records (no nulls)")
        else:
            results["is_valid"] = False
            results["warnings"].append(f"Found {invalid_charges} non-positive or null MonthlyCharges values")

    # tenure range check
    if "tenure" in df.columns:
        invalid_tenure = (df["tenure"] < 0).sum()
        null_tenure = df["tenure"].isnull().sum()
        if invalid_tenure == 0 and null_tenure == 0:
            results["passed_checks"].append("Value Check: tenure >= 0 for all records (no nulls)")
        else:
            results["is_valid"] = False
            results["warnings"].append(f"Found {invalid_tenure} negative or null tenure values")

    # Categorical integrity checks
    if "Contract" in df.columns:
        valid_contracts = {"Month-to-month", "One year", "Two year"}
        invalid_contract_vals = set(df["Contract"].dropna().unique()) - valid_contracts
        if not invalid_contract_vals:
            results["passed_checks"].append("Categorical Check: Contract matches expected business domain values")
        else:
            results["is_valid"] = False
            results["warnings"].append(f"Unrecognized contract categories: {invalid_contract_vals}")

    if "InternetService" in df.columns:
        valid_internet = {"DSL", "Fiber optic", "No"}
        invalid_internet_vals = set(df["InternetService"].dropna().unique()) - valid_internet
        if not invalid_internet_vals:
            results["passed_checks"].append("Categorical Check: InternetService matches expected business domain values")
        else:
            results["is_valid"] = False
            results["warnings"].append(f"Unrecognized InternetService categories: {invalid_internet_vals}")

    # Audit metadata check
    audit_cols = ["_ingested_at", "_source_batch"]
    missing_audit = [c for c in audit_cols if c not in df.columns]
    if not missing_audit:
        results["passed_checks"].append("Lineage Audit: Metadata columns (_ingested_at, _source_batch) present")
    else:
        results["warnings"].append(f"Missing lakehouse audit metadata columns: {missing_audit}")

    # Pandera schema enforcement
    try:
        SilverTelcoSchema.validate(df, lazy=True)
        results["passed_checks"].append("Pandera Contract: SilverTelcoSchema validated successfully")
    except Exception as exc:
        results["is_valid"] = False
        results["warnings"].append(f"Pandera validation error: {exc}")

    # Null summary and type summary
    results["null_summary"] = df.isnull().sum().to_dict()
    results["type_summary"] = {col: str(dtype) for col, dtype in df.dtypes.items()}

    return results

