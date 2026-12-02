import pandas as pd
from src.retention.db import (
    init_db,
    log_campaign,
    get_customer_campaign_history,
    get_all_campaigns_df,
    get_connection
)


def test_init_db_creates_table(temp_db_path):
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='campaign_history'")
    table = cursor.fetchone()
    conn.close()

    assert table is not None
    assert table[0] == "campaign_history"


def test_log_campaign_and_retrieve(temp_db_path):
    rec_id = log_campaign(
        customer_id="TEST-001",
        churn_prob=0.85,
        risk_drivers="Month-to-month, High charges",
        incentive_offer="15% discount for 6 months",
        email_subject="Exclusive Account Offer",
        email_body="Dear Customer, we have a special discount for you.",
        channel="Email",
        status="Dispatched"
    )

    assert isinstance(rec_id, int)
    assert rec_id > 0

    history = get_customer_campaign_history("TEST-001")
    assert len(history) == 1
    assert history[0]["incentive_offer"] == "15% discount for 6 months"
    assert history[0]["email_subject"] == "Exclusive Account Offer"
    assert history[0]["recommended_channel"] == "Email"
    assert history[0]["status"] == "Dispatched"


def test_customer_campaign_history_ordering_and_filtering(temp_db_path):
    # Log two campaigns for customer 1
    log_campaign("CUST-1", 0.70, "driver1", "Offer 1", "Subject 1", "Body 1")
    log_campaign("CUST-1", 0.75, "driver2", "Offer 2 (Escalated)", "Subject 2", "Body 2")

    # Log one campaign for customer 2
    log_campaign("CUST-2", 0.60, "driver3", "Offer C2", "Subject C2", "Body C2")

    history_c1 = get_customer_campaign_history("CUST-1")
    assert len(history_c1) == 2
    # Newest campaign first
    assert history_c1[0]["incentive_offer"] == "Offer 2 (Escalated)"
    assert history_c1[1]["incentive_offer"] == "Offer 1"

    history_c2 = get_customer_campaign_history("CUST-2")
    assert len(history_c2) == 1
    assert history_c2[0]["incentive_offer"] == "Offer C2"

    history_unknown = get_customer_campaign_history("NONEXISTENT")
    assert history_unknown == []


def test_get_all_campaigns_df(temp_db_path):
    log_campaign("CUST-A", 0.8, "d1", "Offer A", "Sub A", "Body A")
    log_campaign("CUST-B", 0.5, "d2", "Offer B", "Sub B", "Body B")

    df = get_all_campaigns_df()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert "customer_id" in df.columns
    assert "churn_probability" in df.columns
    assert set(df["customer_id"].tolist()) == {"CUST-A", "CUST-B"}
