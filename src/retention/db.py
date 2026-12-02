import sqlite3
import os
import datetime
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(BASE_DIR, "data", "campaigns.db")

def get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize the campaign_history table if it does not exist."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS campaign_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            churn_probability REAL NOT NULL,
            primary_risk_drivers TEXT,
            incentive_offer TEXT NOT NULL,
            email_subject TEXT NOT NULL,
            email_body TEXT NOT NULL,
            recommended_channel TEXT DEFAULT 'Email',
            status TEXT DEFAULT 'Dispatched'
        )
    """)
    conn.commit()
    conn.close()

def log_campaign(customer_id: str, churn_prob: float, risk_drivers: str, 
                 incentive_offer: str, email_subject: str, email_body: str, 
                 channel: str = "Email", status: str = "Dispatched") -> int:
    """Log a dispatched retention campaign record into the database."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    cursor.execute("""
        INSERT INTO campaign_history 
        (timestamp, customer_id, churn_probability, primary_risk_drivers, incentive_offer, email_subject, email_body, recommended_channel, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (timestamp, customer_id, churn_prob, risk_drivers, incentive_offer, email_subject, email_body, channel, status))
    
    record_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return record_id

def get_customer_campaign_history(customer_id: str) -> list[dict]:
    """Retrieve all past campaign records for a specific customer."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT timestamp, incentive_offer, email_subject, recommended_channel, status
        FROM campaign_history
        WHERE customer_id = ?
        ORDER BY id DESC
    """, (customer_id,))
    
    rows = cursor.fetchall()
    conn.close()
    
    return [dict(row) for row in rows]

def get_all_campaigns_df() -> pd.DataFrame:
    """Retrieve all campaign records as a pandas DataFrame."""
    init_db()
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM campaign_history ORDER BY id DESC", conn)
    conn.close()
    return df
