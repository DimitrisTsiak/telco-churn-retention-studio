import os
import json
import re
import pandas as pd
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from src.retention.prompts import SYSTEM_PROMPT, build_user_prompt, RetentionOfferSchema
from src.retention.db import get_customer_campaign_history


load_dotenv()

def format_email_body(text: str) -> str:
    """Format email body text to guarantee double line breaks between paragraphs."""
    if not text:
        return ""
    text = text.replace('\\n', '\n')
    text = re.sub(r'\n{3,}', '\n\n', text)
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    return "\n\n".join(lines)

class RetentionOfferGenerator:
    def __init__(self, api_key: str = None):
        if not api_key:
            try:
                api_key = st.secrets.get("GEMINI_API_KEY")
            except Exception:
                pass

        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if self.api_key and self.api_key != "your_gemini_api_key_here":
            self.client = genai.Client(api_key=self.api_key)
        else:
            self.client = None
            print("Warning: GEMINI_API_KEY is not configured or using default placeholder. Generator running in fallback mode.")
            
    def extract_top_shap_drivers(self, shap_explanation, feature_names: list, top_n: int = 3) -> list[str]:
        """Extract top N positive SHAP drivers contributing to churn risk for a specific instance."""
        values = shap_explanation.values
        top_indices = np.argsort(values)[::-1][:top_n]
        
        drivers = []
        for idx in top_indices:
            feat = feature_names[idx]
            val = values[idx]
            if val > 0:
                drivers.append(f"{feat} (increased risk by +{val:.2f})")
        
        if not drivers:
            drivers = ["Month-to-month contract commitment", "High monthly bill rate"]
            
        return drivers

    def generate_offer(self, customer_row: pd.Series, shap_explanation, feature_names: list) -> dict:
        """Generate a personalized retention offer using Gemini API or fallback model."""
        customer_id = str(customer_row.get('customerID', 'UNKNOWN'))
        tenure = int(customer_row.get('tenure', 0))
        monthly_charges = float(customer_row.get('MonthlyCharges', 0.0))
        contract = str(customer_row.get('Contract', 'Month-to-month'))
        internet_service = str(customer_row.get('InternetService', 'Fiber optic'))
        churn_prob = float(customer_row.get('ChurnProbability', 0.5))
        
        # Query past campaigns from SQLite database
        past_campaigns = get_customer_campaign_history(customer_id)
        top_drivers = self.extract_top_shap_drivers(shap_explanation, feature_names, top_n=3)
        user_prompt = build_user_prompt(customer_id, tenure, monthly_charges, contract, internet_service, churn_prob, top_drivers, past_campaigns)
        
        # Call Gemini API if client is available
        if self.client:
            try:
                response = self.client.models.generate_content(
                    model='gemini-3.5-flash-lite',
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type='application/json',
                        response_schema=RetentionOfferSchema,
                        temperature=0.3
                    )
                )
                result = json.loads(response.text)
                result['email_body'] = format_email_body(result.get('email_body', ''))
                return result
            except Exception as e:
                print(f"Error calling Gemini API: {e}. Falling back to default retention template.")
                
        # Default heuristic template if API key is not available
        if past_campaigns:
            raw_mock_body = f"Dear Customer,\n\nFollowing up on our previous communication regarding your {contract} plan, we want to make sure your account experience is completely seamless.\n\nWe have escalated your account benefits to include a 20% discount on your monthly bill for 6 months plus 6 months of complimentary TechSupport.\n\nSincerely,\nCustomer Retention Management"
            incentive = "20% discount for 6 months + 6 months free TechSupport (Escalated)"
            subject = f"Escalated Retention Upgrade - Account {customer_id}"
        else:
            raw_mock_body = f"Dear Customer,\n\nWe noticed you are currently on a {contract} plan and we want to ensure you are receiving the best possible service and value.\n\nTo thank you for your continued loyalty, we have applied an exclusive 15% discount to your monthly bill for the next 6 months, along with 3 months of complimentary VIP TechSupport.\n\nPlease let us know if you have any questions.\n\nSincerely,\nCustomer Retention Team"
            incentive = "15% discount on Monthly Charges for 6 months + 3 months free TechSupport"
            subject = f"Priority Plan Update - Account {customer_id}"
            
        return {
            "customer_id": customer_id,
            "churn_risk_level": f"High ({churn_prob:.1%})",
            "primary_risk_drivers": top_drivers,
            "incentive_offer": incentive,
            "email_subject": subject,
            "email_body": format_email_body(raw_mock_body),
            "recommended_channel": "Email"
        }
