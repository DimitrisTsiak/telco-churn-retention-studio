import pytest
import pandas as pd
from unittest.mock import MagicMock
from pydantic import ValidationError

from src.retention.generator import format_email_body, RetentionOfferGenerator
from src.retention.prompts import build_user_prompt, RetentionOfferSchema
from src.retention.db import log_campaign


def test_format_email_body():
    assert format_email_body("") == ""
    assert format_email_body(None) == ""

    # Escaped newlines and excessive whitespace
    raw_text = "Dear Customer,\\n\\nWe value your loyalty.\\n\\n\\n\\nSincerely,\\nTeam"
    formatted = format_email_body(raw_text)
    assert "\\n" not in formatted
    assert "\n\n\n" not in formatted
    assert formatted == "Dear Customer,\n\nWe value your loyalty.\n\nSincerely,\n\nTeam"


def test_extract_top_shap_drivers_positive(mock_shap_explanation):
    generator = RetentionOfferGenerator(api_key=None)
    generator.client = None
    explanation = mock_shap_explanation([0.35, -0.42, 0.81, 0.05])
    feature_names = ["tenure", "PaymentMethod", "MonthlyCharges", "Contract"]

    drivers = generator.extract_top_shap_drivers(explanation, feature_names, top_n=2)
    assert len(drivers) == 2
    # Highest positive driver first
    assert "MonthlyCharges (increased risk by +0.81)" in drivers[0]
    assert "tenure (increased risk by +0.35)" in drivers[1]


def test_extract_top_shap_drivers_fallback_when_no_positive(mock_shap_explanation):
    generator = RetentionOfferGenerator(api_key=None)
    generator.client = None
    explanation = mock_shap_explanation([-0.50, -0.20, 0.0])
    feature_names = ["tenure", "MonthlyCharges", "Contract"]

    drivers = generator.extract_top_shap_drivers(explanation, feature_names, top_n=3)
    # When no positive drivers exist, heuristic fallback drivers must be returned
    assert len(drivers) > 0
    assert "Month-to-month contract commitment" in drivers[0]


def test_build_user_prompt_structure():
    # Prompt without past campaigns
    prompt_no_hist = build_user_prompt(
        customer_id="CUST-101",
        tenure=12,
        monthly_charges=75.50,
        contract="Month-to-month",
        internet_service="Fiber optic",
        churn_prob=0.82,
        top_risk_drivers=["High charges (+0.50)"],
        past_campaigns=None
    )
    assert "CUST-101" in prompt_no_hist
    assert "$75.50" in prompt_no_hist
    assert "82.0%" in prompt_no_hist
    assert "High charges (+0.50)" in prompt_no_hist
    assert "Previous Campaign Outreach History" not in prompt_no_hist

    # Prompt with anti-fatigue history
    past_campaigns = [{
        "timestamp": "2026-10-01 10:00:00",
        "incentive_offer": "10% discount",
        "email_subject": "Special Offer"
    }]
    prompt_with_hist = build_user_prompt(
        customer_id="CUST-101",
        tenure=12,
        monthly_charges=75.50,
        contract="Month-to-month",
        internet_service="Fiber optic",
        churn_prob=0.82,
        top_risk_drivers=["High charges (+0.50)"],
        past_campaigns=past_campaigns
    )
    assert "Previous Campaign Outreach History" in prompt_with_hist
    assert "10% discount" in prompt_with_hist
    assert "Do NOT offer the exact same incentive" in prompt_with_hist


def test_retention_offer_schema_validation():
    valid_payload = {
        "customer_id": "CUST-999",
        "churn_risk_level": "High (85%)",
        "primary_risk_drivers": ["Month-to-month contract", "High monthly charges"],
        "incentive_offer": "15% discount for 6 months",
        "email_subject": "Special Plan Offer",
        "email_body": "Dear Customer,\n\nWe value your subscription.\n\nBest regards,\nRetention Team",
        "recommended_channel": "Email"
    }

    schema_obj = RetentionOfferSchema(**valid_payload)
    assert schema_obj.customer_id == "CUST-999"

    # Missing mandatory field
    invalid_payload = valid_payload.copy()
    del invalid_payload["incentive_offer"]
    with pytest.raises(ValidationError):
        RetentionOfferSchema(**invalid_payload)


def test_generator_fallback_mode_anti_fatigue(temp_db_path, mock_shap_explanation):
    generator = RetentionOfferGenerator(api_key=None)
    generator.client = None
    explanation = mock_shap_explanation([0.45, 0.20])
    feature_names = ["MonthlyCharges", "Contract"]

    customer_row = pd.Series({
        "customerID": "CUST-FATIGUE-TEST",
        "tenure": 5,
        "MonthlyCharges": 89.90,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "ChurnProbability": 0.88
    })

    # First offer: Standard fallback (15% discount)
    offer_initial = generator.generate_offer(customer_row, explanation, feature_names)
    assert "15% discount" in offer_initial["incentive_offer"]

    # Log campaign to history
    log_campaign(
        customer_id="CUST-FATIGUE-TEST",
        churn_prob=0.88,
        risk_drivers="MonthlyCharges",
        incentive_offer=offer_initial["incentive_offer"],
        email_subject=offer_initial["email_subject"],
        email_body=offer_initial["email_body"]
    )

    # Second offer: Escalated fallback (20% discount + TechSupport)
    offer_escalated = generator.generate_offer(customer_row, explanation, feature_names)
    assert "20% discount" in offer_escalated["incentive_offer"]
    assert "Escalated" in offer_escalated["incentive_offer"]


def test_generator_with_mocked_gemini_client(temp_db_path, mock_shap_explanation):
    generator = RetentionOfferGenerator(api_key=None)

    # Mock Gemini client response
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = '''{
        "customer_id": "CUST-AI",
        "churn_risk_level": "High (90%)",
        "primary_risk_drivers": ["Fiber optic service issues"],
        "incentive_offer": "15% bill credit for 6 months",
        "email_subject": "Personalized VIP Upgrade",
        "email_body": "Dear valued customer,\\n\\nWe have upgraded your line.\\n\\nSincerely,\\nTeam",
        "recommended_channel": "Email"
    }'''
    mock_client.models.generate_content.return_value = mock_response
    generator.client = mock_client

    explanation = mock_shap_explanation([0.5])
    feature_names = ["InternetService"]
    customer_row = pd.Series({"customerID": "CUST-AI", "tenure": 10, "MonthlyCharges": 70.0})

    result = generator.generate_offer(customer_row, explanation, feature_names)
    assert result["customer_id"] == "CUST-AI"
    assert result["incentive_offer"] == "15% bill credit for 6 months"
    assert "\\n" not in result["email_body"]
