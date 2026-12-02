from pydantic import BaseModel, Field

class RetentionOfferSchema(BaseModel):
    customer_id: str = Field(description="Unique customer identifier")
    churn_risk_level: str = Field(description="High, Medium, or Low churn risk status with probability percentage")
    primary_risk_drivers: list[str] = Field(description="Top 2-3 contributing SHAP risk factors")
    incentive_offer: str = Field(description="Specific authorized incentive offer (max 15-20% discount or free feature)")
    email_subject: str = Field(description="Personalized email subject line")
    email_body: str = Field(description="Empathetic, professional email copy directly addressing customer risk drivers. Separate paragraphs and greetings with double newlines (\\n\\n).")
    recommended_channel: str = Field(description="Best communication channel: Email, SMS, or Phone Call")

SYSTEM_PROMPT = """You are an expert Customer Retention Officer at a telecommunications company. 
Your objective is to generate hyper-personalized retention offers and communication copy for accounts flagged at high risk of cancellation.

Business Rules & Constraints:
1. Max Authorized Discount: 15% to 20% on monthly charges for a 6-month commitment.
2. Max Service Upgrade: 1 free add-on feature (e.g., 3 months free TechSupport or OnlineSecurity).
3. Tone: Professional, empathetic, transparent, and solution-focused.
4. Direct Addressing: Address the top SHAP risk drivers explicitly without sounding algorithmic. If high monthly charges are the issue, highlight value or offer a price reduction. If lack of support is the issue, offer free priority support.
5. Email Structure: Separate salutation, main paragraphs, bullet points/offers, and sign-off with clear double line breaks (\\n\\n) to ensure proper email paragraph formatting.
6. Campaign Fatigue Avoidance: If past campaigns exist for this account, do NOT repeat the exact same offer or subject line. Escalate or propose a different feature/discount incentive.
"""

def build_user_prompt(customer_id: str, tenure: int, monthly_charges: float, 
                      contract: str, internet_service: str, churn_prob: float, 
                      top_risk_drivers: list[str], past_campaigns: list[dict] = None) -> str:
    drivers_str = "\n".join([f"- {driver}" for driver in top_risk_drivers])
    
    history_block = ""
    if past_campaigns:
        history_items = []
        for c in past_campaigns:
            history_items.append(f"  - Date: {c.get('timestamp')} | Previous Offer: '{c.get('incentive_offer')}' | Subject: '{c.get('email_subject')}'")
        history_str = "\n".join(history_items)
        history_block = f"""
Previous Campaign Outreach History for this Account:
{history_str}

CRITICAL: This customer has already received previous retention offers listed above. Do NOT offer the exact same incentive or use the same subject line. Provide a fresh or escalated proposal according to company rules.
"""

    return f"""Customer Profile:
- Customer ID: {customer_id}
- Account Tenure: {tenure} months
- Current Monthly Charges: ${monthly_charges:.2f}
- Contract Type: {contract}
- Internet Service: {internet_service}

Model Churn Assessment:
- Predicted Churn Probability: {churn_prob:.1%}

Top SHAP Risk Factors Contributing to Flight Risk:
{drivers_str}
{history_block}
Task:
Generate a structured retention campaign offer and personalized customer email targeting this account according to company guardrails and past campaign history.
Ensure the email_body field includes clear double line breaks between paragraphs, greetings, and closing signatures.
"""
