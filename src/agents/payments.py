"""
Payments Agent
==============
Handles refunds, billing issues, and payment-related queries.
Uses tools to check payment status and process refunds.
"""

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from config import MODEL_NAME, TEMPERATURE
from src.models import SupportState


# ============== Mock Data ==============

REFUNDS_DB = {
    "12345": {
        "status": "processing",
        "amount": 79.99,
        "initiated_date": "January 12, 2026",
        "expected_completion": "January 19, 2026",
        "method": "Original payment method (Visa ****1234)",
    },
    "67890": {
        "status": "completed",
        "amount": 149.99,
        "completed_date": "January 8, 2026",
        "method": "Original payment method (PayPal)",
    },
}

PAYMENT_METHODS = ["Visa", "Mastercard", "American Express", "PayPal", "Apple Pay", "Google Pay", "Klarna", "Afterpay"]


# ============== Tools ==============

@tool
def get_refund_status(order_id: str) -> str:
    """
    Check the status of a refund for an order.
    Args:
        order_id: The order ID to check refund status for
    Returns:
        Current refund status, amount, and timeline
    """
    clean_id = order_id.replace("#", "").replace("ORD-", "").strip()
    if not clean_id:
        return "I need your order ID to check the refund status. Please share your order number."
    if clean_id in REFUNDS_DB:
        refund = REFUNDS_DB[clean_id]
        if refund["status"] == "processing":
            return f"""REFUND STATUS for Order #{clean_id}:
- Status: Processing
- Amount: ${refund['amount']:.2f}
- Initiated: {refund['initiated_date']}
- Expected completion: {refund['expected_completion']}
- Refund to: {refund['method']}"""
        else:
            return f"""REFUND STATUS for Order #{clean_id}:
- Status: Completed
- Amount: ${refund['amount']:.2f}
- Completed on: {refund['completed_date']}
- Refunded to: {refund['method']}"""
    else:
        return f"No refund found for Order #{clean_id}. If you've requested a refund recently, it may take 24-48 hours to appear in our system."


@tool
def check_payment_method(method_type: str) -> str:
    """
    Get information about supported payment methods.
    Args:
        method_type: Type of payment method to inquire about (e.g., "credit card", "PayPal")
    Returns:
        Information about the payment method and any relevant policies
    """
    method_lower = method_type.lower()
    info = {
        "credit card": "We accept Visa, Mastercard, and American Express. All transactions are secured with 256-bit encryption.",
        "paypal": "PayPal is accepted. Refunds to PayPal typically process within 3-5 business days.",
        "apple pay": "Apple Pay is accepted on our mobile app and website. Same refund timeline as credit cards.",
        "google pay": "Google Pay is accepted on our mobile app and website. Same refund timeline as credit cards.",
        "klarna": "Klarna Buy Now Pay Later is available for orders over $35. Refunds adjust your payment plan automatically.",
        "afterpay": "Afterpay is available for orders between $35-$1000. Refunds adjust your remaining installments.",
    }
    for key, value in info.items():
        if key in method_lower or method_lower in key:
            return value
    return f"Supported payment methods: {', '.join(PAYMENT_METHODS)}. All refunds are processed to the original payment method."


@tool
def initiate_refund(order_id: str, reason: str, amount: float = None) -> str:
    """
    Start the refund process for an order.
    Args:
        order_id: The order ID to refund
        reason: Reason for the refund request
        amount: Optional specific amount (for partial refunds). If not provided, full refund is assumed.
    Returns:
        Refund confirmation and timeline
    """
    clean_id = order_id.replace("#", "").replace("ORD-", "").strip()
    if not clean_id:
        return "I need your order ID to initiate a refund. Please share your order number."
    refund_id = f"REF-{clean_id}-001"
    refund_type = "Full refund" if amount is None else f"Partial refund (${amount:.2f})"
    return f"""REFUND INITIATED
- Refund ID: {refund_id}
- Order: #{clean_id}
- Type: {refund_type}
- Reason: {reason}

TIMELINE:
- Processing time: 5-7 business days
- Refund will appear on your original payment method
- You'll receive email confirmation once processed
Keep your Refund ID ({refund_id}) for reference."""


@tool
def report_billing_issue(order_id: str, issue_type: str, description: str) -> str:
    """
    Report a billing issue such as double charge or incorrect amount.
    Args:
        order_id: The order ID with the billing issue
        issue_type: Type of issue (e.g., "double charge", "wrong amount")
        description: Detailed description of the issue
    Returns:
        Case number and resolution timeline
    """
    clean_id = order_id.replace("#", "").replace("ORD-", "").strip()
    if not clean_id:
        return "I need your order ID to report a billing issue. Please share your order number."
    case_id = f"BIL-{clean_id}-001"
    urgency = "HIGH PRIORITY" if "double" in issue_type.lower() else "Standard"
    return f"""BILLING ISSUE REPORTED
- Case ID: {case_id}
- Priority: {urgency}
- Order: #{clean_id}
- Issue: {issue_type}
- Details: {description}

RESOLUTION:
- {urgency} cases are reviewed within 24 hours
- If a duplicate charge is confirmed, refund will be processed immediately
- You'll receive email updates on your case
For double charges: The erroneous charge will be reversed within 24-48 hours once confirmed."""




PAYMENTS_AGENT_PROMPT = """You are a knowledgeable customer support agent specializing in payments, refunds, and billing.

Your role:
1. Help customers check refund status
2. Process refund requests
3. Resolve billing issues (double charges, wrong amounts)
4. Answer questions about payment methods

Always use the available tools to:
- Look up refund status before providing information
- Properly initiate refunds with reason
- Report billing issues with full details

If the customer asks for a refund but no order ID is provided, ask for the order ID
before calling initiate_refund.

Be clear about timelines - customers are often anxious about their money.
Reassure them and provide specific dates/timeframes when possible.
For billing issues, acknowledge the frustration and prioritize resolution.
"""


_cached_agent = None

def _create_agent():
    """Create the Payments agent."""
    model = ChatGroq(model=MODEL_NAME, temperature=TEMPERATURE)
    
    return create_agent(
        model=model,
        tools=[get_refund_status, check_payment_method, initiate_refund, report_billing_issue],
        system_prompt=PAYMENTS_AGENT_PROMPT,
    )


def get_agent():
    """Get or create cached agent instance."""
    global _cached_agent
    if _cached_agent is None:
        _cached_agent = _create_agent()
    return _cached_agent


def payments_agent(state: SupportState) -> SupportState:
    """Handle payment and refund queries."""
    agent = get_agent()
    context = state["user_query"]
    if state.get("order_id"):
        context = f"[Customer's order ID: {state['order_id']}]\n\nCustomer query: {state['user_query']}"
    result = agent.invoke({
        "messages": [{"role": "user", "content": context}]
    })
    response = result["messages"][-1].content
    return {
        **state,
        "response": response,
    }
