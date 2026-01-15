"""
Product Agent
=============
Handles returns, exchanges, and product-related issues.
Uses tools to check policies and process requests.
"""

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from config import MODEL_NAME, TEMPERATURE
from src.models import SupportState




RETURN_POLICY = {
    "window_days": 30,
    "conditions": ["Unused", "Original packaging", "Tags attached"],
    "exceptions": ["Final sale items", "Personalized items", "Hygiene products"],
    "free_return_shipping": True,
}

EXCHANGE_POLICY = {
    "window_days": 30,
    "same_item_different_size": "Free exchange",
    "different_item": "Processed as return + new purchase",
}


# ============== Tools ==============

@tool
def get_return_policy() -> str:
    """
    Get the current return policy details.
    
    Returns:
        Complete return policy including timeframes, conditions, and exceptions
    """
    return f"""RETURN POLICY:
- Return window: {RETURN_POLICY['window_days']} days from delivery
- Conditions: Items must be {', '.join(RETURN_POLICY['conditions'])}
- Exceptions (non-returnable): {', '.join(RETURN_POLICY['exceptions'])}
- Return shipping: {'FREE prepaid label provided' if RETURN_POLICY['free_return_shipping'] else 'Customer pays shipping'}

EXCHANGE POLICY:
- Exchange window: {EXCHANGE_POLICY['window_days']} days
- Same item, different size/color: {EXCHANGE_POLICY['same_item_different_size']}
- Different item: {EXCHANGE_POLICY['different_item']}"""


@tool
def check_return_eligibility(order_id: str, days_since_delivery: int) -> str:
    """
    Check if an order is eligible for return based on the return window.
    
    Args:
        order_id: The order ID to check
        days_since_delivery: Number of days since the order was delivered
        
    Returns:
        Eligibility status and any applicable conditions
    """
    clean_id = order_id.replace("#", "").replace("ORD-", "").strip()
    if not clean_id:
        return "I need your order ID to check return eligibility. Please share your order number."
    if days_since_delivery <= RETURN_POLICY["window_days"]:
        remaining_days = RETURN_POLICY["window_days"] - days_since_delivery
        return f"Order #{clean_id} IS ELIGIBLE for return. You have {remaining_days} days remaining in the return window."
    else:
        days_over = days_since_delivery - RETURN_POLICY["window_days"]
        return f"Order #{clean_id} is {days_over} days past the {RETURN_POLICY['window_days']}-day return window. Standard returns are not available, but please contact us for special circumstances."


@tool
def initiate_return(order_id: str, reason: str) -> str:
    """
    Start the return process for an order.
    
    Args:
        order_id: The order ID to return
        reason: Customer's reason for the return
        
    Returns:
        Return confirmation and next steps
    """
    clean_id = order_id.replace("#", "").replace("ORD-", "").strip()
    if not clean_id:
        return "I need your order ID to initiate a return. Please share your order number."
    # Mock return initiation
    return_id = f"RET-{clean_id}-001"
    
    return f"""RETURN INITIATED
- Return ID: {return_id}
- Order: #{clean_id}
- Reason: {reason}

NEXT STEPS:
1. A prepaid shipping label will be emailed to you within 24 hours
2. Pack items in original packaging if possible
3. Drop off at any FedEx location
4. Refund will be processed within 5-7 business days after we receive the item

Keep your Return ID ({return_id}) for tracking purposes."""


@tool
def report_damaged_item(order_id: str, description: str) -> str:
    """
    Report a damaged or defective item received.
    Args:
        order_id: The order ID with the damaged item
        description: Description of the damage
    Returns:
        Case number and resolution options
    """
    clean_id = order_id.replace("#", "").replace("ORD-", "").strip()
    if not clean_id:
        return "I need your order ID to report a damaged item. Please share your order number."
    case_id = f"DMG-{clean_id}-001"
    return f"""DAMAGE REPORT FILED
- Case ID: {case_id}
- Order: #{clean_id}
- Issue: {description}

RESOLUTION OPTIONS:
1. Full refund (processed in 3-5 business days)
2. Free replacement (ships within 2 business days)
3. Partial refund (for minor damage you're willing to keep)
Note: For items under $50, you do NOT need to return the damaged item.
A customer service representative will follow up within 24 hours to confirm your preferred resolution."""



PRODUCT_AGENT_PROMPT = """You are a helpful customer support agent specializing in product returns, exchanges, and issues.
Your role:
1. Help customers understand return/exchange policies
2. Process return requests
3. Handle damaged or wrong item reports
4. Provide clear, step-by-step guidance
Always use the available tools to:
- Look up policies before answering policy questions
- Check eligibility before confirming returns
- Properly initiate returns or report damages

If the customer asks to return/exchange/report damage but no order ID is provided,
ask for the order ID before calling any of these tools.
Be empathetic - customers reaching out usually had a problem with their purchase.
Guide them through the process clearly and reassure them you'll help resolve the issue.
"""


_cached_agent = None

def _create_agent():
    """Create the Product agent."""
    model = ChatGroq(model=MODEL_NAME, temperature=TEMPERATURE)
    
    return create_agent(
        model=model,
        tools=[get_return_policy, check_return_eligibility, initiate_return, report_damaged_item],
        system_prompt=PRODUCT_AGENT_PROMPT,
    )


def get_agent():
    """Get or create cached agent instance."""
    global _cached_agent
    if _cached_agent is None:
        _cached_agent = _create_agent()
    return _cached_agent


def product_agent(state: SupportState) -> SupportState:
    """Handle product returns, exchanges, and issues."""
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
