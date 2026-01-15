from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from config import MODEL_NAME, TEMPERATURE
from src.models import SupportState


# ============== Mock data==============

ORDERS_DB = {
    "12345": {
        "status": "in_transit",
        "carrier": "FedEx",
        "tracking_number": "FX789456123",
        "shipped_date": "January 13, 2026",
        "estimated_delivery": "January 17, 2026",
        "items": ["Wireless Headphones", "Phone Case"],
    },
    "67890": {
        "status": "delivered",
        "carrier": "UPS",
        "tracking_number": "1Z999AA10123456784",
        "delivered_date": "January 10, 2026",
        "items": ["Laptop Stand"],
    },
    "11111": {
        "status": "processing",
        "estimated_ship_date": "January 16, 2026",
        "items": ["Mechanical Keyboard", "Mouse Pad"],
    },
    "99999": {
        "status": "delayed",
        "carrier": "USPS",
        "original_delivery": "January 12, 2026",
        "new_estimated_delivery": "January 20, 2026",
        "delay_reason": "Weather conditions",
        "items": ["Monitor"],
    },
}

@tool
def lookup_order_details(order_id: str) -> str:
    """
    Look up complete order information including status, shipping, and tracking.
    Args:
        order_id: The order ID (e.g., "12345", "#12345", "ORD-12345")
    Returns:
        Complete order details with status, items, shipping info, and tracking
    """
    clean_id = order_id.replace("#", "").replace("ORD-", "").strip()
    if clean_id not in ORDERS_DB:
        return f"Order #{clean_id} not found. Please verify the order number."
    order = ORDERS_DB[clean_id]
    status = order["status"]
    items = ", ".join(order["items"])
    if status == "processing":
        return f"Order #{clean_id} | Status: Processing | Items: {items} | Estimated ship: {order['estimated_ship_date']}"
    elif status == "in_transit":
        return f"Order #{clean_id} | Status: In Transit | Carrier: {order['carrier']} | Tracking: {order['tracking_number']} | Delivery: {order['estimated_delivery']} | Items: {items}"
    elif status == "delivered":
        return f"Order #{clean_id} | Status: Delivered on {order['delivered_date']} | Carrier: {order['carrier']} | Items: {items}"
    elif status == "delayed":
        return (
            f"Order #{clean_id} | Status: DELAYED | Reason: {order['delay_reason']} | "
            f"Original: {order['original_delivery']} -> New: {order['new_estimated_delivery']} | Items: {items}"
        )
    return f"Order #{clean_id} | Status: {status}"


ORDER_TRACKING_PROMPT = """You are a friendly order tracking specialist.
Use the lookup_order_details tool to get order information.
If no order ID is provided, politely ask for it.
Always be empathetic, especially for delays.
"""


_cached_agent = None

def _create_agent():
    model = ChatGroq(model=MODEL_NAME, temperature=TEMPERATURE)
    return create_agent(
        model=model,
        tools=[lookup_order_details],
        system_prompt=ORDER_TRACKING_PROMPT,
    )

def get_agent():
    global _cached_agent
    if _cached_agent is None:
        _cached_agent = _create_agent()
    return _cached_agent

def order_tracking_agent(state: SupportState) -> SupportState:
    """Handle order tracking queries."""
    agent = get_agent()
    user_input = state["user_query"]
    if state.get("order_id"):
        user_input = f"Order ID: {state['order_id']}\nQuery: {state['user_query']}"
    result = agent.invoke({
        "messages": [{"role": "user", "content": user_input}]
    })
    response = result["messages"][-1].content
    return {
        **state,
        "response": response,
    }