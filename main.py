"""
Customer Support Multi-Agent System
====================================
Pure Python router that orchestrates LangChain agents for post-purchase support.

Architecture:
- Judge Agent: Classifies intent using ToolStrategy for structured output
- Order Tracking Agent: Uses lookup_order_details tool
- Product Agent: Uses return policy, eligibility, and damage reporting tools
- Payments Agent: Uses refund status, payment method, and billing tools
"""
from src.models import SupportState
from src.agents import (
    judge_agent,
    order_tracking_agent,
    product_agent,
    payments_agent,
)

# ============== Pure Python Router ==============

def route_and_execute(state: SupportState) -> SupportState:
    """Route to the correct agent using plain Python."""
    judged = judge_agent(state)

    if judged.get("needs_clarification"):
        return judged

    intent = judged.get("intent")

    if intent == "order_tracking":
        return order_tracking_agent(judged)
    if intent == "product":
        return product_agent(judged)
    if intent == "payment":
        return payments_agent(judged)

    return judged


def run_cli():
    """Run the interactive CLI."""
    print("Customer Support Assistant")
    print("Type 'quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        if not user_input:
            continue
        
        initial_state: SupportState = {
            "user_query": user_input,
            "intent": None,
            "confidence": None,
            "order_id": None,
            "needs_clarification": False,
            "clarification_question": None,
            "response": None,
            "conversation_history": [],
        }
        
        try:
            result = route_and_execute(initial_state)
            response = result.get("response") or "No response generated."
            print(f"Agent: {response}\n")
        except Exception as e:
            print(f"Error: {e}")
            print("Please try again or check your API key.\n")


if __name__ == "__main__":
    run_cli()
