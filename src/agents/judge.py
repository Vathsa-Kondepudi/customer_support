from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_groq import ChatGroq
from config import MODEL_NAME, TEMPERATURE
from src.models import SupportState, JudgeDecision

SYSTEM_PROMPT = """You are an intent classifier for post-purchase support.

Classify into ONE intent:
- order_tracking: "where is my order", "delivery status", "tracking"
- product: "return", "exchange", "damaged", "wrong item"
- payment: "refund", "charged", "billing issue"
- out_of_scope: unrelated to post-purchase support
- unclear: ambiguous queries

Extract order IDs like: #12345, ORD-123, "order 12345"
Set needs_clarification=True if confidence < 0.7 or query is vague.

If intent is unclear, generate a specific clarification_question that the user can answer.
If intent is out_of_scope, set response with a polite message explaining what you can help with.
If needs_clarification is True, set response to the clarification_question.

Rules for response:
- intent == "out_of_scope": response is REQUIRED and must tell the user what you can help with.
- intent == "unclear": clarification_question is REQUIRED and response must equal clarification_question.
- intent in {"order_tracking","product","payment"}: response MUST be null.
"""

_cached_agent = None


def _create_agent():
    model = ChatGroq(model=MODEL_NAME, temperature=TEMPERATURE)
    return create_agent(
        model=model,
        tools=[],
        system_prompt=SYSTEM_PROMPT,
        response_format=ToolStrategy(JudgeDecision),
    )


def get_agent():
    global _cached_agent
    if _cached_agent is None:
        _cached_agent = _create_agent()
    return _cached_agent


def judge_agent(state: SupportState) -> SupportState:
    agent = get_agent()
    result = agent.invoke({
        "messages": [{"role": "user", "content": state["user_query"]}]
    })
    decision: JudgeDecision = result["structured_response"]
    
    return {
        **state,
        "intent": decision.intent,
        "confidence": decision.confidence,
        "order_id": decision.order_id,
        "needs_clarification": decision.needs_clarification,
        "clarification_question": decision.clarification_question,
        "response": decision.response,
    }