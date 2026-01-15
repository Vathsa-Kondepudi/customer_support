from typing import Optional, Literal, TypedDict
from pydantic import BaseModel, Field


IntentType = Literal["order_tracking", "product", "payment", "out_of_scope", "unclear"]

class JudgeDecision(BaseModel):
    """Structured output from the Judge agent."""

    intent: IntentType
    confidence: float = Field(ge=0.0, le=1.0)
    order_id: Optional[str] = None
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    response: Optional[str] = None
    reasoning: str


class SupportState(TypedDict):
    """Shared state passed between agent calls."""

    user_query: str
    intent: Optional[IntentType]
    confidence: Optional[float]
    order_id: Optional[str]
    needs_clarification: bool
    clarification_question: Optional[str]
    response: Optional[str]
    conversation_history: list[str]
