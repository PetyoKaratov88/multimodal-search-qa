"""LangGraph agent state definition."""

from typing import Any
from typing_extensions import TypedDict


class RetrievedChunk(TypedDict):
    """A single retrieved result from vector search."""
    content: str
    metadata: dict
    distance: float
    id: str
    source_type: str  # "text" or "image"
    image_path: str | None


class ToolCall(TypedDict):
    """Record of a single MCP tool invocation."""
    tool_name: str
    arguments: dict
    result: Any  # parsed JSON from MCP tool response
    reasoning: str  # why the agent chose this tool


class StepRecord(TypedDict):
    """Execution trace entry displayed in the UI right panel."""
    node: str
    action: str
    detail: Any
    timestamp: float


class ConversationAttachment(TypedDict):
    """A file attached to the conversation (not stored in permanent DB)."""
    content: str  # Text content (empty for images)
    metadata: dict
    image_path: str | None
    doc_type: str  # "text" or "image"


class AgentState(TypedDict):
    """Full state flowing through the LangGraph agent."""
    query: str
    intent: dict  # {"modalities": [...], "search_terms": [...], "refined_query": str}
    # Retrieved evidence (populated by MCP tool calls)
    text_results: list[RetrievedChunk]
    image_results: list[RetrievedChunk]
    reranked_results: list[RetrievedChunk]
    # Tool tracking
    tool_calls: list[ToolCall]  # history of MCP tool invocations
    tool_iteration: int  # current tool loop iteration
    max_tool_iterations: int  # max tool calls before forced synthesis
    # Answer
    answer: str
    citations: list[dict]
    hallucination_score: float  # 0.0 = fully grounded, 1.0 = fully fabricated
    iteration: int  # hallucination retry iteration
    max_iterations: int  # max hallucination retries
    # Execution trace
    steps: list[StepRecord]
    messages: list  # chat history
    conversation_context: list[ConversationAttachment]
    error: str | None
