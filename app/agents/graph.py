"""LangGraph StateGraph construction for the multimodal search agent.

New architecture with MCP tools:

    interpret_query → [general] → direct_answer → END
                    → [needs_docs] → react_agent (MCP tool loop)
                    → synthesize_answer → evaluate_hallucination
                    → [retry → react_agent] | [done → END]

The react_agent node is the key change: instead of hardcoded retrieve_text /
retrieve_images / rerank nodes, the LLM autonomously decides which MCP tools
to call, how many times, and when it has enough evidence.
"""

from langgraph.graph import StateGraph, END

from app.agents.state import AgentState
from app.agents.nodes import (
    interpret_query,
    direct_answer,
    react_agent,
    synthesize_answer,
    evaluate_hallucination,
    route_after_intent,
    should_continue,
)
from app.config import MAX_ITERATIONS


def build_graph():
    """Build and compile the multimodal search agent graph."""
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("interpret_query", interpret_query)
    graph.add_node("direct_answer", direct_answer)
    graph.add_node("react_agent", react_agent)
    graph.add_node("synthesize_answer", synthesize_answer)
    graph.add_node("evaluate_hallucination", evaluate_hallucination)

    # Entry point
    graph.set_entry_point("interpret_query")

    # After intent: route to direct answer or MCP tool loop
    graph.add_conditional_edges(
        "interpret_query",
        route_after_intent,
        {
            "direct_answer": "direct_answer",
            "react_agent": "react_agent",
        },
    )

    # Direct answer → END
    graph.add_edge("direct_answer", END)

    # ReACT agent → synthesize from collected evidence
    graph.add_edge("react_agent", "synthesize_answer")

    # Synthesize → hallucination check
    graph.add_edge("synthesize_answer", "evaluate_hallucination")

    # Hallucination check: retry (back to react_agent) or done
    graph.add_conditional_edges(
        "evaluate_hallucination",
        should_continue,
        {
            "retry": "react_agent",
            "done": END,
        },
    )

    return graph.compile()


def create_initial_state(
    query: str,
    messages: list | None = None,
    conversation_context: list | None = None,
) -> AgentState:
    """Create the initial state for a new query."""
    return AgentState(
        query=query,
        intent={},
        text_results=[],
        image_results=[],
        reranked_results=[],
        tool_calls=[],
        tool_iteration=0,
        max_tool_iterations=6,
        answer="",
        citations=[],
        hallucination_score=1.0,
        iteration=0,
        max_iterations=MAX_ITERATIONS,
        steps=[],
        messages=messages or [],
        conversation_context=conversation_context or [],
        error=None,
    )
