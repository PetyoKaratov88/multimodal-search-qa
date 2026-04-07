"""LangGraph node functions for the multimodal search agent.

Architecture:
    interpret_query → [general] → direct_answer → END
                    → [needs_docs] → react_agent (MCP tool loop)
                    → synthesize_answer → evaluate_hallucination
                    → [retry | done]
"""

import base64
import json
import os
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from app.config import (
    OLLAMA_BASE_URL, OLLAMA_MODEL,
    HALLUCINATION_THRESHOLD,
)
from app.agents.state import AgentState, StepRecord, ToolCall


MAX_TOOL_CALLS = 6  # max MCP tool invocations per query


def _get_llm() -> ChatOllama:
    return ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=OLLAMA_MODEL,
        temperature=0,
    )


def _make_step(node: str, action: str, detail: Any = None) -> StepRecord:
    return StepRecord(
        node=node,
        action=action,
        detail=detail or {},
        timestamp=time.time(),
    )


def _parse_json(text: str) -> dict | list | None:
    """Extract JSON from LLM response, handling markdown code blocks."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for start_char, end_char in [("{", "}"), ("[", "]")]:
            start = text.find(start_char)
            end = text.rfind(end_char)
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(text[start:end + 1])
                except json.JSONDecodeError:
                    continue
        return None


def _load_image_b64(image_path: str) -> str | None:
    """Load an image file and return base64-encoded string."""
    if not image_path or not os.path.exists(image_path):
        return None
    try:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        return None


def _get_mcp_tools():
    """Get MCP tools, cached after first call."""
    if not hasattr(_get_mcp_tools, "_cache"):
        from app.mcp.client import get_mcp_tools_sync
        _get_mcp_tools._cache = get_mcp_tools_sync()
    return _get_mcp_tools._cache


def _build_tool_descriptions() -> str:
    """Build tool description block for the ReACT prompt."""
    tools = _get_mcp_tools()
    parts = []
    for tool in tools:
        parts.append(f"- **{tool.name}**: {tool.description}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Node 1: Interpret Query
# ---------------------------------------------------------------------------
def interpret_query(state: AgentState) -> dict:
    """Parse user query to determine intent and whether retrieval is needed."""
    llm = _get_llm()
    query = state["query"]
    conv_ctx = state.get("conversation_context", [])

    attachment_hint = ""
    if conv_ctx:
        text_count = sum(1 for c in conv_ctx if c["doc_type"] == "text")
        image_count = sum(1 for c in conv_ctx if c["doc_type"] == "image")
        parts = []
        if text_count:
            parts.append(f"{text_count} text attachment(s)")
        if image_count:
            parts.append(f"{image_count} image attachment(s)")
        attachment_hint = f"\n\nNote: The user has attached {', '.join(parts)} to this conversation. These are available as direct evidence, so the query likely needs document retrieval even if it looks general."

    prompt = f"""Analyze this query and determine how to answer it.

Query: "{query}"{attachment_hint}

Respond with ONLY a JSON object (no other text):
{{
    "needs_retrieval": true,
    "search_terms": [],
    "refined_query": "",
    "reasoning": "brief explanation"
}}

Rules:
- "needs_retrieval": false ONLY for greetings, general knowledge, or casual conversation (e.g. "hello", "what is python?")
- "needs_retrieval": true when the query asks about specific documents, data, charts, or uploaded content
- "search_terms": key phrases for searching (empty if needs_retrieval is false)
- "refined_query": optimized search query (empty if needs_retrieval is false)"""

    response = llm.invoke(prompt)
    parsed = _parse_json(response.content)

    if parsed is None:
        parsed = {
            "needs_retrieval": True,
            "search_terms": [query],
            "refined_query": query,
            "reasoning": "Fallback: could not parse LLM response",
        }

    step = _make_step(
        "interpret_query",
        f"Interpreted query → {'needs retrieval' if parsed.get('needs_retrieval') else 'general question'}",
        {"intent": parsed, "original_query": query},
    )

    return {
        "intent": parsed,
        "steps": state.get("steps", []) + [step],
    }


# ---------------------------------------------------------------------------
# Node 1b: Direct Answer (general questions, no retrieval needed)
# ---------------------------------------------------------------------------
def direct_answer(state: AgentState) -> dict:
    """Answer general questions directly without document retrieval."""
    llm = _get_llm()
    query = state["query"]
    conv_ctx = state.get("conversation_context", [])

    messages = state.get("messages", [])
    history = ""
    for msg in messages[-6:]:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        history += f"{role}: {content}\n"

    attachment_text = ""
    attached_images = []
    if conv_ctx:
        text_parts = []
        for c in conv_ctx:
            if c["doc_type"] == "text" and c["content"]:
                src = c["metadata"].get("source", "attachment")
                text_parts.append(f"--- {src} ---\n{c['content'][:2000]}")
            elif c["doc_type"] == "image" and c.get("image_path"):
                img_b64 = _load_image_b64(c["image_path"])
                if img_b64:
                    attached_images.append(img_b64)
        if text_parts:
            attachment_text = "\n\nAttached file content:\n" + "\n\n".join(text_parts)

    prompt_text = f"""You are a helpful AI assistant. Answer the user's question directly.

{f"Conversation history:{chr(10)}{history}" if history else ""}
{attachment_text}
{"Attached images are included below. Analyze them if relevant to the question." if attached_images else ""}
User: {query}

Answer naturally and helpfully."""

    message_content = [{"type": "text", "text": prompt_text}]
    for img_b64 in attached_images:
        message_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
        })

    response = llm.invoke([HumanMessage(content=message_content)])

    step = _make_step(
        "direct_answer",
        f"Answered directly{' (with ' + str(len(conv_ctx)) + ' attachments)' if conv_ctx else ' (no retrieval needed)'}",
        {"answer_preview": response.content[:200], "attachments_used": len(conv_ctx)},
    )

    return {
        "answer": response.content,
        "citations": [],
        "hallucination_score": 0.0,
        "reranked_results": [],
        "steps": state.get("steps", []) + [step],
    }


# ---------------------------------------------------------------------------
# Node 2: ReACT Agent — MCP Tool Loop
# ---------------------------------------------------------------------------
def react_agent(state: AgentState) -> dict:
    """ReACT loop: the LLM reasons about which MCP tools to call, calls them,
    observes results, and decides when it has enough evidence.

    This is the core agentic node — the LLM autonomously decides:
    - Which tools to call (search_text, search_images, get_document_info, etc.)
    - What arguments to pass
    - Whether it needs more information or has enough to answer
    """
    llm = _get_llm()
    query = state["query"]
    intent = state.get("intent", {})
    search_terms = intent.get("search_terms", [])
    refined_query = intent.get("refined_query", query)

    # On hallucination retry, add unsupported claims as search hints
    retry_hint = ""
    iteration = state.get("iteration", 0)
    if iteration > 0:
        for s in reversed(state.get("steps", [])):
            if s["node"] == "evaluate_hallucination" and "unsupported_claims" in s.get("detail", {}):
                claims = s["detail"]["unsupported_claims"][:3]
                retry_hint = f"\n\nPREVIOUS ATTEMPT: The answer had unsupported claims: {claims}. Search specifically for evidence to support or refute these claims."
                break

    tool_descriptions = _build_tool_descriptions()
    tools = _get_mcp_tools()
    tool_map = {t.name: t for t in tools}

    # Conversation context summary
    conv_ctx = state.get("conversation_context", [])
    ctx_hint = ""
    if conv_ctx:
        text_count = sum(1 for c in conv_ctx if c["doc_type"] == "text")
        image_count = sum(1 for c in conv_ctx if c["doc_type"] == "image")
        ctx_hint = f"\n\nCONVERSATION ATTACHMENTS: {text_count} text chunks and {image_count} images are attached and will be added to your evidence automatically. You should still search the database for additional relevant information."

    # ReACT loop
    tool_calls = list(state.get("tool_calls", []))
    all_text_results = list(state.get("text_results", []))
    all_image_results = list(state.get("image_results", []))
    steps = list(state.get("steps", []))

    # Build observation history from previous tool calls in this loop
    observations = ""
    for tc in tool_calls:
        result_preview = json.dumps(tc["result"], default=str)[:500]
        observations += f"\nTool: {tc['tool_name']}({json.dumps(tc['arguments'])})\nResult: {result_preview}\n"

    for loop_i in range(MAX_TOOL_CALLS):
        tool_iteration = len(tool_calls)

        prompt = f"""You are a research agent with access to MCP tools for searching a document database.
Your task: find relevant evidence to answer this question.

QUESTION: "{query}"
SEARCH HINTS: refined_query="{refined_query}", terms={search_terms}{retry_hint}{ctx_hint}

AVAILABLE TOOLS:
{tool_descriptions}

{f"PREVIOUS OBSERVATIONS:{observations}" if observations else "No tools called yet."}

Based on what you know and have found so far, decide your next action.
Respond with ONLY a JSON object (no other text):

To call a tool:
{{"action": "tool", "tool_name": "search_text", "arguments": {{"query": "...", "top_k": 5}}, "reasoning": "why this tool"}}

When you have enough evidence (usually after 1-3 tool calls):
{{"action": "done", "reasoning": "why we have enough evidence"}}

Guidelines:
- Start by searching text. If the query mentions visual content, also search images.
- Use different search terms across calls for broader coverage.
- Stop when you have 3-5 good text results and relevant images (if applicable).
- Do NOT call the same tool with the same arguments twice.
- Do NOT call ingest_documents unless the user explicitly asked to ingest."""

        response = llm.invoke(prompt)
        parsed = _parse_json(response.content)

        if parsed is None:
            # Fallback: do a basic text search and stop
            parsed = {
                "action": "tool",
                "tool_name": "search_text",
                "arguments": {"query": refined_query},
                "reasoning": "Fallback: could not parse LLM response",
            }

        # --- Action: done ---
        if parsed.get("action") == "done":
            step = _make_step(
                "react_agent",
                f"Agent decided evidence is sufficient after {len(tool_calls)} tool call(s)",
                {
                    "action": "done",
                    "reasoning": parsed.get("reasoning", ""),
                    "total_tool_calls": len(tool_calls),
                },
            )
            steps.append(step)
            break

        # --- Action: tool call ---
        tool_name = parsed.get("tool_name", "")
        arguments = parsed.get("arguments", {})
        reasoning = parsed.get("reasoning", "")

        if tool_name not in tool_map:
            # Invalid tool — skip and let the loop try again
            observations += f"\nError: Tool '{tool_name}' does not exist. Available: {list(tool_map.keys())}\n"
            continue

        # Execute MCP tool
        try:
            tool = tool_map[tool_name]
            raw_result = tool._run(**arguments)
            result = json.loads(raw_result) if isinstance(raw_result, str) else raw_result
        except Exception as e:
            result = {"error": str(e)}

        # Record tool call
        tc = ToolCall(
            tool_name=tool_name,
            arguments=arguments,
            result=result,
            reasoning=reasoning,
        )
        tool_calls.append(tc)

        # Parse results into text/image collections
        if tool_name == "search_text" and isinstance(result, dict):
            for r in result.get("results", []):
                all_text_results.append({
                    "id": r.get("id", ""),
                    "content": r.get("content", ""),
                    "metadata": {
                        "source": r.get("source", "unknown"),
                        "page": r.get("page", ""),
                        "extraction": r.get("extraction", "text"),
                    },
                    "distance": r.get("distance", 1.0),
                    "source_type": "text",
                    "image_path": None,
                })

        elif tool_name == "search_images" and isinstance(result, dict):
            for r in result.get("results", []):
                all_image_results.append({
                    "id": r.get("id", ""),
                    "content": r.get("description", ""),
                    "metadata": {
                        "source": r.get("source", "unknown"),
                        "page": r.get("page", ""),
                    },
                    "distance": r.get("distance", 1.0),
                    "source_type": "image",
                    "image_path": r.get("image_path", ""),
                    "search_method": r.get("search_method", ""),
                })

        # Update observations for next iteration
        result_preview = json.dumps(result, default=str)[:500]
        observations += f"\nTool: {tool_name}({json.dumps(arguments)})\nResult: {result_preview}\n"

        # Record step for UI
        step = _make_step(
            "react_agent",
            f"Called MCP tool: {tool_name}",
            {
                "action": "tool_call",
                "tool_name": tool_name,
                "arguments": arguments,
                "reasoning": reasoning,
                "result_summary": _summarize_tool_result(tool_name, result),
                "tool_call_number": tool_iteration + 1,
            },
        )
        steps.append(step)

    # Deduplicate results by ID
    seen_text = set()
    unique_text = []
    for r in all_text_results:
        if r["id"] not in seen_text:
            seen_text.add(r["id"])
            unique_text.append(r)

    seen_image = set()
    unique_images = []
    for r in all_image_results:
        if r["id"] not in seen_image:
            seen_image.add(r["id"])
            unique_images.append(r)

    # Add conversation attachments as results
    for c in conv_ctx:
        if c["doc_type"] == "text":
            unique_text.append({
                "id": f"conv_{len(unique_text)}",
                "content": c["content"],
                "metadata": c["metadata"],
                "distance": 0.0,
                "source_type": "text",
                "image_path": None,
                "is_conversation_attachment": True,
            })
        elif c["doc_type"] == "image":
            unique_images.append({
                "id": f"conv_{len(unique_images)}",
                "content": c["content"],
                "metadata": c["metadata"],
                "distance": 0.0,
                "source_type": "image",
                "image_path": c.get("image_path"),
                "is_conversation_attachment": True,
            })

    # Combine all as reranked_results (sorted by distance)
    all_results = unique_text + unique_images
    reranked = sorted(all_results, key=lambda x: x.get("distance", 999))

    return {
        "text_results": unique_text,
        "image_results": unique_images,
        "reranked_results": reranked,
        "tool_calls": tool_calls,
        "tool_iteration": len(tool_calls),
        "steps": steps,
    }


def _summarize_tool_result(tool_name: str, result: Any) -> dict:
    """Create a human-readable summary of a tool result for the process viewer."""
    if isinstance(result, dict) and "error" in result:
        return {"status": "error", "message": result["error"]}

    if tool_name == "search_text" and isinstance(result, dict):
        results = result.get("results", [])
        return {
            "status": "success",
            "count": len(results),
            "sources": [
                {
                    "source": Path(r.get("source", "?")).name,
                    "page": r.get("page", ""),
                    "distance": r.get("distance", 0),
                    "extraction": r.get("extraction", "text"),
                    "content_preview": r.get("content", "")[:120].replace("\n", " "),
                }
                for r in results
            ],
        }
    elif tool_name == "search_images" and isinstance(result, dict):
        results = result.get("results", [])
        return {
            "status": "success",
            "count": len(results),
            "images": [
                {
                    "source": Path(r.get("source", "?")).name,
                    "page": r.get("page", ""),
                    "distance": r.get("distance", 0),
                    "image_path": r.get("image_path", ""),
                    "search_method": r.get("search_method", ""),
                }
                for r in results
            ],
        }
    elif tool_name == "get_collection_stats":
        return {"status": "success", **result}
    elif tool_name == "get_document_info":
        return {"status": "success", "has_content": bool(result.get("content"))}
    elif tool_name == "ingest_documents":
        return {"status": "success", **result}
    else:
        return {"status": "success", "raw": str(result)[:200]}


# ---------------------------------------------------------------------------
# Node 3: Synthesize Answer
# ---------------------------------------------------------------------------
def synthesize_answer(state: AgentState) -> dict:
    """Generate grounded answer with citations from retrieved evidence.

    Sends actual images to the multimodal LLM (Gemma 4) for visual understanding.
    """
    llm = _get_llm()
    query = state["query"]
    results = state.get("reranked_results", [])

    if not results:
        step = _make_step(
            "synthesize_answer",
            "No evidence available — cannot answer",
            {"answer": "I could not find relevant information to answer your question."},
        )
        return {
            "answer": "I could not find relevant information to answer your question.",
            "citations": [],
            "steps": state.get("steps", []) + [step],
        }

    # Build evidence list and collect images in a single pass
    evidence_parts = []
    loaded_images = []

    for i, r in enumerate(results):
        source = r["metadata"].get("source", "unknown")
        page = r["metadata"].get("page", "")
        page_str = f", page {page}" if page else ""
        is_attach = " (conversation attachment)" if r.get("is_conversation_attachment") else ""

        if r.get("source_type") == "image" and r.get("image_path"):
            evidence_parts.append(f"[Evidence {i+1}] (Image) Source: {source}{page_str}{is_attach}")
            img_b64 = _load_image_b64(r["image_path"])
            if img_b64:
                loaded_images.append((i, img_b64))
        else:
            evidence_parts.append(f"[Evidence {i+1}] Source: {source}{page_str}{is_attach}\n{r['content']}")

    image_count = len(loaded_images)
    evidence_text = "\n\n".join(evidence_parts)

    prompt_text = f"""Answer the following question using ONLY the provided evidence (text and images). Follow these rules strictly:

1. Only make claims that are directly supported by the evidence
2. For each claim, cite the source: [Source: filename, page X] or [Evidence N]
3. If the evidence is insufficient to fully answer, say what you can answer and what is missing
4. If images are provided, analyze them and describe what you see. Reference them as [Evidence N]
5. Do NOT add any information not present in the evidence
6. Be concise and factual

Question: {query}

Text Evidence:
{evidence_text}

{"The images attached below correspond to the image evidence items listed above." if image_count > 0 else ""}

Answer:"""

    message_content = [{"type": "text", "text": prompt_text}]
    for _, img_b64 in loaded_images:
        message_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
        })

    response = llm.invoke([HumanMessage(content=message_content)])
    answer = response.content

    citations = []
    for r in results:
        citations.append({
            "source": r["metadata"].get("source", "unknown"),
            "page": r["metadata"].get("page", ""),
            "chunk_id": r["id"],
            "source_type": r.get("source_type", "text"),
            "image_path": r.get("image_path"),
        })

    evidence_summary = []
    for i, r in enumerate(results):
        entry = {
            "index": i + 1,
            "type": r.get("source_type", "text"),
            "source": Path(r["metadata"].get("source", "?")).name,
            "page": r["metadata"].get("page", ""),
            "is_attachment": r.get("is_conversation_attachment", False),
        }
        if r.get("source_type") == "image":
            entry["image_path"] = r.get("image_path", "")
        else:
            entry["content_preview"] = r["content"][:120].replace("\n", " ")
        evidence_summary.append(entry)

    step = _make_step(
        "synthesize_answer",
        f"Generated answer with {len(citations)} citations ({image_count} images sent to model)",
        {
            "answer_preview": answer[:300],
            "citation_count": len(citations),
            "evidence_count": len(results),
            "images_analyzed": image_count,
            "evidence_used": evidence_summary,
        },
    )

    return {
        "answer": answer,
        "citations": citations,
        "steps": state.get("steps", []) + [step],
    }


# ---------------------------------------------------------------------------
# Node 4: Evaluate Hallucination
# ---------------------------------------------------------------------------
def evaluate_hallucination(state: AgentState) -> dict:
    """Self-evaluate answer grounding against evidence."""
    llm = _get_llm()
    answer = state.get("answer", "")
    results = state.get("reranked_results", [])

    if not answer or not results:
        step = _make_step(
            "evaluate_hallucination",
            "No answer or evidence to evaluate",
            {"hallucination_score": 0.0},
        )
        return {
            "hallucination_score": 0.0,
            "steps": state.get("steps", []) + [step],
        }

    evidence_text = "\n\n".join(
        f"[{i+1}] ({r.get('source_type', 'text')}) {r['content'][:300]}" for i, r in enumerate(results)
    )

    prompt_text = f"""You are a fact-checking evaluator. Compare the answer against the evidence (text and images) and assess grounding.

Answer to evaluate:
{answer}

Text/Image evidence provided:
{evidence_text}

{"Images from the evidence are attached below. Use them to verify any visual claims in the answer." if any(r.get("source_type") == "image" for r in results) else ""}

For each sentence or claim in the answer, determine if it is:
- SUPPORTED: directly backed by the text or image evidence
- UNSUPPORTED: not found in any evidence (potential hallucination)
- PARTIAL: loosely related but not directly stated

Respond with ONLY a JSON object (no other text):
{{
    "overall_score": 0.15,
    "supported_claims": ["claim1", "claim2"],
    "unsupported_claims": ["claim3"],
    "partial_claims": ["claim4"],
    "assessment": "brief overall assessment"
}}

Score scale: 0.0 = fully grounded, 1.0 = fully fabricated.
Be strict: if a claim adds detail not in the evidence, mark it unsupported."""

    message_content = [{"type": "text", "text": prompt_text}]
    for r in results:
        if r.get("source_type") == "image" and r.get("image_path"):
            img_b64 = _load_image_b64(r["image_path"])
            if img_b64:
                message_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                })

    response = llm.invoke([HumanMessage(content=message_content)])
    parsed = _parse_json(response.content)

    if parsed and isinstance(parsed, dict):
        score = float(parsed.get("overall_score", 0.5))
        detail = parsed
    else:
        score = 0.5
        detail = {"parse_error": True, "raw_response": response.content[:200]}

    step = _make_step(
        "evaluate_hallucination",
        f"Hallucination score: {score:.2f} (threshold: {HALLUCINATION_THRESHOLD})",
        {
            "hallucination_score": score,
            "threshold": HALLUCINATION_THRESHOLD,
            "passes": score <= HALLUCINATION_THRESHOLD,
            **detail,
        },
    )

    return {
        "hallucination_score": score,
        "iteration": state.get("iteration", 0) + 1,
        "steps": state.get("steps", []) + [step],
    }


# ---------------------------------------------------------------------------
# Conditional edge functions
# ---------------------------------------------------------------------------
def route_after_intent(state: AgentState) -> str:
    """Route to direct_answer or react_agent based on intent."""
    needs_retrieval = state.get("intent", {}).get("needs_retrieval", True)
    if not needs_retrieval:
        return "direct_answer"
    return "react_agent"


def should_continue(state: AgentState) -> str:
    """Decide whether to retry or finish based on hallucination score."""
    score = state.get("hallucination_score", 0.0)
    iteration = state.get("iteration", 0)
    max_iter = state.get("max_iterations", 3)

    if score > HALLUCINATION_THRESHOLD and iteration < max_iter:
        return "retry"
    return "done"
