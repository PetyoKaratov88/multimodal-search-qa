"""Streamlit UI components for the multimodal search system."""

import os
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

from app.agents.state import StepRecord
from app.ingest.processor import process_single_file
from app.ingest.chunker import chunk_documents


# ---------------------------------------------------------------------------
# Node display configuration
# ---------------------------------------------------------------------------
NODE_ICONS = {
    "interpret_query": ("🔍", "Intent Analysis"),
    "direct_answer": ("💬", "Direct Answer"),
    "react_agent": ("🤖", "MCP Tool Call"),
    "synthesize_answer": ("✍️", "Answer Synthesis"),
    "evaluate_hallucination": ("🛡️", "Hallucination Check"),
}


# ---------------------------------------------------------------------------
# Left Panel: Chat
# ---------------------------------------------------------------------------
def render_chat_panel():
    """Render chat message history."""
    for msg in st.session_state.get("messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # Show citations for assistant messages
            if msg["role"] == "assistant":
                citations = msg.get("citations", [])
                reranked = msg.get("reranked_results", [])
                if citations or reranked:
                    render_answer_with_citations("", citations, reranked, skip_answer=True)
            # Show inline images if present
            if "images" in msg:
                for img_path in msg["images"]:
                    if os.path.exists(img_path):
                        st.image(img_path, width=300)


def render_folder_selector():
    """File upload and ingest UI. Returns action tuple or None."""
    ALLOWED_EXTENSIONS = ["pdf", "docx", "doc", "txt", "md", "png", "jpg", "jpeg", "webp", "gif", "bmp"]
    UPLOAD_DIR = "/app/data/uploads"

    with st.expander("📂 Data Ingestion", expanded=False):
        tab_upload, tab_path = st.tabs(["📤 Upload Files", "📁 Server Path"])

        with tab_upload:
            uploaded_files = st.file_uploader(
                "Select files from your computer",
                type=ALLOWED_EXTENSIONS,
                accept_multiple_files=True,
                key="file_uploader",
                help="Upload PDFs, Word docs, text files, and images",
            )
            if uploaded_files:
                st.caption(f"{len(uploaded_files)} file(s) selected")
            upload_clicked = st.button(
                "🔄 Upload & Ingest",
                type="primary",
                use_container_width=True,
                disabled=not uploaded_files,
            )
            if upload_clicked and uploaded_files:
                # Save uploaded files to a temp directory inside the container
                os.makedirs(UPLOAD_DIR, exist_ok=True)
                for f in uploaded_files:
                    dest = os.path.join(UPLOAD_DIR, f.name)
                    with open(dest, "wb") as out:
                        out.write(f.getbuffer())
                st.caption(f"Saved {len(uploaded_files)} files to {UPLOAD_DIR}")
                return ("ingest", UPLOAD_DIR)

        with tab_path:
            folder_path = st.text_input(
                "Folder path (inside container)",
                value=st.session_state.get("last_folder", "/app/data"),
                key="folder_input",
                help="Path to a folder already mounted in the container",
            )
            ingest_clicked = st.button("🔄 Ingest Path", use_container_width=True)
            if ingest_clicked and folder_path:
                st.session_state["last_folder"] = folder_path
                return ("ingest", folder_path)

        st.divider()
        clear_clicked = st.button("🗑️ Clear Vector Store", use_container_width=True)
        if clear_clicked:
            return ("clear", None)
    return None


def render_collection_stats(stats: dict):
    """Show vector store statistics."""
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Text Chunks", stats.get("text_chunks", 0))
    with col2:
        st.metric("Images", stats.get("images", 0))


def render_conversation_attachments():
    """File upload for conversation-only attachments (not stored in permanent DB).

    Files are processed on upload and kept in session_state as ProcessedDocuments.
    They are injected into the agent as conversation_context alongside DB results.
    """
    ALLOWED_EXTENSIONS = ["pdf", "docx", "doc", "txt", "md", "png", "jpg", "jpeg", "webp", "gif", "bmp"]

    with st.expander("📎 Attach files to this conversation", expanded=False):
        st.caption("These files are used as context for your questions but are **not** added to the permanent database.")

        uploaded = st.file_uploader(
            "Drop files here",
            type=ALLOWED_EXTENSIONS,
            accept_multiple_files=True,
            key="conv_file_uploader",
            label_visibility="collapsed",
        )

        if st.button("📎 Attach", type="primary", use_container_width=True, disabled=not uploaded):
            with st.spinner("Processing attachments..."):
                # Save to a temp dir and process
                temp_dir = tempfile.mkdtemp(prefix="conv_attach_")
                img_dir = os.path.join(temp_dir, "_images")
                os.makedirs(img_dir, exist_ok=True)

                all_docs = []
                for f in uploaded:
                    file_path = os.path.join(temp_dir, f.name)
                    with open(file_path, "wb") as out:
                        out.write(f.getbuffer())
                    try:
                        docs = process_single_file(file_path, image_output_dir=img_dir)
                        all_docs.extend(docs)
                    except Exception as e:
                        st.warning(f"Failed to process {f.name}: {e}")

                # Chunk text documents (same as ingestion pipeline)
                text_chunks, image_docs = chunk_documents(all_docs)

                st.session_state.conversation_attachments.extend(text_chunks + image_docs)

                n_text = len(text_chunks)
                n_img = len(image_docs)
                st.success(f"Attached {n_text} text chunks + {n_img} images")
                # Notify in chat
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"📎 **Files attached to conversation:** {n_text} text chunks and {n_img} images from {len(uploaded)} file(s). These will be used as context for your questions (not stored permanently).",
                })
                st.rerun()

    # Show current attachments
    attachments = st.session_state.get("conversation_attachments", [])
    if attachments:
        text_count = sum(1 for a in attachments if a.doc_type == "text")
        img_count = sum(1 for a in attachments if a.doc_type == "image")
        st.caption(f"📎 {text_count} text chunks, {img_count} images attached")

        if st.button("🗑️ Clear Attachments", use_container_width=True):
            st.session_state.conversation_attachments = []
            st.session_state.messages.append({
                "role": "assistant",
                "content": "📎 **Conversation attachments cleared.**",
            })
            st.rerun()


# ---------------------------------------------------------------------------
# Right Panel: Process Viewer
# ---------------------------------------------------------------------------
def render_process_viewer(steps: list[StepRecord]):
    """Render the agent's execution trace with expandable steps."""
    if not steps:
        st.info("Submit a query to see the agent's thought process here.")
        return

    # Overall progress bar
    total_nodes = 7  # max nodes in the longest path
    st.progress(min(len(steps) / total_nodes, 1.0), text=f"Step {len(steps)}")

    for i, step in enumerate(steps):
        node = step["node"]
        icon, label = NODE_ICONS.get(node, ("⚙️", node))
        is_latest = (i == len(steps) - 1)

        # Elapsed time since previous step
        elapsed = ""
        if i > 0:
            dt = step.get("timestamp", 0) - steps[i - 1].get("timestamp", 0)
            if dt > 0:
                elapsed = f" ({dt:.1f}s)"

        with st.expander(f"{icon} {label}{elapsed}", expanded=is_latest):
            st.markdown(f"**{step['action']}**")

            detail = step.get("detail", {})
            if not detail:
                continue

            # Render detail based on node type
            if node == "interpret_query":
                _render_intent_detail(detail)
            elif node == "direct_answer":
                _render_direct_answer_detail(detail)
            elif node == "react_agent":
                _render_react_agent_detail(detail)
            elif node == "synthesize_answer":
                _render_synthesis_detail(detail)
            elif node == "evaluate_hallucination":
                _render_hallucination_detail(detail)
            else:
                st.json(detail)


def _render_intent_detail(detail: dict):
    intent = detail.get("intent", {})
    needs_retrieval = intent.get("needs_retrieval", True)

    st.markdown(f"**Route:** {'`🤖 MCP Tool Agent`' if needs_retrieval else '`💬 Direct Answer`'}")

    terms = intent.get("search_terms", [])
    if terms:
        st.markdown(f"**Search terms:** {' | '.join(f'`{t}`' for t in terms)}")

    refined = intent.get("refined_query", "")
    if refined:
        st.markdown(f"**Refined query:** _{refined}_")

    if intent.get("reasoning"):
        st.caption(f"Reasoning: {intent['reasoning']}")


def _render_react_agent_detail(detail: dict):
    """Render MCP tool call details in the process viewer."""
    action = detail.get("action", "")

    if action == "done":
        # Agent decided it has enough evidence
        total = detail.get("total_tool_calls", 0)
        st.success(f"Evidence gathering complete — {total} tool call(s) made")
        if detail.get("reasoning"):
            st.caption(f"Reasoning: {detail['reasoning']}")
        return

    # Tool call
    tool_name = detail.get("tool_name", "?")
    arguments = detail.get("arguments", {})
    reasoning = detail.get("reasoning", "")
    call_num = detail.get("tool_call_number", "?")
    result_summary = detail.get("result_summary", {})

    # Tool call header
    tool_icons = {
        "search_text": "📄",
        "search_images": "🖼️",
        "get_document_info": "📋",
        "get_collection_stats": "📊",
        "ingest_documents": "📂",
    }
    icon = tool_icons.get(tool_name, "🔧")
    st.markdown(f"### {icon} `{tool_name}` (call #{call_num})")

    # Arguments
    if arguments:
        args_str = ", ".join(f"`{k}`=`{v}`" for k, v in arguments.items())
        st.markdown(f"**Arguments:** {args_str}")

    # Reasoning
    if reasoning:
        st.caption(f"Reasoning: {reasoning}")

    # Result
    status = result_summary.get("status", "unknown")
    if status == "error":
        st.error(f"Error: {result_summary.get('message', 'unknown error')}")
        return

    # Render tool-specific results
    if tool_name == "search_text":
        sources = result_summary.get("sources", [])
        count = result_summary.get("count", 0)
        st.markdown(f"**Found {count} text chunks:**")
        for r in sources:
            source = r.get("source", "?")
            page = r.get("page", "")
            dist = r.get("distance", 0)
            extraction = r.get("extraction", "text")
            page_str = f" p.{page}" if page else ""
            ocr_badge = " `OCR`" if extraction == "ocr_gemma4" else ""

            if dist < 0.3:
                quality = "🟢"
            elif dist < 0.6:
                quality = "🟡"
            else:
                quality = "🔴"

            st.markdown(f"{quality} **{source}**{page_str}{ocr_badge} — distance: `{dist}`")
            preview = r.get("content_preview", "")
            if preview:
                st.caption(f"_{preview}..._")

    elif tool_name == "search_images":
        images = result_summary.get("images", [])
        count = result_summary.get("count", 0)
        st.markdown(f"**Found {count} images:**")
        if images:
            cols = st.columns(min(len(images), 3))
            for idx, img in enumerate(images):
                with cols[idx % 3]:
                    img_path = img.get("image_path", "")
                    if img_path and os.path.exists(img_path):
                        st.image(img_path, use_container_width=True)
                    source = img.get("source", "?")
                    page = img.get("page", "")
                    method = img.get("search_method", "")
                    dist = img.get("distance", 0)
                    page_str = f" p.{page}" if page else ""
                    method_str = f" via `{method}`" if method else ""
                    st.caption(f"**{source}**{page_str}\ndist: `{dist:.4f}`{method_str}")

    elif tool_name == "get_collection_stats":
        st.markdown(f"**Text chunks:** {result_summary.get('text_chunks', 0)}")
        st.markdown(f"**Images:** {result_summary.get('images', 0)}")

    elif tool_name == "ingest_documents":
        st.markdown(f"**Documents found:** {result_summary.get('documents_found', 0)}")
        st.markdown(f"**Text chunks added:** {result_summary.get('text_chunks_added', 0)}")
        st.markdown(f"**Images added:** {result_summary.get('images_added', 0)}")

    else:
        raw = result_summary.get("raw", "")
        if raw:
            st.code(raw, language="json")


def _render_direct_answer_detail(detail: dict):
    attachments = detail.get("attachments_used", 0)
    if attachments:
        st.markdown(f"**Conversation attachments used:** {attachments}")
    preview = detail.get("answer_preview", "")
    if preview:
        st.markdown("**Answer preview:**")
        st.code(preview, language=None)


def _render_synthesis_detail(detail: dict):
    # Stats row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Evidence", detail.get("evidence_count", 0))
    with col2:
        st.metric("Citations", detail.get("citation_count", 0))
    with col3:
        st.metric("Images sent", detail.get("images_analyzed", 0))

    # Evidence breakdown
    evidence = detail.get("evidence_used", [])
    if evidence:
        st.markdown("**Evidence fed to model:**")
        for e in evidence:
            etype = e.get("type", "text")
            source = e.get("source", "?")
            page = e.get("page", "")
            is_attach = e.get("is_attachment", False)
            page_str = f" p.{page}" if page else ""
            attach_str = " `📎 attachment`" if is_attach else ""

            if etype == "image":
                img_path = e.get("image_path", "")
                st.markdown(f"- 🖼️ **{source}**{page_str}{attach_str}")
                if img_path and os.path.exists(img_path):
                    st.image(img_path, width=150)
            else:
                preview = e.get("content_preview", "")
                st.markdown(f"- 📄 **{source}**{page_str}{attach_str}")
                if preview:
                    st.caption(f"_{preview}..._")

    # Answer preview
    preview = detail.get("answer_preview", "")
    if preview:
        st.markdown("**Answer preview:**")
        st.code(preview, language=None)


def _render_hallucination_detail(detail: dict):
    score = detail.get("hallucination_score", 0.0)
    threshold = detail.get("threshold", 0.3)
    passes = detail.get("passes", True)

    # Visual gauge
    if score <= 0.2:
        color = "🟢"
        label = "Well Grounded"
    elif score <= 0.4:
        color = "🟡"
        label = "Mostly Grounded"
    elif score <= 0.6:
        color = "🟠"
        label = "Partially Grounded"
    else:
        color = "🔴"
        label = "Poorly Grounded"

    st.markdown(f"### {color} {label} ({score:.0%} hallucination risk)")
    st.progress(1.0 - score, text=f"Grounding confidence: {1.0 - score:.0%}")

    if passes:
        st.success(f"Passes threshold ({threshold})")
    else:
        st.warning(f"Below threshold ({threshold}) — retrying with refined search")

    # Show claim breakdown in columns
    supported = detail.get("supported_claims", [])
    unsupported = detail.get("unsupported_claims", [])
    partial = detail.get("partial_claims", [])

    if supported or unsupported or partial:
        st.markdown("---")
        st.markdown(f"**Claim analysis:** {len(supported)} supported, {len(partial)} partial, {len(unsupported)} unsupported")

    if supported:
        with st.expander(f"✅ Supported claims ({len(supported)})", expanded=False):
            for c in supported:
                st.markdown(f"- {c}")

    if unsupported:
        with st.expander(f"❌ Unsupported claims ({len(unsupported)})", expanded=True):
            for c in unsupported:
                st.markdown(f"- {c}")

    if partial:
        with st.expander(f"⚠️ Partial claims ({len(partial)})", expanded=False):
            for c in partial:
                st.markdown(f"- {c}")

    assessment = detail.get("assessment", "")
    if assessment:
        st.info(assessment)


# ---------------------------------------------------------------------------
# Answer display with citations and images
# ---------------------------------------------------------------------------
def render_answer_with_citations(answer: str, citations: list[dict], reranked_results: list[dict], skip_answer: bool = False):
    """Render the final answer with citation references and retrieved images."""
    if not skip_answer and answer:
        st.markdown(answer)

    # Show cited sources
    if citations:
        with st.expander("📚 Sources", expanded=False):
            seen = set()
            for c in citations:
                source = c.get("source", "unknown")
                page = c.get("page", "")
                key = f"{source}:{page}"
                if key in seen:
                    continue
                seen.add(key)
                page_str = f" (page {page})" if page else ""
                st.caption(f"📎 {Path(source).name}{page_str}")

    # Show retrieved images
    image_results = [r for r in reranked_results if r.get("source_type") == "image" and r.get("image_path")]
    if image_results:
        with st.expander("🖼️ Related Images", expanded=True):
            cols = st.columns(min(len(image_results), 3))
            for i, img in enumerate(image_results):
                with cols[i % 3]:
                    img_path = img["image_path"]
                    if os.path.exists(img_path):
                        st.image(img_path, caption=Path(img_path).name, use_container_width=True)
