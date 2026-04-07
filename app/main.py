"""Streamlit entry point for the Multimodal Search & QA system."""

import streamlit as st

from app.agents.graph import build_graph, create_initial_state
from app.vectorstore.store import VectorStore
from app.ingest.processor import process_folder
from app.ingest.chunker import chunk_documents
from app.ui.components import (
    render_chat_panel,
    render_folder_selector,
    render_collection_stats,
    render_process_viewer,
    render_conversation_attachments,
)


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Multimodal Search & QA",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """<style>
    .block-container { padding-top: 1rem; }
    [data-testid="stExpander"] { border: 1px solid #333; border-radius: 8px; margin-bottom: 0.5rem; }
    </style>""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "steps" not in st.session_state:
    st.session_state.steps = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None
if "conversation_attachments" not in st.session_state:
    st.session_state.conversation_attachments = []  # processed docs for current conversation


@st.cache_resource
def get_graph():
    return build_graph()


def get_store() -> VectorStore:
    """Always use the singleton VectorStore so agents and UI share the same instance."""
    return VectorStore.get_instance()


# ---------------------------------------------------------------------------
# Sidebar: Data Ingestion (always accessible, even mid-conversation)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📂 Data Management")
    action = render_folder_selector()
    if action:
        cmd, path = action
        if cmd == "ingest" and path:
            with st.spinner("Processing and indexing documents..."):
                try:
                    docs = process_folder(path)
                    text_chunks, image_docs = chunk_documents(docs)
                    store = get_store()
                    t_count = store.add_text_documents(text_chunks)
                    i_count = store.add_image_documents(image_docs)
                    st.success(f"Ingested {t_count} text chunks and {i_count} images")
                    # Add system message to chat so user knows data is available
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"📂 **Data ingested:** {t_count} text chunks and {i_count} images added. You can now ask questions about this data.",
                    })
                    st.rerun()
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")
        elif cmd == "clear":
            get_store().clear()
            st.session_state.messages.append({
                "role": "assistant",
                "content": "🗑️ **Vector store cleared.** All indexed data has been removed.",
            })
            st.success("Vector store cleared")
            st.rerun()

    st.divider()

    # Conversation-only file attachments (not stored in permanent DB)
    st.header("📎 Conversation Attachments")
    render_conversation_attachments()

    st.divider()
    render_collection_stats(get_store().get_collection_stats())


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
st.title("🔍 Multimodal Search & QA")

col_left, col_right = st.columns([1, 1], gap="large")

# ---------------------------------------------------------------------------
# Left column: Chat
# ---------------------------------------------------------------------------
with col_left:
    render_chat_panel()

# ---------------------------------------------------------------------------
# Right column: Agent process viewer
# ---------------------------------------------------------------------------
with col_right:
    st.subheader("⚙️ Agent Process")
    process_placeholder = st.empty()
    with process_placeholder.container():
        render_process_viewer(st.session_state.steps)

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
if query := st.chat_input("Ask a question about your documents..."):
    st.session_state.pending_query = query

# ---------------------------------------------------------------------------
# Process pending query
# ---------------------------------------------------------------------------
if st.session_state.pending_query:
    query = st.session_state.pending_query
    st.session_state.pending_query = None

    # Add user message and show it immediately
    st.session_state.messages.append({"role": "user", "content": query})
    with col_left:
        with st.chat_message("user"):
            st.markdown(query)
        thinking_container = st.chat_message("assistant")
        with thinking_container:
            thinking = st.empty()
            thinking.markdown("⏳ *Thinking...*")

    # Run graph — include conversation attachments as on-the-fly context
    conv_ctx = [
        {"content": d.content, "metadata": d.metadata, "image_path": d.image_path, "doc_type": d.doc_type}
        for d in st.session_state.conversation_attachments
    ]
    initial_state = create_initial_state(
        query=query,
        messages=st.session_state.messages,
        conversation_context=conv_ctx,
    )
    graph = get_graph()
    all_steps = []
    final_state = initial_state

    for step_output in graph.stream(initial_state, stream_mode="updates"):
        node_name = list(step_output.keys())[0]
        node_data = step_output[node_name]

        new_steps = node_data.get("steps", [])
        if new_steps:
            all_steps = new_steps

        for key, value in node_data.items():
            if value is not None:
                final_state[key] = value

        # Update right panel live
        with process_placeholder.container():
            render_process_viewer(all_steps)

        # Update thinking status
        if all_steps:
            latest = all_steps[-1]
            thinking.markdown(f"⏳ *{latest.get('action', 'Processing...')}*")

    # Save results to session state
    answer = final_state.get("answer", "No answer generated.")
    st.session_state.steps = all_steps
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "citations": final_state.get("citations", []),
        "reranked_results": final_state.get("reranked_results", []),
        "images": [
            r["image_path"]
            for r in final_state.get("reranked_results", [])
            if r.get("source_type") == "image" and r.get("image_path")
        ],
    })

    # Rerun so the answer renders cleanly via render_chat_panel only
    st.rerun()
