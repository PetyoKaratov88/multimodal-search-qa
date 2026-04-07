"""MCP tool bridge — provides tools to the agent in two modes.

1. IN-PROCESS (default): Tools call VectorStore directly for speed.
   No subprocess overhead — the agent gets instant tool access.

2. MCP PROTOCOL (for external clients): The MCP server in server.py
   can still be run standalone for external MCP clients like Claude Desktop.

Both use the same tool names and return the same JSON format,
so the agent code doesn't need to know which mode is active.
"""

import json
from typing import Any

from langchain_core.tools import BaseTool

from app.vectorstore.store import VectorStore
from app.ingest.processor import process_folder
from app.ingest.chunker import chunk_documents


class _SearchTextTool(BaseTool):
    name: str = "search_text"
    description: str = (
        "Search the indexed text document collection for relevant passages. "
        "Use this when the user asks about textual content from documents. "
        "Returns matching text chunks with content, source file, page number, "
        "extraction method (text/ocr_gemma4), and distance score."
    )

    def _run(self, query: str = "", top_k: int = 5, **kwargs: Any) -> str:
        store = VectorStore.get_instance()
        results = store.search_text(query, top_k=min(int(top_k), 10))
        clean = []
        for r in results:
            clean.append({
                "id": r["id"],
                "content": r["content"],
                "source": r["metadata"].get("source", "unknown"),
                "page": r["metadata"].get("page", ""),
                "extraction": r["metadata"].get("extraction", "text"),
                "distance": round(r["distance"], 4),
            })
        return json.dumps({"results": clean, "count": len(clean), "query": query})


class _SearchImagesTool(BaseTool):
    name: str = "search_images"
    description: str = (
        "Search the indexed image collection using hybrid CLIP visual similarity "
        "and caption text matching. Use this when the user asks about charts, "
        "diagrams, photos, or any visual content from documents. "
        "Returns matching images with file paths, source info, and distance scores."
    )

    def _run(self, query: str = "", top_k: int = 3, **kwargs: Any) -> str:
        store = VectorStore.get_instance()
        results = store.search_images(query, top_k=min(int(top_k), 5))
        clean = []
        for r in results:
            clean.append({
                "id": r["id"],
                "description": r["content"],
                "source": r["metadata"].get("source", "unknown"),
                "page": r["metadata"].get("page", ""),
                "image_path": r.get("image_path", ""),
                "search_method": r.get("search_method", ""),
                "distance": round(r["distance"], 4),
            })
        return json.dumps({"results": clean, "count": len(clean), "query": query})


class _GetDocumentInfoTool(BaseTool):
    name: str = "get_document_info"
    description: str = (
        "Get full metadata for a specific document chunk by its ID. "
        "Use this to get more details about a search result."
    )

    def _run(self, doc_id: str = "", **kwargs: Any) -> str:
        store = VectorStore.get_instance()
        result = store.get_document_metadata(doc_id)
        return json.dumps(result or {"error": f"Document {doc_id} not found"}, default=str)


class _GetCollectionStatsTool(BaseTool):
    name: str = "get_collection_stats"
    description: str = (
        "Get current statistics about the vector store: "
        "number of text chunks and images indexed. "
        "Use this to check if data has been ingested or to report database status."
    )

    def _run(self, **kwargs: Any) -> str:
        store = VectorStore.get_instance()
        return json.dumps(store.get_collection_stats())


class _IngestDocumentsTool(BaseTool):
    name: str = "ingest_documents"
    description: str = (
        "Ingest all documents from a folder path into the permanent vector store. "
        "Processes PDFs (with OCR), DOCX, TXT, and images. "
        "Only use this when the user explicitly asks to add data to the database."
    )

    def _run(self, folder_path: str = "", **kwargs: Any) -> str:
        docs = process_folder(folder_path)
        text_chunks, image_docs = chunk_documents(docs)
        store = VectorStore.get_instance()
        t_count = store.add_text_documents(text_chunks)
        i_count = store.add_image_documents(image_docs)
        return json.dumps({
            "status": "success",
            "documents_found": len(docs),
            "text_chunks_added": t_count,
            "images_added": i_count,
        })


# Singleton tool list — instantiated once
_TOOLS: list[BaseTool] | None = None


def get_mcp_tools_sync() -> list[BaseTool]:
    """Return in-process MCP-compatible tools (no subprocess needed).

    These tools have the same names, descriptions, and return formats
    as the MCP server tools, but execute in-process for zero overhead.
    """
    global _TOOLS
    if _TOOLS is None:
        _TOOLS = [
            _SearchTextTool(),
            _SearchImagesTool(),
            _GetDocumentInfoTool(),
            _GetCollectionStatsTool(),
            _IngestDocumentsTool(),
        ]
    return _TOOLS
