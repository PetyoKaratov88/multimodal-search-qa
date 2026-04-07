"""MCP server exposing multimodal search, ingestion, and OCR tools."""

import asyncio
import json

from mcp.server import Server
from mcp.types import Tool, TextContent

from app.vectorstore.store import VectorStore
from app.ingest.processor import process_folder
from app.ingest.chunker import chunk_documents


server = Server("multimodal-search")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="search_text",
            description=(
                "Search the indexed text document collection for relevant passages. "
                "Use this when the user asks about textual content from documents. "
                "Returns matching text chunks with content, source file, page number, "
                "extraction method (text/ocr_gemma4), and distance score."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query — use specific keywords or phrases"},
                    "top_k": {"type": "integer", "description": "Number of results (default 5, max 10)", "default": 5},
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="search_images",
            description=(
                "Search the indexed image collection using hybrid CLIP visual similarity "
                "and caption text matching. Use this when the user asks about charts, "
                "diagrams, photos, or any visual content from documents. "
                "Returns matching images with file paths, source info, and distance scores."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text description of desired images"},
                    "top_k": {"type": "integer", "description": "Number of image results (default 3, max 5)", "default": 3},
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="get_document_info",
            description=(
                "Get full metadata for a specific document chunk by its ID. "
                "Use this to get more details about a search result."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "description": "The document/chunk ID from a search result"},
                },
                "required": ["doc_id"],
            },
        ),
        Tool(
            name="get_collection_stats",
            description=(
                "Get current statistics about the vector store: "
                "number of text chunks and images indexed. "
                "Use this to check if data has been ingested or to report database status."
            ),
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="ingest_documents",
            description=(
                "Ingest all documents from a folder path into the permanent vector store. "
                "Processes PDFs (with OCR), DOCX, TXT, and images. "
                "Only use this when the user explicitly asks to add data to the database."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "folder_path": {"type": "string", "description": "Path to folder containing documents"},
                },
                "required": ["folder_path"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    store = VectorStore.get_instance()

    if name == "search_text":
        top_k = min(arguments.get("top_k", 5), 10)
        results = store.search_text(arguments["query"], top_k=top_k)
        # Enrich results with cleaner format
        clean_results = []
        for r in results:
            clean_results.append({
                "id": r["id"],
                "content": r["content"],
                "source": r["metadata"].get("source", "unknown"),
                "page": r["metadata"].get("page", ""),
                "extraction": r["metadata"].get("extraction", "text"),
                "distance": round(r["distance"], 4),
            })
        return [TextContent(type="text", text=json.dumps({
            "results": clean_results,
            "count": len(clean_results),
            "query": arguments["query"],
        }))]

    elif name == "search_images":
        top_k = min(arguments.get("top_k", 3), 5)
        results = store.search_images(arguments["query"], top_k=top_k)
        clean_results = []
        for r in results:
            clean_results.append({
                "id": r["id"],
                "description": r["content"],
                "source": r["metadata"].get("source", "unknown"),
                "page": r["metadata"].get("page", ""),
                "image_path": r.get("image_path", ""),
                "search_method": r.get("search_method", ""),
                "distance": round(r["distance"], 4),
            })
        return [TextContent(type="text", text=json.dumps({
            "results": clean_results,
            "count": len(clean_results),
            "query": arguments["query"],
        }))]

    elif name == "get_document_info":
        result = store.get_document_metadata(arguments["doc_id"])
        return [TextContent(type="text", text=json.dumps(
            result or {"error": f"Document {arguments['doc_id']} not found"},
            default=str,
        ))]

    elif name == "get_collection_stats":
        stats = store.get_collection_stats()
        return [TextContent(type="text", text=json.dumps(stats))]

    elif name == "ingest_documents":
        docs = process_folder(arguments["folder_path"])
        text_chunks, image_docs = chunk_documents(docs)
        t_count = store.add_text_documents(text_chunks)
        i_count = store.add_image_documents(image_docs)
        return [TextContent(type="text", text=json.dumps({
            "status": "success",
            "documents_found": len(docs),
            "text_chunks_added": t_count,
            "images_added": i_count,
        }))]

    else:
        return [TextContent(type="text", text=json.dumps({"error": f"Unknown tool: {name}"}))]


async def main():
    """Run the MCP server with stdio transport."""
    from mcp.server.stdio import stdio_server
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
