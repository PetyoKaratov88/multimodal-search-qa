# Multimodal Search & QA System

An agentic multimodal retrieval-augmented generation (RAG) system that processes PDFs, Word documents, text files, and images, then answers questions using a ReACT agent with MCP (Model Context Protocol) tools and Gemma 4 multimodal vision.

## Architecture Overview

```
User (Streamlit UI)
  |
  v
LangGraph Agent (ReACT pattern)
  |
  |-- interpret_query        LLM classifies user intent
  |-- react_agent            LLM autonomously calls MCP tools:
  |     |-- search_text        text similarity search (ChromaDB)
  |     |-- search_images      CLIP cross-modal image search
  |     |-- get_document_info  metadata lookup
  |     |-- get_collection_stats  database status
  |     +-- ingest_documents   add new data
  |-- synthesize_answer      multimodal LLM generates grounded answer
  |-- evaluate_hallucination LLM self-checks answer against evidence
  |     +-- retry loop       if hallucination score > threshold
  +-- END
```

### Key Design Decisions

- **MCP Protocol**: Tools are exposed via MCP for interoperability with external clients (Claude Desktop, etc.). Internally, the agent calls tools in-process for zero overhead.
- **CLIP-only image indexing**: No LLM calls at ingestion time. Images are embedded with OpenCLIP for fast batch indexing. Gemma 4 sees actual images at query time for multimodal understanding.
- **Hallucination self-check**: The agent evaluates its own answer against the evidence, retrying with refined search terms if claims are unsupported.
- **Four-layer PDF extraction**: Text + embedded images + page renders + OCR fallback covers everything from plain text to scanned documents.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | Gemma 4 via Ollama (multimodal, local) |
| Agent Framework | LangGraph (StateGraph) |
| Tool Protocol | MCP (Model Context Protocol) |
| Text Embeddings | sentence-transformers (all-MiniLM-L6-v2, 384-dim) |
| Image Embeddings | OpenCLIP (ViT-B-32, 512-dim) |
| Vector Database | ChromaDB (persistent, HNSW cosine) |
| PDF Processing | PyMuPDF (text + image extraction + page renders) |
| OCR | Gemma 4 vision (fallback for scanned pages) |
| UI | Streamlit (chat + agent process viewer) |
| Containerization | Docker Compose (GPU-enabled) |

## Prerequisites

- **Docker** with Docker Compose
- **NVIDIA GPU** with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) installed
- ~12 GB disk space (Gemma 4 model + dependencies)

## Quick Start

### Option 1: Helper script (recommended)

```bash
bash start.sh
```

This starts Ollama, pulls the Gemma 4 model with visible download progress, then builds and starts the app.

### Option 2: Docker Compose

```bash
docker-compose up --build
```

The app will be available at **http://localhost:8501**.

### First Run

1. The first startup takes longer as it downloads:
   - Gemma 4 model (~9.6 GB)
   - Python dependencies
   - Sentence-transformers and CLIP models
2. Once running, use the sidebar to upload or ingest documents
3. Ask questions in the chat — the agent process viewer shows each step

## Project Structure

```
multimodal/
+-- app/
|   +-- agents/
|   |   +-- graph.py          # LangGraph StateGraph (agent flow)
|   |   +-- nodes.py          # Node functions: interpret, react, synthesize, evaluate
|   |   +-- state.py          # AgentState TypedDict + ToolCall, StepRecord types
|   +-- embeddings/
|   |   +-- text_embedder.py  # Sentence-transformers (384-dim)
|   |   +-- image_embedder.py # OpenCLIP ViT-B-32 (512-dim)
|   |   +-- ocr.py            # Gemma 4 vision OCR for scanned pages
|   +-- ingest/
|   |   +-- processor.py      # PDF/DOCX/TXT/image extraction (4-layer PDF)
|   |   +-- chunker.py        # RecursiveCharacterTextSplitter (1000/200)
|   +-- mcp/
|   |   +-- server.py         # MCP server (5 tools, stdio transport)
|   |   +-- client.py         # In-process tool wrappers for the agent
|   +-- ui/
|   |   +-- components.py     # Streamlit chat, file upload, process viewer
|   +-- vectorstore/
|   |   +-- store.py          # ChromaDB wrapper (text + image collections)
|   +-- config.py             # Configuration from environment variables
|   +-- main.py               # Streamlit entry point
+-- docker-compose.yml        # Ollama + app services
+-- Dockerfile                # Python 3.11-slim container
+-- entrypoint.sh             # Waits for Ollama, starts Streamlit
+-- start.sh                  # Host-side helper script
+-- requirements.txt          # Python dependencies
+-- .env                      # Environment configuration
+-- data/                     # Document storage (mounted volume)
+-- chroma_data/              # ChromaDB persistent storage (mounted volume)
```

## How It Works

### Document Ingestion

```
Upload/Ingest
  |
  v
processor.py: Four-layer PDF extraction
  |-- Layer 1: Text extraction (PyMuPDF get_text)
  |-- Layer 1b: OCR fallback (Gemma 4 vision, concurrent)
  |-- Layer 2: Embedded raster images (get_images, >30x30 filter)
  +-- Layer 3: Page renders at 200 DPI (vector charts, diagrams)
  |
  v
chunker.py: RecursiveCharacterTextSplitter
  |-- Text chunks (1000 chars, 200 overlap)
  +-- Image documents (passed through)
  |
  v
store.py: ChromaDB indexing
  |-- Text: sentence-transformers embed_batch -> text_collection
  +-- Images: CLIP embed_image_batch -> image_collection
```

**No LLM calls during ingestion** (except OCR for scanned pages). A 30-page PDF with charts indexes in ~10 seconds.

### Query Processing

```
User question
  |
  v
1. interpret_query: LLM classifies intent
   |-- General question -> direct_answer -> END
   +-- Needs documents -> react_agent
  |
  v
2. react_agent: ReACT loop (up to 6 MCP tool calls)
   |-- LLM decides: which tool? what arguments?
   |-- Calls MCP tool (search_text, search_images, etc.)
   |-- Observes results
   +-- Repeats or says "done"
  |
  v
3. synthesize_answer: Multimodal LLM generation
   |-- Text evidence + actual images (base64) sent to Gemma 4
   +-- Grounded answer with citations
  |
  v
4. evaluate_hallucination: Self-check
   |-- Each claim classified: SUPPORTED / UNSUPPORTED / PARTIAL
   |-- Score > 0.3? -> retry with refined search
   +-- Score <= 0.3? -> done
```

### Multimodal Pipeline

Images flow end-to-end through the system:

1. **Extraction**: PyMuPDF extracts embedded images and renders pages with charts/diagrams
2. **Indexing**: OpenCLIP encodes images into 512-dim vectors (fast, batched, no LLM)
3. **Retrieval**: CLIP cross-modal search finds visually relevant images from text queries
4. **Understanding**: Gemma 4 receives actual images (base64) and analyzes them with the question context
5. **Verification**: Hallucination checker also sees images to verify visual claims

### Conversation Attachments

Files can be attached mid-conversation without permanent database storage:

- Uploaded via sidebar "Conversation Attachments" section
- Processed through the same pipeline (text extraction + image extraction + chunking)
- Injected into the agent as additional evidence alongside database results
- Cleared when no longer needed

### MCP Integration

The system implements MCP (Model Context Protocol) for tool interoperability:

- **Internal use**: Agent calls tools in-process via `client.py` wrappers (zero overhead)
- **External use**: `server.py` can run standalone as an MCP server for external clients:
  ```bash
  python -m app.mcp.server
  ```
  External MCP clients (Claude Desktop, other agents) can connect via stdio transport.

**MCP Tools:**

| Tool | Description |
|------|-------------|
| `search_text` | Text similarity search with distance scores |
| `search_images` | CLIP cross-modal image search |
| `get_document_info` | Metadata lookup by document ID |
| `get_collection_stats` | Database status (text chunks, images) |
| `ingest_documents` | Add documents from a folder path |

## Configuration

All configuration is via environment variables (`.env` file):

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |
| `OLLAMA_MODEL` | `gemma4:e4b` | Multimodal LLM model |
| `CHROMA_PATH` | `./chroma_data` | ChromaDB storage path |
| `DATA_PATH` | `./data` | Document storage path |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model |
| `CLIP_MODEL` | `ViT-B-32` | OpenCLIP model |
| `CLIP_PRETRAINED` | `laion2b_s34b_b79k` | CLIP pretrained weights |

## UI Features

### Left Panel: Chat
- Message history with markdown rendering
- Citation references with source files and page numbers
- Inline image display from retrieved evidence

### Right Panel: Agent Process Viewer
- Real-time execution trace of each agent step
- MCP tool calls with arguments, reasoning, and results
- Text chunk previews with distance quality indicators
- Image thumbnails from retrieval
- Hallucination grounding gauge with claim breakdown

### Sidebar
- **Data Management**: Upload files or ingest from server paths
- **Conversation Attachments**: Attach files for current conversation only
- **Collection Stats**: Text chunks and images indexed

## Supported File Types

| Format | What's Extracted |
|--------|-----------------|
| PDF | Text per page + embedded images + page renders (charts/diagrams) + OCR for scanned pages |
| DOCX/DOC | Paragraphs + tables + embedded images |
| TXT/MD | Plain text |
| PNG/JPG/JPEG/WEBP/GIF/BMP | Standalone images |

## Development

### Running locally (without Docker)

1. Install Ollama and pull the model:
   ```bash
   ollama pull gemma4:e4b
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set environment variables (or create `.env`):
   ```bash
   export OLLAMA_BASE_URL=http://localhost:11434
   ```

4. Run:
   ```bash
   streamlit run app/main.py
   ```

### Running the MCP server standalone

```bash
python -m app.mcp.server
```

This starts the MCP server with stdio transport. External clients can connect to use the search and ingestion tools.
