"""Text chunking with metadata preservation."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_SIZE, CHUNK_OVERLAP
from app.ingest.processor import ProcessedDocument


def chunk_documents(documents: list[ProcessedDocument]) -> tuple[list[ProcessedDocument], list[ProcessedDocument]]:
    """Split text documents into chunks. Separate images from text.

    Returns:
        (text_chunks, image_documents)
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    text_chunks = []
    image_docs = []

    for doc in documents:
        if doc.doc_type == "image":
            image_docs.append(doc)
            continue

        if not doc.content.strip():
            continue

        chunks = splitter.split_text(doc.content)
        for i, chunk in enumerate(chunks):
            text_chunks.append(ProcessedDocument(
                content=chunk,
                metadata={
                    **doc.metadata,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                },
                doc_type="text",
            ))

    return text_chunks, image_docs
