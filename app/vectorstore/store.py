"""ChromaDB vector store with separate text and image collections.

Images are indexed via CLIP embeddings only — no LLM captioning at ingestion time.
At query time, Gemma 4 sees the actual images directly (multimodal synthesis),
so captions are unnecessary for answer quality.
"""

import hashlib

import chromadb

from app.config import (
    CHROMA_PATH, TEXT_COLLECTION, IMAGE_COLLECTION,
    TOP_K_TEXT, TOP_K_IMAGES,
)
from app.embeddings.text_embedder import TextEmbedder
from app.embeddings.image_embedder import ImageEmbedder
from app.ingest.processor import ProcessedDocument


class VectorStore:
    """ChromaDB wrapper managing text (384-dim) and image (512-dim) collections."""

    _instance: "VectorStore | None" = None

    def __init__(self):
        self.client = chromadb.PersistentClient(path=CHROMA_PATH)
        self.text_embedder = TextEmbedder.get_instance()
        self.image_embedder = ImageEmbedder.get_instance()

        self.text_collection = self.client.get_or_create_collection(
            name=TEXT_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self.image_collection = self.client.get_or_create_collection(
            name=IMAGE_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    @classmethod
    def get_instance(cls) -> "VectorStore":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def add_text_documents(self, chunks: list[ProcessedDocument]) -> int:
        """Embed and store text chunks. Returns count added."""
        if not chunks:
            return 0

        texts = [c.content for c in chunks]
        embeddings = self.text_embedder.embed_batch(texts)
        ids = [self._text_id(c.content, c.metadata) for c in chunks]
        metadatas = [self._sanitize_metadata(c.metadata) for c in chunks]

        # Deduplicate within the batch first (keep first occurrence)
        seen = set()
        unique_indices = []
        for i, id_ in enumerate(ids):
            if id_ not in seen:
                seen.add(id_)
                unique_indices.append(i)

        unique_ids = [ids[i] for i in unique_indices]

        # Then deduplicate against what's already in the store
        existing = set()
        for batch_start in range(0, len(unique_ids), 100):
            batch = unique_ids[batch_start:batch_start + 100]
            existing.update(self.text_collection.get(ids=batch, include=[])["ids"])

        new_indices = [i for i in unique_indices if ids[i] not in existing]

        if not new_indices:
            return 0

        self.text_collection.add(
            ids=[ids[i] for i in new_indices],
            embeddings=[embeddings[i] for i in new_indices],
            documents=[texts[i] for i in new_indices],
            metadatas=[metadatas[i] for i in new_indices],
        )
        return len(new_indices)

    def add_image_documents(self, images: list[ProcessedDocument]) -> int:
        """Embed images with CLIP and store. No LLM calls — fast batch indexing.

        At query time, Gemma 4 sees the actual images directly for multimodal
        understanding, so captioning at ingestion time is unnecessary.
        """
        if not images:
            return 0

        paths = [img.image_path for img in images if img.image_path]
        valid_images = [img for img in images if img.image_path]
        if not paths:
            return 0

        embeddings = self.image_embedder.embed_image_batch(paths)
        if len(embeddings) != len(valid_images):
            valid_images = valid_images[:len(embeddings)]

        ids = [self._image_id(img.image_path) for img in valid_images]
        metadatas = []
        for img in valid_images:
            meta = self._sanitize_metadata(img.metadata)
            meta["image_path"] = img.image_path
            metadatas.append(meta)
        documents = [img.content for img in valid_images]

        # Deduplicate within the batch
        seen = set()
        unique_indices = []
        for i, id_ in enumerate(ids):
            if id_ not in seen:
                seen.add(id_)
                unique_indices.append(i)

        unique_ids = [ids[i] for i in unique_indices]

        # Deduplicate against the store
        existing = set()
        for batch_start in range(0, len(unique_ids), 100):
            batch = unique_ids[batch_start:batch_start + 100]
            existing.update(self.image_collection.get(ids=batch, include=[])["ids"])

        new_indices = [i for i in unique_indices if ids[i] not in existing]

        if not new_indices:
            return 0

        self.image_collection.add(
            ids=[ids[i] for i in new_indices],
            embeddings=[embeddings[i] for i in new_indices],
            documents=[documents[i] for i in new_indices],
            metadatas=[metadatas[i] for i in new_indices],
        )
        return len(new_indices)

    def search_text(self, query: str, top_k: int = TOP_K_TEXT) -> list[dict]:
        """Search text collection. Returns list of {content, metadata, distance, id}."""
        if self.text_collection.count() == 0:
            return []

        embedding = self.text_embedder.embed(query)
        results = self.text_collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.text_collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        return self._format_results(results, source_type="text")

    def search_images(self, query: str, top_k: int = TOP_K_IMAGES) -> list[dict]:
        """Search images via CLIP cross-modal text→image similarity.

        CLIP encodes text and images into a shared embedding space,
        so text queries can find visually relevant images directly.
        """
        if self.image_collection.count() == 0:
            return []

        clip_embedding = self.image_embedder.embed_text_for_image_search(query)
        results = self.image_collection.query(
            query_embeddings=[clip_embedding],
            n_results=min(top_k, self.image_collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        items = self._format_results(results, source_type="image")
        for item in items:
            item["search_method"] = "clip_visual"
        return items

    def get_document_metadata(self, doc_id: str) -> dict | None:
        """Look up metadata by ID across both collections."""
        for collection in [self.text_collection, self.image_collection]:
            try:
                result = collection.get(ids=[doc_id], include=["metadatas", "documents"])
                if result["ids"]:
                    return {
                        "id": doc_id,
                        "metadata": result["metadatas"][0],
                        "content": result["documents"][0],
                    }
            except Exception:
                continue
        return None

    def get_collection_stats(self) -> dict:
        """Return counts for all collections."""
        return {
            "text_chunks": self.text_collection.count(),
            "images": self.image_collection.count(),
        }

    def clear(self):
        """Delete and recreate all collections."""
        self.client.delete_collection(TEXT_COLLECTION)
        self.client.delete_collection(IMAGE_COLLECTION)
        # Clean up legacy caption collection if it exists
        try:
            self.client.delete_collection("image_captions")
        except Exception:
            pass
        self.text_collection = self.client.get_or_create_collection(
            name=TEXT_COLLECTION, metadata={"hnsw:space": "cosine"}
        )
        self.image_collection = self.client.get_or_create_collection(
            name=IMAGE_COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    @staticmethod
    def _format_results(results: dict, source_type: str) -> list[dict]:
        """Convert ChromaDB query results to flat list of dicts."""
        items = []
        if not results["ids"] or not results["ids"][0]:
            return items
        for i in range(len(results["ids"][0])):
            item = {
                "id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
                "source_type": source_type,
                "image_path": results["metadatas"][0][i].get("image_path"),
            }
            items.append(item)
        return items

    @staticmethod
    def _text_id(content: str, metadata: dict) -> str:
        source = metadata.get("source", "")
        chunk_idx = metadata.get("chunk_index", 0)
        raw = f"{source}:{chunk_idx}:{content[:200]}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    @staticmethod
    def _image_id(image_path: str) -> str:
        return hashlib.sha256(image_path.encode()).hexdigest()[:16]

    @staticmethod
    def _sanitize_metadata(metadata: dict) -> dict:
        """ChromaDB only accepts str, int, float, bool metadata values."""
        clean = {}
        for k, v in metadata.items():
            if isinstance(v, (str, int, float, bool)):
                clean[k] = v
            elif v is None:
                clean[k] = ""
            else:
                clean[k] = str(v)
        return clean
