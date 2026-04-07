"""Text embedding using sentence-transformers."""

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL


class TextEmbedder:
    """Singleton wrapper for sentence-transformers text embedding."""

    _instance: "TextEmbedder | None" = None

    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.dimension = self.model.get_sentence_embedding_dimension()

    @classmethod
    def get_instance(cls) -> "TextEmbedder":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def embed(self, text: str) -> list[float]:
        """Embed a single text string."""
        embedding = self.model.encode(text, normalize_embeddings=True)
        return embedding.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts efficiently in batch."""
        if not texts:
            return []
        embeddings = self.model.encode(texts, normalize_embeddings=True, batch_size=32)
        return embeddings.tolist()
