"""Image embedding using OpenCLIP for cross-modal retrieval."""

import torch
import open_clip
from PIL import Image

from app.config import CLIP_MODEL, CLIP_PRETRAINED


class ImageEmbedder:
    """Singleton wrapper for OpenCLIP image and text-to-image embedding."""

    _instance: "ImageEmbedder | None" = None

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL, pretrained=CLIP_PRETRAINED, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
        self.dimension = self.model.visual.output_dim

    @classmethod
    def get_instance(cls) -> "ImageEmbedder":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def embed_image(self, image_path: str) -> list[float]:
        """Embed a single image file."""
        image = self.preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model.encode_image(image)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze().cpu().tolist()

    def embed_image_batch(self, image_paths: list[str]) -> list[list[float]]:
        """Batch embed multiple images."""
        if not image_paths:
            return []
        images = []
        valid_indices = []
        for i, path in enumerate(image_paths):
            try:
                img = self.preprocess(Image.open(path).convert("RGB"))
                images.append(img)
                valid_indices.append(i)
            except Exception:
                continue

        if not images:
            return []

        batch = torch.stack(images).to(self.device)
        with torch.no_grad():
            features = self.model.encode_image(batch)
            features = features / features.norm(dim=-1, keepdim=True)

        # Return embeddings aligned with valid_indices
        result = [None] * len(image_paths)
        for idx, feat in zip(valid_indices, features):
            result[idx] = feat.cpu().tolist()
        return [r for r in result if r is not None]

    def embed_text_for_image_search(self, text: str) -> list[float]:
        """Embed text using CLIP text encoder for cross-modal image search."""
        tokens = self.tokenizer([text]).to(self.device)
        with torch.no_grad():
            features = self.model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze().cpu().tolist()
