"""Gemma 4 vision-based OCR for scanned PDFs and images with text."""

import base64
import os

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL


class VisionOCR:
    """Extract text from images using the multimodal LLM as an OCR engine."""

    _instance: "VisionOCR | None" = None

    def __init__(self):
        self.llm = ChatOllama(
            base_url=OLLAMA_BASE_URL,
            model=OLLAMA_MODEL,
            temperature=0,
        )

    @classmethod
    def get_instance(cls) -> "VisionOCR":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def extract_text(self, image_path: str) -> str:
        """Extract all readable text from an image using Gemma 4 vision."""
        if not image_path or not os.path.exists(image_path):
            return ""

        try:
            with open(image_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")

            message = HumanMessage(content=[
                {"type": "text", "text": (
                    "Extract ALL text visible in this image. "
                    "Reproduce the text exactly as it appears — preserve headings, "
                    "paragraphs, bullet points, table structures, and reading order. "
                    "If there are tables, format them with | separators. "
                    "Do NOT describe the image — only output the extracted text. "
                    "If no text is visible, respond with exactly: [NO TEXT]"
                )},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            ])

            response = self.llm.invoke([message])
            text = response.content.strip()

            if text == "[NO TEXT]" or not text:
                return ""
            return text
        except Exception as e:
            print(f"OCR failed for {image_path}: {e}")
            return ""

    def extract_text_from_bytes(self, image_bytes: bytes) -> str:
        """Extract text from raw image bytes."""
        try:
            img_b64 = base64.b64encode(image_bytes).decode("utf-8")

            message = HumanMessage(content=[
                {"type": "text", "text": (
                    "Extract ALL text visible in this image. "
                    "Reproduce the text exactly as it appears — preserve headings, "
                    "paragraphs, bullet points, table structures, and reading order. "
                    "If there are tables, format them with | separators. "
                    "Do NOT describe the image — only output the extracted text. "
                    "If no text is visible, respond with exactly: [NO TEXT]"
                )},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            ])

            response = self.llm.invoke([message])
            text = response.content.strip()

            if text == "[NO TEXT]" or not text:
                return ""
            return text
        except Exception as e:
            print(f"OCR from bytes failed: {e}")
            return ""
