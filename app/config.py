import os

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:e4b")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_data")
DATA_PATH = os.getenv("DATA_PATH", "./data")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CLIP_MODEL = os.getenv("CLIP_MODEL", "ViT-B-32")
CLIP_PRETRAINED = os.getenv("CLIP_PRETRAINED", "laion2b_s34b_b79k")

TEXT_COLLECTION = "text_documents"
IMAGE_COLLECTION = "image_documents"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K_TEXT = 5
TOP_K_IMAGES = 3
MAX_ITERATIONS = 3

HALLUCINATION_THRESHOLD = 0.3  # Retry if score exceeds this

SUPPORTED_TEXT_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md"}
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
