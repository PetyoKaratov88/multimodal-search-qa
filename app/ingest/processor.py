"""Document processor for PDF, DOCX, TXT, and image files."""

import os
import io
import hashlib
from pathlib import Path
from dataclasses import dataclass, field

import fitz  # PyMuPDF
from docx import Document as DocxDocument
from PIL import Image

from app.config import SUPPORTED_TEXT_EXTENSIONS, SUPPORTED_IMAGE_EXTENSIONS

# Minimum characters on a page before OCR kicks in
_OCR_TEXT_THRESHOLD = 50


@dataclass
class ProcessedDocument:
    """A processed document chunk or image."""
    content: str  # Text content (empty for images)
    metadata: dict = field(default_factory=dict)
    image_path: str | None = None  # Path to extracted/original image
    doc_type: str = "text"  # "text" or "image"


def process_single_file(file_path: str, image_output_dir: str | None = None) -> list[ProcessedDocument]:
    """Process a single supported file and return extracted documents."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if image_output_dir is None:
        image_output_dir = str(path.parent / "_extracted_images")
    os.makedirs(image_output_dir, exist_ok=True)

    ext = path.suffix.lower()
    if ext == ".pdf":
        return _process_pdf(str(path), image_output_dir)
    elif ext in {".docx", ".doc"}:
        return _process_docx(str(path), image_output_dir)
    elif ext in {".txt", ".md"}:
        return _process_text(str(path))
    elif ext in SUPPORTED_IMAGE_EXTENSIONS:
        return _process_image(str(path))
    else:
        return []


def process_folder(folder_path: str, image_output_dir: str | None = None) -> list[ProcessedDocument]:
    """Scan a folder recursively and process all supported files."""
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    if image_output_dir is None:
        image_output_dir = str(folder / "_extracted_images")
    os.makedirs(image_output_dir, exist_ok=True)

    documents = []
    for file_path in sorted(folder.rglob("*")):
        if file_path.is_dir() or file_path.name.startswith("_"):
            continue

        ext = file_path.suffix.lower()
        try:
            if ext == ".pdf":
                docs = _process_pdf(str(file_path), image_output_dir)
                text_count = sum(1 for d in docs if d.doc_type == "text")
                img_count = sum(1 for d in docs if d.doc_type == "image")
                print(f"PDF {file_path.name}: {text_count} text pages, {img_count} images extracted")
                documents.extend(docs)
            elif ext in {".docx", ".doc"}:
                documents.extend(_process_docx(str(file_path), image_output_dir))
            elif ext in {".txt", ".md"}:
                documents.extend(_process_text(str(file_path)))
            elif ext in SUPPORTED_IMAGE_EXTENSIONS:
                documents.extend(_process_image(str(file_path)))
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            continue

    total_text = sum(1 for d in documents if d.doc_type == "text")
    total_img = sum(1 for d in documents if d.doc_type == "image")
    print(f"Total processed: {total_text} text docs, {total_img} image docs from {folder_path}")
    return documents


def _process_pdf(file_path: str, image_output_dir: str) -> list[ProcessedDocument]:
    """Extract text pages, embedded images, AND page renders from a PDF.

    Four-layer extraction:
      1. Text per page (structured text extraction)
      1b. OCR fallback via Gemma 4 vision when text extraction yields too little
      2. Embedded raster images (get_images — photos, logos)
      3. Full page render at 200 DPI (catches vector charts, diagrams, tables,
         complex layouts that get_images misses)
    """
    docs = []
    pdf = fitz.open(file_path)
    total_pages = len(pdf)
    seen_hashes = set()  # Avoid duplicate images across layers
    ocr_pages = []  # (page_num, page_img_bytes) for deferred OCR

    for page_num in range(total_pages):
        page = pdf[page_num]

        # --- Layer 1: Extract text ---
        text = page.get_text().strip()
        needs_ocr = len(text) < _OCR_TEXT_THRESHOLD

        if text and not needs_ocr:
            docs.append(ProcessedDocument(
                content=text,
                metadata={
                    "source": file_path,
                    "page": page_num + 1,
                    "total_pages": total_pages,
                    "file_type": "pdf",
                    "extraction": "text",
                },
                doc_type="text",
            ))

        # --- Layer 1b: Queue OCR for pages with little/no text ---
        if needs_ocr:
            try:
                mat = fitz.Matrix(200 / 72, 200 / 72)
                pix = page.get_pixmap(matrix=mat)
                ocr_pages.append((page_num, pix.tobytes("png")))
            except Exception:
                pass

        # --- Layer 2: Embedded raster images (photos, logos, etc.) ---
        for img_idx, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            try:
                base_image = pdf.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
            except Exception:
                continue

            # Skip very tiny images (decorative icons, bullets, spacers)
            try:
                pil_img = Image.open(io.BytesIO(image_bytes))
                if pil_img.width < 30 or pil_img.height < 30:
                    continue
            except Exception:
                continue

            img_hash = hashlib.md5(image_bytes).hexdigest()[:8]
            if img_hash in seen_hashes:
                continue
            seen_hashes.add(img_hash)

            img_name = f"{Path(file_path).stem}_p{page_num+1}_img{img_idx}_{img_hash}.{image_ext}"
            img_path = os.path.join(image_output_dir, img_name)
            with open(img_path, "wb") as f:
                f.write(image_bytes)

            docs.append(ProcessedDocument(
                content=f"Embedded image from {Path(file_path).name}, page {page_num + 1}",
                metadata={
                    "source": file_path,
                    "page": page_num + 1,
                    "file_type": "pdf",
                    "image_index": img_idx,
                    "extraction": "embedded",
                },
                image_path=img_path,
                doc_type="image",
            ))

        # --- Layer 3: Full page render (catches vector graphics, charts, diagrams) ---
        # Strategy:
        #   - Vector drawings (charts, diagrams, shapes) → ALWAYS render
        #     (Layer 2 can't extract these — they're not raster images)
        #   - Pages with images but little text → render (complex visual layout)
        #   - Pure text pages → skip (Layer 1 already captured the content)
        #   - Near-empty pages → skip (nothing useful)
        has_drawings = len(page.get_drawings()) > 0
        has_images = len(page.get_images(full=True)) > 0
        has_little_text = len(text) < 200

        should_render = (
            has_drawings  # vector charts, diagrams, shapes — most important
            or (has_images and has_little_text)  # image-heavy page with minimal text
            or (not text and not needs_ocr and (has_drawings or has_images))  # visual-only page
        )
        if should_render:
            try:
                # Render at 200 DPI (good balance of quality vs size)
                mat = fitz.Matrix(200 / 72, 200 / 72)
                pix = page.get_pixmap(matrix=mat)
                page_img_bytes = pix.tobytes("png")

                page_hash = hashlib.md5(page_img_bytes).hexdigest()[:8]
                if page_hash not in seen_hashes:
                    seen_hashes.add(page_hash)
                    page_img_name = f"{Path(file_path).stem}_p{page_num+1}_render_{page_hash}.png"
                    page_img_path = os.path.join(image_output_dir, page_img_name)
                    with open(page_img_path, "wb") as f:
                        f.write(page_img_bytes)

                    docs.append(ProcessedDocument(
                        content=f"Full page render of {Path(file_path).name}, page {page_num + 1}",
                        metadata={
                            "source": file_path,
                            "page": page_num + 1,
                            "file_type": "pdf",
                            "extraction": "page_render",
                            "has_drawings": has_drawings,
                        },
                        image_path=page_img_path,
                        doc_type="image",
                    ))
            except Exception:
                pass

    pdf.close()

    # Log extraction stats
    text_docs = sum(1 for d in docs if d.doc_type == "text")
    embedded_imgs = sum(1 for d in docs if d.doc_type == "image" and d.metadata.get("extraction") == "embedded")
    render_imgs = sum(1 for d in docs if d.doc_type == "image" and d.metadata.get("extraction") == "page_render")
    print(f"  Layers 1-3: {text_docs} text, {embedded_imgs} embedded images, {render_imgs} page renders, {len(ocr_pages)} pages queued for OCR")

    # --- Layer 1b (deferred): Run OCR on pages with insufficient text ---
    if ocr_pages:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from app.embeddings.ocr import VisionOCR
        ocr = VisionOCR.get_instance()
        print(f"Running Gemma 4 OCR on {len(ocr_pages)} scanned page(s) from {Path(file_path).name}...")

        def _ocr_one(page_num_and_bytes):
            pn, img_bytes = page_num_and_bytes
            return pn, ocr.extract_text_from_bytes(img_bytes)

        if len(ocr_pages) <= 2:
            # Sequential for tiny batches
            ocr_results = [_ocr_one(p) for p in ocr_pages]
        else:
            ocr_results = []
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = {executor.submit(_ocr_one, p): p for p in ocr_pages}
                for future in as_completed(futures):
                    ocr_results.append(future.result())

        for page_num, ocr_text in ocr_results:
            if ocr_text:
                docs.append(ProcessedDocument(
                    content=ocr_text,
                    metadata={
                        "source": file_path,
                        "page": page_num + 1,
                        "total_pages": total_pages,
                        "file_type": "pdf",
                        "extraction": "ocr_gemma4",
                    },
                    doc_type="text",
                ))

    return docs


def _process_docx(file_path: str, image_output_dir: str) -> list[ProcessedDocument]:
    """Extract text and images from a DOCX file."""
    docs = []
    docx = DocxDocument(file_path)

    # Extract text from paragraphs
    full_text = []
    for para in docx.paragraphs:
        if para.text.strip():
            full_text.append(para.text.strip())

    if full_text:
        docs.append(ProcessedDocument(
            content="\n\n".join(full_text),
            metadata={
                "source": file_path,
                "file_type": "docx",
                "paragraphs": len(full_text),
            },
            doc_type="text",
        ))

    # Extract tables
    for table_idx, table in enumerate(docx.tables):
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            rows.append(" | ".join(cells))
        if rows:
            table_text = "\n".join(rows)
            docs.append(ProcessedDocument(
                content=f"Table {table_idx + 1}:\n{table_text}",
                metadata={
                    "source": file_path,
                    "file_type": "docx",
                    "content_type": "table",
                    "table_index": table_idx,
                },
                doc_type="text",
            ))

    # Extract embedded images
    for rel_id, rel in docx.part.rels.items():
        if "image" in rel.reltype:
            try:
                image_data = rel.target_part.blob
                img_hash = hashlib.md5(image_data).hexdigest()[:8]
                ext = Path(rel.target_ref).suffix or ".png"
                img_name = f"{Path(file_path).stem}_{img_hash}{ext}"
                img_path = os.path.join(image_output_dir, img_name)
                with open(img_path, "wb") as f:
                    f.write(image_data)

                docs.append(ProcessedDocument(
                    content=f"Image from {Path(file_path).name}",
                    metadata={
                        "source": file_path,
                        "file_type": "docx",
                    },
                    image_path=img_path,
                    doc_type="image",
                ))
            except Exception:
                continue

    return docs


def _process_text(file_path: str) -> list[ProcessedDocument]:
    """Process a plain text file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read().strip()

    if not content:
        return []

    return [ProcessedDocument(
        content=content,
        metadata={
            "source": file_path,
            "file_type": Path(file_path).suffix.lstrip("."),
        },
        doc_type="text",
    )]


def _process_image(file_path: str) -> list[ProcessedDocument]:
    """Process a standalone image file."""
    try:
        img = Image.open(file_path)
        img.verify()
    except Exception:
        return []

    return [ProcessedDocument(
        content=f"Image: {Path(file_path).name}",
        metadata={
            "source": file_path,
            "file_type": "image",
            "format": Path(file_path).suffix.lstrip("."),
        },
        image_path=file_path,
        doc_type="image",
    )]
