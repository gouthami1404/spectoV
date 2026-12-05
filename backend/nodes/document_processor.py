"""Unified document, image/screenshot, and audio validation, extraction, OCR, chunking, and vector indexing."""

from __future__ import annotations

import hashlib
import io
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pymupdf
from PIL import Image, UnidentifiedImageError

from backend.config import get_api_keys, get_model_names
from backend.nodes.llm_providers import call_with_timeout_and_retries
from backend.nodes.retrieval import get_vector_store
from backend.storage.db import delete_uploaded_document, find_duplicate_uploaded_doc_ids, save_uploaded_document

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_PDF_PAGES = 100

ALLOWED_EXTENSIONS = {
    ".pdf": "pdf",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".wav": "audio",
    ".mp3": "audio",
    ".ogg": "audio",
    ".m4a": "audio",
}

_OCR_ENGINE = None


def _get_ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_ENGINE = RapidOCR()
        except ImportError:
            return None
    return _OCR_ENGINE


def run_local_ocr_on_image_bytes(image_bytes: bytes) -> str:
    """Run local RapidOCR on PNG/JPEG/WEBP bytes and return extracted text lines."""
    ocr = _get_ocr_engine()
    if ocr is None:
        return ""
    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    arr = np.array(im)
    res, _ = ocr(arr)
    if not res:
        return ""
    lines = [str(item[1]).strip() for item in res if len(item) >= 2 and str(item[1]).strip()]
    return "\n".join(lines)


def sanitize_filename(filename: Optional[str]) -> str:
    if not filename or not filename.strip():
        raise ValueError("Missing filename.")
    if "\x00" in filename or ".." in filename:
        raise ValueError("Invalid filename (path traversal or null byte rejected).")
    base = Path(filename.replace("\\", "/")).name.strip()
    if not base or base in (".", ".."):
        raise ValueError("Invalid filename.")
    # Restrict unusual characters safely
    cleaned = re.sub(r"[^A-Za-z0-9._ \-()]", "_", base)
    return cleaned


def validate_upload_payload(
    raw: bytes,
    filename: Optional[str],
    content_type: Optional[str] = None,
) -> Tuple[str, str, str]:
    """
    Validate extension, file size, and magic/content integrity.
    Returns (sanitized_filename, file_type ['pdf'|'image'|'audio'], normalized_mime).
    Does NOT reject valid PDFs when browsers report alternate or generic MIME types.
    """
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext or 'none'}'. Allowed: .pdf, .png, .jpg, .jpeg, .webp, .wav, .mp3, .ogg"
        )

    if not raw or len(raw) == 0:
        raise ValueError(f"Uploaded file '{safe_name}' is empty (0 bytes).")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Uploaded file '{safe_name}' exceeds the 25 MB limit.")

    file_type = ALLOWED_EXTENSIONS[ext]
    ctype = (content_type or "").lower().strip()

    if file_type == "pdf":
        if b"%PDF-" not in raw[:1024]:
            raise ValueError(f"Corrupted or invalid PDF '{safe_name}': missing %PDF- signature.")
        try:
            doc = pymupdf.open(stream=raw, filetype="pdf")
            if doc.is_encrypted:
                doc.close()
                raise ValueError(f"Encrypted/password-protected PDF '{safe_name}' cannot be processed.")
            if doc.page_count <= 0:
                doc.close()
                raise ValueError(f"PDF '{safe_name}' contains zero pages.")
            doc.close()
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Corrupted or unreadable PDF '{safe_name}': {exc}") from exc
        return safe_name, "pdf", "application/pdf"

    if file_type == "image":
        try:
            im = Image.open(io.BytesIO(raw))
            im.verify()
            im2 = Image.open(io.BytesIO(raw))
            fmt = (im2.format or "").upper()
            if fmt not in {"PNG", "JPEG", "WEBP"}:
                raise ValueError(f"Unsupported actual image format '{fmt}' in '{safe_name}'.")
            mime_map = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
            return safe_name, "image", mime_map[fmt]
        except ValueError:
            raise
        except (UnidentifiedImageError, Exception) as exc:
            raise ValueError(f"Corrupted or invalid image file '{safe_name}': {exc}") from exc

    # Audio magic-byte check
    head = raw[:32]
    is_wav = head.startswith(b"RIFF") and b"WAVE" in head[:16]
    is_ogg = head.startswith(b"OggS")
    is_mp3 = head.startswith(b"ID3") or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)
    is_m4a = b"ftyp" in head[:16]
    if not (is_wav or is_ogg or is_mp3 or is_m4a):
        raise ValueError(f"Corrupted or invalid audio file '{safe_name}': unrecognized audio header.")
    mime_audio = ctype if ctype.startswith("audio/") else {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".ogg": "audio/ogg",
        ".m4a": "audio/mp4",
    }.get(ext, "audio/wav")
    return safe_name, "audio", mime_audio


async def _gemini_multimodal_extract(
    raw_bytes: bytes,
    mime_type: str,
    prompt: str,
) -> str:
    keys = get_api_keys()
    if not keys.get("gemini"):
        raise RuntimeError("GEMINI_API_KEY is not configured for real multimodal extraction.")
    from google import genai
    from google.genai import types

    model_id = get_model_names()["gemini"]["multimodal"]
    client = genai.Client(
        api_key=os.getenv("GEMINI_API_KEY"),
        http_options=types.HttpOptions(timeout=20000),
    )
    resp = await call_with_timeout_and_retries(
        lambda: client.models.generate_content(
            model=model_id,
            contents=[prompt, types.Part.from_bytes(data=raw_bytes, mime_type=mime_type)],
        ),
        provider="gemini",
        model_id=model_id,
        timeout_s=20.0,
        max_retries=2,
    )
    return (resp.text or "").strip()


def chunk_text(text: str, chunk_size: int = 550, overlap: int = 100) -> List[str]:
    clean = re.sub(r"[ \t]+", " ", text).strip()
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]
    chunks: List[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        if end < len(clean):
            # Prefer splitting on newline or sentence/word boundary
            split_pos = max(clean.rfind("\n", start + chunk_size // 2, end), clean.rfind(". ", start + chunk_size // 2, end), clean.rfind(" ", start + chunk_size // 2, end))
            if split_pos > start:
                end = split_pos + 1
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return chunks


async def process_and_index_upload(
    raw: bytes,
    filename: str,
    content_type: Optional[str],
    session_id: str,
    mode: str = "auto",
) -> Dict[str, Any]:
    """
    Validate, extract/OCR/transcribe, chunk, embed, and store any supported file
    (.pdf, .png, .jpg, .jpeg, .webp, .wav, .mp3, .ogg, .m4a) in the unified FAISS store.
    """
    safe_name, file_type, norm_mime = validate_upload_payload(raw, filename, content_type)
    keys = get_api_keys()
    effective_mode = "real" if (mode == "real" or (mode == "auto" and keys.get("gemini"))) else "mock"
    if mode == "real" and not keys.get("gemini"):
        raise RuntimeError("Real mode requested for document processing, but GEMINI_API_KEY is missing.")

    content_hash = hashlib.sha256(raw).hexdigest()
    doc_id = uuid.uuid4().hex[:12]
    created_at = datetime.now(timezone.utc).isoformat()
    page_texts: List[Tuple[int, str]] = []
    ocr_pages: List[int] = []
    page_count = 1
    extraction_methods: List[str] = []

    with tempfile.TemporaryDirectory(prefix="neuroroute_upload_") as tmpdir:
        tmp_path = Path(tmpdir) / safe_name
        tmp_path.write_bytes(raw)

        if file_type == "pdf":
            doc = pymupdf.open(str(tmp_path))
            try:
                page_count = min(doc.page_count, MAX_PDF_PAGES)
                for i in range(page_count):
                    page = doc.load_page(i)
                    page_num = i + 1
                    native_text = (page.get_text("text") or "").strip()

                    # Detect scanned / image-only pages when native text extraction is insufficient
                    if len(native_text) >= 40:
                        page_texts.append((page_num, native_text))
                        if "pymupdf" not in extraction_methods:
                            extraction_methods.append("pymupdf")
                    else:
                        pix = page.get_pixmap(dpi=180)
                        png_bytes = pix.tobytes("png")
                        ocr_text = run_local_ocr_on_image_bytes(png_bytes)
                        if "rapidocr" not in extraction_methods:
                            extraction_methods.append("rapidocr")

                        combined = "\n".join(p for p in [native_text, ocr_text] if p).strip()
                        # If real mode and OCR is sparse or page contains rich diagrams, enrich via Gemini Vision
                        if effective_mode == "real" and len(combined) < 40:
                            vision_text = await _gemini_multimodal_extract(
                                png_bytes,
                                "image/png",
                                f"Extract all text, tables, figures, and diagram details from page {page_num} of '{safe_name}'.",
                            )
                            if "gemini-vision" not in extraction_methods:
                                extraction_methods.append("gemini-vision")
                            combined = "\n".join(p for p in [combined, vision_text] if p).strip()

                        if combined:
                            ocr_pages.append(page_num)
                            page_texts.append((page_num, combined))
            finally:
                doc.close()

            if not page_texts:
                raise ValueError(
                    f"No readable text or OCR content could be extracted from '{safe_name}'."
                )

        elif file_type == "image":
            im = Image.open(str(tmp_path))
            dims = f"{im.width}x{im.height}"
            im.close()

            ocr_text = run_local_ocr_on_image_bytes(raw)
            if ocr_text:
                extraction_methods.append("rapidocr")

            parts: List[str] = []
            if ocr_text:
                parts.append(f"Extracted Text (OCR):\n{ocr_text}")

            if effective_mode == "real":
                vision_desc = await _gemini_multimodal_extract(
                    raw,
                    norm_mime,
                    (
                        "Carefully inspect this image/screenshot. "
                        "1) Transcribe all visible text, numbers, labels, and table rows accurately. "
                        "2) Describe any charts, diagrams, axes, trends, or UI components clearly."
                    ),
                )
                extraction_methods.append("gemini-vision")
                if vision_desc:
                    parts.append(f"Visual Analysis ({dims}):\n{vision_desc}")
            elif not ocr_text:
                parts.append(f"[MOCK Mode] Image metadata: {safe_name} ({dims}, {norm_mime}).")

            combined_img = "\n\n".join(parts).strip()
            if not combined_img:
                raise ValueError(f"Could not extract text or visual content from '{safe_name}'.")
            ocr_pages = [1]
            page_texts.append((1, combined_img))

        elif file_type == "audio":
            size_kb = round(len(raw) / 1024.0, 1)
            if effective_mode == "real":
                transcript = await _gemini_multimodal_extract(
                    raw,
                    norm_mime,
                    "Transcribe the spoken words and summarize key audio information accurately.",
                )
                extraction_methods.append("gemini-audio")
                if not transcript:
                    raise ValueError(f"Audio transcription returned empty content for '{safe_name}'.")
                page_texts.append((1, f"Audio Transcript ({safe_name}, {size_kb} KB):\n{transcript}"))
            else:
                extraction_methods.append("mock-audio")
                page_texts.append((1, f"[MOCK Audio Transcript] Uploaded audio '{safe_name}' ({size_kb} KB, {norm_mime})."))

    # Build chunks with preserved page numbers
    chunk_docs: List[Dict[str, Any]] = []
    db_chunks: List[Dict[str, Any]] = []
    for page_num, ptext in page_texts:
        pieces = chunk_text(ptext, chunk_size=550, overlap=100)
        for c_idx, piece in enumerate(pieces):
            cid = f"{doc_id}-p{page_num}-c{c_idx}"
            db_chunks.append(
                {
                    "chunk_id": cid,
                    "page_number": page_num,
                    "chunk_index": c_idx,
                    "content": piece,
                }
            )
            chunk_docs.append(
                {
                    "id": cid,
                    "doc_id": doc_id,
                    "session_id": session_id,
                    "domain": f"uploaded:{file_type}",
                    "title": f"{safe_name} (Page {page_num})",
                    "filename": safe_name,
                    "file_type": file_type,
                    "page_number": page_num,
                    "chunk_index": c_idx,
                    "content": piece,
                    "status": "indexed",
                    "content_hash": content_hash,
                    "created_at": created_at,
                    "is_uploaded": True,
                }
            )

    if not chunk_docs:
        raise ValueError(f"Document '{safe_name}' yielded zero indexable chunks.")

    # Deduplicate / replace any prior upload of the same file in the same session so re-indexing never duplicates chunks
    store = get_vector_store()
    for old_id in find_duplicate_uploaded_doc_ids(session_id=session_id, filename=safe_name, content_hash=content_hash):
        store.remove_document_chunks(old_id)
        delete_uploaded_document(old_id)

    # Index into the unified FAISS retrieval store & persist to SQLite
    store.add_uploaded_chunks(chunk_docs)

    full_preview = "\n\n".join(f"[Page {p}] {t}" for p, t in page_texts)[:600]
    doc_record = {
        "doc_id": doc_id,
        "session_id": session_id,
        "filename": safe_name,
        "file_type": file_type,
        "mime_type": norm_mime,
        "size_bytes": len(raw),
        "page_count": page_count,
        "ocr_pages": ocr_pages,
        "chunk_count": len(chunk_docs),
        "extraction_method": " + ".join(extraction_methods),
        "preview_text": full_preview,
        "status": "indexed",
        "content_hash": content_hash,
        "mode": effective_mode,
        "created_at": created_at,
    }
    save_uploaded_document(doc_record, db_chunks)
    return doc_record
