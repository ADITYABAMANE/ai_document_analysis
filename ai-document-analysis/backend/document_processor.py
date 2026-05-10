"""
document_processor.py
Handles text extraction from PDF, DOCX, and TXT files.
"""
import os
import io
from pathlib import Path


def extract_text(file_bytes: bytes, filename: str) -> str:
    """
    Extract raw text from a file based on its extension.
    Supports: .pdf, .docx, .txt, .md
    """
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        return _extract_pdf(file_bytes)
    elif ext in (".docx", ".doc"):
        return _extract_docx(file_bytes)
    elif ext in (".txt", ".md", ".csv"):
        return file_bytes.decode("utf-8", errors="replace")
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def _extract_pdf(data: bytes) -> str:
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=data, filetype="pdf")
        pages = []
        for i, page in enumerate(doc):
            text = page.get_text("text")
            if text.strip():
                pages.append(f"[Page {i+1}]\n{text.strip()}")
        return "\n\n".join(pages)
    except ImportError:
        raise ImportError("PyMuPDF not installed. Run: pip install PyMuPDF")


def _extract_docx(data: bytes) -> str:
    try:
        from docx import Document
        doc = Document(io.BytesIO(data))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)
    except ImportError:
        raise ImportError("python-docx not installed. Run: pip install python-docx")


def chunk_text(text: str, max_chars: int = 12000) -> list[str]:
    """
    Split text into chunks that fit within token limits.
    Uses paragraph-aware splitting to preserve context.
    """
    paragraphs = text.split("\n\n")
    chunks, current, current_len = [], [], 0

    for para in paragraphs:
        plen = len(para)
        if current_len + plen > max_chars and current:
            chunks.append("\n\n".join(current))
            current, current_len = [], 0
        current.append(para)
        current_len += plen

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def word_count(text: str) -> int:
    return len(text.split())


def estimate_read_time(text: str) -> int:
    """Returns estimated reading time in minutes (avg 200 wpm)."""
    return max(1, round(word_count(text) / 200))
