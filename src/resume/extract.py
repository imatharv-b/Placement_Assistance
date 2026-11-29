"""Text extraction from resume files (PDF / DOCX / TXT).

Kept separate from parsing so the parser can be tested on plain strings and so
a better extractor (OCR, layout-aware) can be dropped in later.
"""
from __future__ import annotations

import re
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


def _from_pdf(path: Path) -> str:
    try:
        import pdfplumber
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pdfplumber is required for PDF resumes: pip install pdfplumber") from exc

    parts: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            parts.append(page.extract_text() or "")
    return "\n".join(parts)


def _from_docx(path: Path) -> str:
    try:
        import docx
    except ImportError as exc:  # pragma: no cover
        raise ImportError("python-docx is required for DOCX resumes: pip install python-docx") from exc

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:            # skills are often in tables
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def clean_text(text: str) -> str:
    """Normalise whitespace and bullet glyphs without destroying line structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[•●▪·⁃∙]", "- ", text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def extract_text(path: str | Path) -> str:
    """Read any supported resume file into clean plain text."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported resume format '{suffix}'. Supported: {sorted(SUPPORTED)}")

    if suffix == ".pdf":
        raw = _from_pdf(path)
    elif suffix == ".docx":
        raw = _from_docx(path)
    else:
        raw = path.read_text(encoding="utf-8", errors="ignore")

    text = clean_text(raw)
    if len(text) < 50:
        raise ValueError(
            f"Extracted only {len(text)} characters from {path.name}. "
            "The file may be a scanned image - OCR would be needed."
        )
    return text


__all__ = ["extract_text", "clean_text", "SUPPORTED"]
