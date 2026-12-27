"""Document ingestion: load .txt / .md files (and .pdf when the optional
`pypdf` package is installed) into `Document` objects ready for chunking.
"""

from __future__ import annotations

import re
from pathlib import Path

from .text import Document

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown", ".pdf"}


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "document"


def load_file(path: str | Path) -> Document:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        text = path.read_text(encoding="utf-8", errors="replace")
    elif suffix == ".pdf":
        text = _load_pdf(path)
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: "
            f"{sorted(SUPPORTED_SUFFIXES)}")
    return Document(doc_id=_slug(path.stem), text=text, source=str(path),
                    metadata={"filename": path.name, "suffix": suffix})


def _load_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "PDF ingestion needs the optional 'pypdf' package: "
            "pip install pypdf  (or pip install -e '.[pdf]')") from exc
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        pages.append(f"# Page {i}\n{page.extract_text() or ''}")
    return "\n\n".join(pages)


def load_directory(directory: str | Path) -> list[Document]:
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"No such directory: {directory}")
    docs = []
    seen: dict[str, int] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            doc = load_file(path)
            # Guarantee unique doc_ids even if two folders share a filename.
            if doc.doc_id in seen:
                seen[doc.doc_id] += 1
                doc.doc_id = f"{doc.doc_id}-{seen[doc.doc_id]}"
            else:
                seen[doc.doc_id] = 1
            docs.append(doc)
    return docs


def document_from_text(text: str, doc_id: str, source: str = "api") -> Document:
    if not text.strip():
        raise ValueError("Document text must not be empty")
    return Document(doc_id=_slug(doc_id), text=text, source=source)
