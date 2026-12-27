"""Text normalization, tokenization and sentence-aware chunking.

This module is the foundation every other component builds on. It handles
three writing systems that appear in Pakistani text:

* English (Latin script)
* Roman Urdu (Urdu written in Latin script, e.g. "mujhe university jana hai")
* Urdu script (Arabic-based script, e.g. "مجھے یونیورسٹی جانا ہے")

Normalization is deliberately conservative: it removes noise that hurts
retrieval (extra whitespace, zero-width characters, Arabic presentation
variants, Urdu diacritics) without destroying meaning.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field

# Arabic-script variants that Urdu text commonly mixes up. Mapping them to a
# single canonical form means "یونیورسٹی" typed with Arabic Yeh (ي) still
# matches the same word typed with Urdu Yeh (ی) during retrieval.
_URDU_VARIANTS = {
    "ي": "ی",  # Arabic Yeh -> Urdu Yeh
    "ك": "ک",  # Arabic Kaf -> Urdu Kaf
    "ه": "ہ",  # Arabic Heh -> Urdu Heh goal
    "ة": "ہ",  # Teh marbuta -> Heh goal
    "ؤ": "و",
    "إ": "ا",
    "أ": "ا",
    "ٱ": "ا",
}
# Urdu/Arabic diacritics (zabar, zer, pesh, shadda ...) — rarely typed, and
# when present they break exact token matching, so they are stripped.
_DIACRITICS = re.compile(r"[ً-ٰٟ]")
_ZERO_WIDTH = re.compile(r"[​-‏‪-‮﻿]")
_WHITESPACE = re.compile(r"\s+")
# Word tokens: Latin letters/digits (covers English + Roman Urdu) and
# Arabic-script letters (covers Urdu script). Internal apostrophes kept.
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[؀-ۿ]+")
_SENTENCE_END = re.compile(r"(?<=[.!?؟۔])\s+")

# Roman Urdu spelling variants normalized to one canonical token so that
# "nahi", "nahin" and "nhi" retrieve the same chunks.
ROMAN_URDU_VARIANTS = {
    "nahin": "nahi", "nhi": "nahi", "nahe": "nahi",
    "hai": "hai", "ha": "hai", "h": "hai",
    "mein": "mein", "main": "mein", "me": "mein",
    "kya": "kya", "kia": "kya",
    "bhi": "bhi", "bi": "bhi",
    "aur": "aur", "or": "aur",
    "chahiye": "chahiye", "chaiye": "chahiye",
    "mujhe": "mujhe", "mujhy": "mujhe", "mje": "mujhe",
    "aap": "aap", "ap": "aap",
    "kyun": "kyun", "kyunke": "kyunke", "kyuke": "kyunke",
}


def normalize_text(text: str) -> str:
    """Canonicalize raw text for indexing and matching (keeps case of words
    for display; tokenization lowercases separately)."""
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = _DIACRITICS.sub("", text)
    for src, dst in _URDU_VARIANTS.items():
        text = text.replace(src, dst)
    text = text.replace("ـ", "")  # tatweel/kashida stretching
    return _WHITESPACE.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with Roman Urdu variant normalization."""
    tokens = []
    for raw in _TOKEN.findall(normalize_text(text)):
        tok = raw.lower()
        tokens.append(ROMAN_URDU_VARIANTS.get(tok, tok))
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split on English (. ! ?) and Urdu (؟ ۔) sentence terminators."""
    parts = [s.strip() for s in _SENTENCE_END.split(normalize_text(text))]
    return [s for s in parts if s]


def detect_language(text: str) -> str:
    """Heuristic language tag: 'ur' (Urdu script), 'roman-urdu', or 'en'."""
    if re.search(r"[؀-ۿ]", text):
        return "ur"
    tokens = set(tokenize(text))
    roman_markers = {"hai", "nahi", "mein", "kya", "bhi", "aur", "mujhe",
                     "aap", "kyun", "chahiye", "karna", "hota", "tha", "thi"}
    if len(tokens & roman_markers) >= 2:
        return "roman-urdu"
    return "en"


@dataclass
class Document:
    """A source document before chunking."""
    doc_id: str
    text: str
    source: str = "inline"
    metadata: dict = field(default_factory=dict)

    @property
    def language(self) -> str:
        return detect_language(self.text)


@dataclass
class Chunk:
    """One retrievable unit. `chunk_id` is stable and citable: answers cite
    it as [doc_id#c3] so a reader can trace every claim to its source."""
    chunk_id: str
    doc_id: str
    text: str
    source: str = "inline"
    section: str = ""
    position: int = 0
    language: str = "en"
    metadata: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return f"[{self.chunk_id}]"

    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:12]


def chunk_document(
    doc: Document,
    max_chars: int = 800,
    overlap_chars: int = 150,
) -> list[Chunk]:
    """Sentence-aware chunking with overlap.

    Sentences are packed into chunks up to `max_chars`; the tail sentences
    of each chunk (up to `overlap_chars`) seed the next chunk so context is
    not lost at boundaries. Markdown headings (# ...) update the current
    section, which is stored in chunk metadata.
    """
    if max_chars <= 0 or overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("require 0 <= overlap_chars < max_chars")

    # Split into (section, paragraph) blocks first so headings attach to
    # the text that follows them.
    blocks: list[tuple[str, str]] = []
    section = ""
    for line in doc.text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            section = stripped.lstrip("#").strip()
        elif stripped:
            blocks.append((section, stripped))

    chunks: list[Chunk] = []
    current: list[tuple[str, str]] = []  # (sentence, section)
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if not current:
            return
        text = " ".join(sent for sent, _ in current)
        idx = len(chunks)
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}#c{idx}",
            doc_id=doc.doc_id,
            text=text,
            source=doc.source,
            section=current[-1][1],
            position=idx,
            language=detect_language(text),
            metadata=dict(doc.metadata),
        ))
        # Carry overlap: keep trailing sentences within the overlap budget.
        carry: list[tuple[str, str]] = []
        carry_len = 0
        for sent, sec in reversed(current):
            if carry_len + len(sent) > overlap_chars:
                break
            carry.insert(0, (sent, sec))
            carry_len += len(sent) + 1
        current = carry
        current_len = carry_len

    for block_section, paragraph in blocks:
        for sentence in split_sentences(paragraph) or [paragraph]:
            # A single sentence longer than the budget is hard-split.
            pieces = [sentence[i:i + max_chars]
                      for i in range(0, len(sentence), max_chars)] \
                if len(sentence) > max_chars else [sentence]
            for piece in pieces:
                if current and current_len + len(piece) + 1 > max_chars:
                    flush()
                current.append((piece, block_section))
                current_len += len(piece) + 1
    # Final flush without overlap carry.
    if current:
        text = " ".join(sent for sent, _ in current)
        # Avoid emitting a chunk that is only the overlap of the previous.
        if not chunks or text != chunks[-1].text:
            idx = len(chunks)
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}#c{idx}",
                doc_id=doc.doc_id,
                text=text,
                source=doc.source,
                section=current[-1][1],
                position=idx,
                language=detect_language(text),
                metadata=dict(doc.metadata),
            ))
    return chunks
