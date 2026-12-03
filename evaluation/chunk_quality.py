

from collections import Counter
import re

_BIB_PATTERNS = (
    r"^\s*\[\d+\]\s",              
    r"^\s*References\s*$",
    r"^\s*Bibliography\s*$",
    r"\bIn Proceedings of\b",
    r"\barXiv preprint\b",
    r"\bpp\.\s*\d+\s*[-–]\s*\d+",  
    r"\bet al\.\s*\d{4}\b",
)

MIN_SOURCE_CHARS = 200
MIN_ALPHA_RATIO = 0.55
MAX_BRACKET_DENSITY = 1.5

def is_reference_chunk(text:str) -> bool:
    """True when the chunk is a reference list rather than prose."""
    if not text:
        return True
    hits = sum(1 for p in _BIB_PATTERNS if re.search(p, text, re.M))
    density = len(re.findall(r"\[d+\]", text)) / max(1.0, len(text) / 200)
    return hits >= 2 or density > MAX_BRACKET_DENSITY


def is_low_content_chunk(text:str) -> bool:
    if not text or len(text) < MIN_SOURCE_CHARS:
        return True
    alpha = sum(c.isalpha() or c.isspace() for c in text)
    return (alpha / len(text)) < MIN_ALPHA_RATIO

def source_rejection_reason(chunk: dict[str, any]) -> str|None:
    """Return a tag if this chunk must not be used as a question source."""
    text = chunk.get("text") or ""
    if is_low_content_chunk(text):
        return "low_content"
    if is_reference_chunk(text):
        return "reference_list"
    return None


def filter_source_chunks(chunks: list[dict[str, any]]) -> tuple[list, dict]:
    """Split chunks into (usable_as_source, rejection_counts)."""

    usable, reasons = [], Counter()
    for c in chunks:
        tag = source_rejection_reason(c)
        if tag is None:
            usable.append(c)
        else:
            reasons[tag] += 1
    return usable, dict(reasons)

