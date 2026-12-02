"""Structure-aware chunking.

1. Split each page on markdown headings so a chunk never mixes two sections.
2. Keep tables whole (splitting a table destroys its meaning) and tag them type=table.
3. Recursively split long sections on paragraph -> line -> sentence boundaries
   with overlap, so no fact is cut in half.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from finsight.ingestion.loaders import LoadedDocument

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
TABLE_BLOCK_RE = re.compile(r"(?:^\|.*\|[ \t]*\n?){2,}", re.MULTILINE)
SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def _split_recursive(text: str, size: int, overlap: int, seps: list[str] = SEPARATORS) -> list[str]:
    """[W1] TODO - Recursive character splitting (Module 6, Session 4: chunking strategies).

    Requirements (see tests/test_chunker.py):
      - If `text` fits in `size`, return [text] (or [] if empty).
      - Otherwise split on the FIRST separator in `seps` that occurs in the text
        (paragraph -> line -> sentence -> word) and greedily pack parts into pieces <= size.
      - A part that is itself longer than `size` must be split recursively with the remaining separators.
      - Consecutive pieces should share ~`overlap` characters so facts are not cut in half.
      - If no separator exists, fall back to a fixed-size sliding window.
      - Every returned piece must be <= size characters and stripped.
    """

    text = text.strip()
    if size <= 0:
        return []
    if not text:
        return []
    if len(text) <= size:
        return [text]

    overlap = max(0, min(overlap, size - 1))

    separator_index = next(
        (i for i, separator in enumerate(seps) if separator and separator in text),
        None,
    )

    raw_pieces: list[str] = []
    if separator_index is not None:
        separator = seps[separator_index]
        remaining_seps = seps[separator_index + 1 :]
        parts = [part.strip() for part in text.split(separator) if part.strip()]
        buffer = ""

        for part in parts:
            if len(part) > size:
                if buffer:
                    raw_pieces.append(buffer.strip())
                    buffer = ""
                raw_pieces.extend(_split_recursive(part, size, overlap, remaining_seps))
                continue

            joiner = separator if buffer else ""
            candidate = f"{buffer}{joiner}{part}".strip()
            if len(candidate) <= size:
                buffer = candidate
            else:
                if buffer:
                    raw_pieces.append(buffer.strip())
                buffer = part

        if buffer:
            raw_pieces.append(buffer.strip())
    else:
        # With no usable separator, move a fixed-size window across the text.
        step = max(1, size - overlap)
        for start in range(0, len(text), step):
            piece = text[start : start + size].strip()
            if piece:
                raw_pieces.append(piece)

    if not raw_pieces:
        return []

    pieces: list[str] = [raw_pieces[0]]
    for piece in raw_pieces[1:]:
        previous = pieces[-1]
        overlap_text = previous[-overlap:].strip() if overlap else ""
        if overlap_text and not piece.startswith(overlap_text):
            joiner = "\n" if "\n" in overlap_text else " "
            max_overlap = max(0, size - len(piece) - 1)
            overlap_text = overlap_text[-max_overlap:] if max_overlap else ""
            candidate = f"{overlap_text}{joiner}{piece}".strip() if overlap_text else piece
            if len(candidate) > size:
                candidate = piece
        else:
            candidate = piece
        pieces.append(candidate.strip())

    return [piece for piece in pieces if piece and len(piece) <= size]


def _sections(text: str) -> list[tuple[str, str]]:
    """[W1] TODO - Split a page into (heading_path, body) pairs using markdown headings.

    Example: '## Financial Highlights' followed by '### Asset Quality' gives the heading path
    'Report > Financial Highlights > Asset Quality' for the text under it.
      - Use HEADING_RE. Keep a stack of (level, title); pop deeper-or-equal levels on a new heading.
      - Text before the first heading gets the heading path "".
      - Skip sections whose body is empty/whitespace.
      - If there are no headings at all, return [("", text)].
    """
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]

    sections: list[tuple[str, str]] = []
    prefix = text[: matches[0].start()].strip()
    if prefix:
        sections.append(("", prefix))

    stack: list[tuple[int, str]] = []
    for index, match in enumerate(matches):
        level = len(match.group(1))
        title = match.group(2).strip()

        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))

        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end() : body_end].strip()
        if body:
            path = " > ".join(title_text for _, title_text in stack)
            sections.append((path, body))

    return sections


def chunk_document(doc: LoadedDocument, size: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []

    def add(text: str, page: int, section: str, kind: str) -> None:
        # Prefix the section path so the embedding "knows" where the text came from.
        content = f"[{section}]\n{text}" if section else text
        cid = hashlib.sha1(f"{doc.doc_id}:{page}:{len(chunks)}:{text[:50]}".encode()).hexdigest()[:16]
        chunks.append(
            Chunk(
                chunk_id=cid,
                doc_id=doc.doc_id,
                text=content,
                metadata={
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "source": doc.source,
                    "page": page,
                    "section": section,
                    "type": kind,
                },
            )
        )

    for page in doc.pages:
        for section, body in _sections(page.text):
            for table in TABLE_BLOCK_RE.findall(body):
                add(table.strip(), page.page, section, "table")
            prose = TABLE_BLOCK_RE.sub("\n", body)
            for piece in _split_recursive(prose, size, overlap):
                if len(piece) >= 40:  # drop stray fragments like lone headers/page numbers
                    add(piece, page.page, section, "text")
        for table in page.tables:
            add(table, page.page, "", "table")
    return chunks
