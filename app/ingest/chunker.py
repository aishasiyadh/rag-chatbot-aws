"""Split markdown documents into chunks for embedding.

Strategy:
1. Parse the YAML-style front matter into metadata and find the "# " title.
2. Split the body at "## " headings, so a chunk never starts mid-section
   when it can be avoided.
3. Pack whole sections into chunks up to a token budget. A section that is
   too long on its own is split by lines (and, as a last resort, by words).
4. Start each new chunk with the tail of the previous one (the overlap), so
   a fact that straddles a boundary still appears whole in one chunk.
5. Prefix every chunk with a header naming its document, type, date and
   machine. A chunk reading "Replaced the relay" is useless alone; with
   "[WO-0071] ... COMP-40 ... 2026-10-21" in front it can be found and cited.

Token counts are approximate (words and punctuation marks), which is close
enough for sizing chunks for a 512-token embedding model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


@dataclass
class Document:
    doc_id: str
    doc_type: str
    title: str
    body: str
    source: str
    date: str | None = None
    machine_id: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class Chunk:
    doc_id: str
    index: int
    text: str


def count_tokens(text: str) -> int:
    return len(_TOKEN_RE.findall(text))


def parse_document(text: str, source: str) -> Document:
    match = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if not match:
        raise ValueError(f"{source}: missing front matter")
    metadata = {}
    for line in match.group(1).splitlines():
        key, _, value = line.partition(":")
        metadata[key.strip()] = value.strip()
    if "id" not in metadata:
        raise ValueError(f"{source}: front matter has no id")

    body = text[match.end():].strip()
    title_match = re.search(r"^# (.+)$", body, re.M)
    title = title_match.group(1).strip() if title_match else metadata["id"]
    if title_match:
        body = (body[: title_match.start()] + body[title_match.end():]).strip()

    return Document(
        doc_id=metadata["id"],
        doc_type=metadata.get("type", "unknown"),
        title=title,
        body=body,
        source=source,
        date=metadata.get("date"),
        machine_id=metadata.get("machine_id"),
        metadata=metadata,
    )


def chunk_header(doc: Document) -> str:
    details = [doc.doc_type.replace("_", " ")]
    if doc.date:
        details.append(f"date {doc.date}")
    if doc.machine_id:
        details.append(f"machine {doc.machine_id}")
    return f"[{doc.doc_id}] {doc.title}\n({', '.join(details)})"


def split_sections(body: str) -> list[str]:
    """Split at '## ' headings; each heading stays with its section."""
    parts = re.split(r"(?m)^(?=## )", body)
    return [p.strip() for p in parts if p.strip()]


def _split_long(text: str, budget: int) -> list[str]:
    """Break text that exceeds the budget into line-sized (or word-sized) pieces."""
    pieces: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if count_tokens(line) <= budget:
            pieces.append(line)
            continue
        words, current = line.split(), []
        for word in words:
            if current and count_tokens(" ".join(current + [word])) > budget:
                pieces.append(" ".join(current))
                current = []
            current.append(word)
        if current:
            pieces.append(" ".join(current))
    return pieces


def chunk_document(doc: Document, max_tokens: int = 400, overlap: int = 50) -> list[Chunk]:
    if overlap >= max_tokens:
        raise ValueError("overlap must be smaller than max_tokens")
    header = chunk_header(doc)
    budget = max_tokens - count_tokens(header)
    if budget < 20:
        raise ValueError(f"max_tokens={max_tokens} leaves no room after the chunk header")

    # Units are whole sections where they fit, otherwise lines of a section.
    units: list[str] = []
    for section in split_sections(doc.body) or [doc.title]:
        units.extend([section] if count_tokens(section) <= budget else _split_long(section, budget))

    bodies: list[list[str]] = []
    current: list[str] = []
    for unit in units:
        if current and count_tokens("\n\n".join(current + [unit])) > budget:
            bodies.append(current)
            # Seed the next chunk with trailing units that fit in the overlap.
            tail: list[str] = []
            for prev in reversed(current):
                if count_tokens("\n\n".join([prev] + tail)) > overlap:
                    break
                tail.insert(0, prev)
            current = tail if count_tokens("\n\n".join(tail + [unit])) <= budget else []
        current.append(unit)
    if current:
        bodies.append(current)

    return [Chunk(doc.doc_id, i, f"{header}\n\n" + "\n\n".join(parts))
            for i, parts in enumerate(bodies)]
