from pathlib import Path

import pytest

from app.ingest.chunker import (chunk_document, chunk_header, count_tokens, parse_document,
                                split_sections)

DOCS = Path(__file__).resolve().parent.parent / "data" / "sample_docs"

SAMPLE = """---
id: WO-9999
type: work_order
date: 2026-10-21
machine_id: COMP-40
---

# WO-9999: Compressor (COMP-40) - test

Intro line.

## Symptom
It tripped.

## Root cause
Relay faulty.
"""


def test_parse_document_reads_front_matter_and_title():
    doc = parse_document(SAMPLE, "WO-9999.md")
    assert doc.doc_id == "WO-9999"
    assert doc.doc_type == "work_order"
    assert doc.date == "2026-10-21"
    assert doc.machine_id == "COMP-40"
    assert doc.title == "WO-9999: Compressor (COMP-40) - test"
    assert "# WO-9999" not in doc.body          # title removed from the body


def test_parse_document_requires_front_matter():
    with pytest.raises(ValueError):
        parse_document("# no front matter", "x.md")


def test_split_sections_keeps_headings_with_their_text():
    sections = split_sections(parse_document(SAMPLE, "x").body)
    assert sections == ["Intro line.", "## Symptom\nIt tripped.", "## Root cause\nRelay faulty."]


def test_small_document_is_one_chunk_with_header():
    doc = parse_document(SAMPLE, "x")
    chunks = chunk_document(doc, max_tokens=400, overlap=50)
    assert len(chunks) == 1
    assert chunks[0].text.startswith("[WO-9999]")
    assert "machine COMP-40" in chunks[0].text and "date 2026-10-21" in chunks[0].text


def test_long_document_splits_within_budget_with_overlap():
    body = "\n\n".join(f"## Section {i}\n" + " ".join(f"word{i}_{j}" for j in range(40))
                       for i in range(10))
    doc = parse_document(f"---\nid: T-1\ntype: manual\n---\n\n# Title\n\n{body}", "t")
    chunks = chunk_document(doc, max_tokens=150, overlap=60)
    assert len(chunks) > 1
    for c in chunks:
        assert count_tokens(c.text) <= 150
        assert c.text.startswith(chunk_header(doc))
    # Overlap: the last section of chunk 0 is repeated at the start of chunk 1.
    last_section_of_first = chunks[0].text.split("\n\n")[-1]
    assert last_section_of_first in chunks[1].text


def test_oversized_line_is_split_by_words():
    long_line = " ".join(f"w{i}" for i in range(500))
    doc = parse_document(f"---\nid: T-2\ntype: manual\n---\n\n# T\n\n## Big\n{long_line}", "t")
    chunks = chunk_document(doc, max_tokens=120, overlap=20)
    assert all(count_tokens(c.text) <= 120 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert "w0" in joined and "w499" in joined


def test_overlap_must_be_smaller_than_chunk():
    doc = parse_document(SAMPLE, "x")
    with pytest.raises(ValueError):
        chunk_document(doc, max_tokens=100, overlap=100)


@pytest.mark.parametrize("max_tokens", [250, 400])
def test_every_sample_document_chunks_cleanly(max_tokens):
    for path in DOCS.rglob("*.md"):
        doc = parse_document(path.read_text(encoding="utf-8"), path.name)
        chunks = chunk_document(doc, max_tokens=max_tokens, overlap=40)
        assert chunks, path
        assert [c.index for c in chunks] == list(range(len(chunks)))
        assert all(count_tokens(c.text) <= max_tokens for c in chunks), path
