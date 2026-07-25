"""
Lightweight sanity tests for the ingestion pipeline.
These don't require an LLM API key - they only test extraction and chunking.

Run with: pytest tests/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.ingest import load_all_documents, chunk_documents


def test_pdfs_exist():
    pdfs = list(config.SOURCE_DOCS_DIR.glob("*.pdf"))
    assert len(pdfs) > 0, "Expected at least one sample PDF in data/sample_docs"


def test_extraction_produces_documents():
    docs = load_all_documents(config.SOURCE_DOCS_DIR)
    assert len(docs) > 0
    for doc in docs:
        assert doc.page_content.strip() != ""
        assert "source" in doc.metadata
        assert "page" in doc.metadata


def test_chunking_respects_size_bounds():
    docs = load_all_documents(config.SOURCE_DOCS_DIR)
    chunks = chunk_documents(docs)
    assert len(chunks) >= len(docs)  # chunking should never reduce document count
    # allow some slack over CHUNK_SIZE since the splitter avoids breaking mid-sentence
    oversized = [c for c in chunks if len(c.page_content) > config.CHUNK_SIZE * 1.5]
    assert len(oversized) == 0, "Some chunks are far larger than the configured chunk size"


def test_chunk_ids_are_unique():
    docs = load_all_documents(config.SOURCE_DOCS_DIR)
    chunks = chunk_documents(docs)
    chunk_ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "Chunk IDs must be unique"
