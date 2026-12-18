import pytest

from core.chunker import chunk_document


def test_chunk_creation_and_metadata():
    document = {"filename": "notes.pdf", "pages": [{"page_number": 3, "text": "A" * 1000}]}
    chunks = chunk_document(document, chunk_size=400, overlap=50)

    assert len(chunks) == 3
    assert chunks[0]["source"] == "notes.pdf"
    assert chunks[0]["page_number"] == 3
    assert chunks[0]["chunk_id"] == "chunk-1"


def test_invalid_overlap():
    document = {"filename": "notes.pdf", "pages": [{"page_number": 1, "text": "text"}]}
    with pytest.raises(ValueError):
        chunk_document(document, chunk_size=300, overlap=300)
