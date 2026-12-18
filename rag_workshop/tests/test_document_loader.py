from pathlib import Path

import pytest

from core.document_loader import DocumentError, load_document


def test_unsupported_file(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("sample", encoding="utf-8")
    with pytest.raises(DocumentError, match="Unsupported"):
        load_document(path)
