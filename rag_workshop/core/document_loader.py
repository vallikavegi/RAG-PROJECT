from pathlib import Path
from typing import Dict, List, Union


class DocumentError(Exception):
    """Raised when a document cannot be extracted."""


def load_document(file_path: Union[str, Path]) -> Dict:
    path = Path(file_path)
    if not path.exists():
        raise DocumentError(f"File does not exist: {path.name}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    raise DocumentError("Unsupported file type. Upload a PDF or DOCX file.")


def _load_pdf(path: Path) -> Dict:
    try:
        import fitz
    except ImportError as exc:
        raise DocumentError("PyMuPDF is not installed. Run: pip install pymupdf") from exc

    pages: List[Dict] = []
    try:
        with fitz.open(path) as document:
            for page_number, page in enumerate(document, start=1):
                text = page.get_text("text")
                if text and text.strip():
                    pages.append({"page_number": page_number, "text": text})
    except Exception as exc:
        raise DocumentError(f"Could not read PDF '{path.name}': {exc}") from exc

    if not pages:
        raise DocumentError(
            f"No readable text was found in '{path.name}'. It may be image-only or empty."
        )

    return {
        "filename": path.name,
        "source_type": "pdf",
        "pages": pages,
        "character_count": sum(len(page["text"]) for page in pages),
        "page_count": len(pages),
    }


def _load_docx(path: Path) -> Dict:
    try:
        from docx import Document
    except ImportError as exc:
        raise DocumentError("python-docx is not installed. Run: pip install python-docx") from exc

    try:
        document = Document(path)
        paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        text = "\n".join(paragraphs)
    except Exception as exc:
        raise DocumentError(f"Could not read DOCX '{path.name}': {exc}") from exc

    if not text.strip():
        raise DocumentError(f"No readable text was found in '{path.name}'.")

    return {
        "filename": path.name,
        "source_type": "docx",
        "pages": [{"page_number": None, "text": text}],
        "character_count": len(text),
        "page_count": 1,
    }
