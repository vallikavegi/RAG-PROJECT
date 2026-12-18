from typing import Dict, List


def chunk_document(document: Dict, chunk_size: int = 800, overlap: int = 100) -> List[Dict]:
    if chunk_size < 100:
        raise ValueError("Chunk size must be at least 100 characters.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size.")

    chunks: List[Dict] = []
    chunk_number = 0

    for page in document["pages"]:
        text = page["text"]
        if not text:
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk_number += 1
                chunks.append({
                    "chunk_id": f"chunk-{chunk_number}",
                    "text": chunk_text,
                    "source": document["filename"],
                    "page_number": page["page_number"],
                    "start_char": start,
                    "end_char": end,
                })
            if end >= len(text):
                break
            start = end - overlap

    return chunks
