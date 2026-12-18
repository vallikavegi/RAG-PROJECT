import numpy as np

from core.retriever import cosine_scores, retrieve_top_k


def test_cosine_and_top_k_ranking():
    chunk_vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]], dtype=np.float32)
    chunks = [{"chunk_id": "a"}, {"chunk_id": "b"}, {"chunk_id": "c"}]
    query = np.array([1.0, 0.0], dtype=np.float32)

    scores = cosine_scores(query, chunk_vectors)
    assert np.argmax(scores) == 0

    results = retrieve_top_k(query, chunk_vectors, chunks, top_k=2, threshold=0.5)
    assert results[0]["chunk_id"] == "a"
    assert len(results) == 2
