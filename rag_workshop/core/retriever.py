from typing import Dict, List

import numpy as np


def cosine_scores(query_vector: np.ndarray, chunk_vectors: np.ndarray) -> np.ndarray:
    if chunk_vectors.size == 0:
        return np.empty((0,), dtype=np.float32)

    query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    chunks = np.asarray(chunk_vectors, dtype=np.float32)

    query_norm = np.linalg.norm(query)
    chunk_norms = np.linalg.norm(chunks, axis=1)
    denominator = chunk_norms * query_norm
    if query_norm == 0:
        return np.zeros(chunks.shape[0], dtype=np.float32)

    return (chunks @ query) / np.maximum(denominator, 1e-12)


def retrieve_top_k(query_vector: np.ndarray, chunk_vectors: np.ndarray,
                   chunks: List[Dict], top_k: int = 4,
                   threshold: float = 0.25) -> List[Dict]:
    if not chunks or chunk_vectors is None:
        return []

    scores = cosine_scores(query_vector, chunk_vectors)
    ranked_indices = np.argsort(-scores)
    results: List[Dict] = []

    for index in ranked_indices:
        score = float(scores[index])
        if score < threshold:
            continue

        result = dict(chunks[int(index)])
        result["score"] = score
        results.append(result)
        if len(results) >= top_k:
            break

    return results
