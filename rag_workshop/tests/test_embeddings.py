import numpy as np

from core.embeddings import EmbeddingGenerator


def test_empty_text_returns_empty_matrix():
    vectors = EmbeddingGenerator().embed([])
    assert isinstance(vectors, np.ndarray)
    assert vectors.shape[0] == 0
