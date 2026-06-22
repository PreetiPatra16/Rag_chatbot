import numpy as np

from rag_chatbot.models import Chunk
from rag_chatbot.vector_store import FAISSVectorStore


def test_faiss_returns_most_similar_chunk() -> None:
    chunks = [
        Chunk("a", "revenue", "sales.csv", "row 2"),
        Chunk("b", "employees", "people.csv", "row 2"),
    ]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    store = FAISSVectorStore()
    store.build(chunks, vectors)

    results = store.search(np.array([0.9, 0.1], dtype="float32"), top_k=1)

    assert results[0].chunk.chunk_id == "a"
    assert results[0].score == np.float32(0.9)

