from rag_chatbot.chunker import TextChunker
from rag_chatbot.models import TextSection


def test_chunker_preserves_source_and_adds_overlap() -> None:
    text = "First paragraph has useful facts. " * 8
    section = TextSection(text=text, source="facts.txt", location="page 1")

    chunks = TextChunker(chunk_size=100, overlap=20).split([section])

    assert len(chunks) > 1
    assert all(chunk.source == "facts.txt" for chunk in chunks)
    assert all(chunk.location == "page 1" for chunk in chunks)
    assert chunks[0].chunk_id != chunks[1].chunk_id


def test_chunker_ignores_blank_sections() -> None:
    chunks = TextChunker().split([TextSection("   ", "empty.csv", "row 2")])
    assert chunks == []

