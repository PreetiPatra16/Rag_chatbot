from rag_chatbot.config import Settings
from rag_chatbot.document_loader import DocumentLoader


def test_csv_rows_become_citable_sections() -> None:
    content = b"name,revenue\nAlpha,100\nBeta,250\n"

    sections = DocumentLoader(Settings()).load("sales.csv", content)

    assert len(sections) == 2
    assert sections[0].text == "name: Alpha | revenue: 100"
    assert sections[0].location == "CSV, row 2"
    assert sections[1].metadata["row"] == 3

