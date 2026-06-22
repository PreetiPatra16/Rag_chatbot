"""Streamlit frontend for the document RAG chatbot."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag_chatbot.exceptions import RAGError  # noqa: E402
from rag_chatbot.logging_config import setup_logging  # noqa: E402
from rag_chatbot.pipeline import RAGPipeline  # noqa: E402

st.set_page_config(page_title="RAG Any Document", page_icon="📚", layout="wide")


def initialize_state() -> None:
    if "log_path" not in st.session_state:
        st.session_state.log_path = setup_logging(ROOT / "logs")
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = RAGPipeline()
    if "messages" not in st.session_state:
        st.session_state.messages = []


initialize_state()
logger = logging.getLogger("rag_chatbot.frontend")

st.title("Chat with Your Documents")
st.caption("Upload PDF, CSV, or XLSX files. PDFs are extracted with LlamaParse.")

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "Upload one or more files",
        type=["pdf", "csv", "xlsx"],
        accept_multiple_files=True,
    )
    if st.button("Process documents", type="primary", use_container_width=True):
        if not uploads:
            st.warning("Upload at least one document first.")
            logger.warning("Process requested without files")
        else:
            try:
                with st.spinner("Extracting, chunking, and embedding documents..."):
                    payload = [(upload.name, upload.getvalue()) for upload in uploads]
                    summary = st.session_state.pipeline.ingest(payload)
                st.session_state.messages = []
                st.success(
                    f"Indexed {summary.files} file(s) into {summary.chunks} chunks."
                )
            except RAGError as exc:
                logger.exception("Expected ingestion failure")
                st.error(str(exc))
            except Exception:
                logger.exception("Unexpected ingestion failure")
                st.error("An unexpected error occurred. See the session log for details.")

    status = "Ready" if st.session_state.pipeline.ready else "Waiting for documents"
    st.info(f"Status: {status}")
    st.caption(f"Session log: {Path(st.session_state.log_path).name}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved sources"):
                for source in message["sources"]:
                    st.markdown(source)

question = st.chat_input(
    "Ask a question about the uploaded documents",
    disabled=not st.session_state.pipeline.ready,
)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents..."):
                answer, results = st.session_state.pipeline.ask(question)
            st.markdown(answer)
            sources = [
                f"**[Source {index}] {result.chunk.citation}**  \n"
                f"Similarity: `{result.score:.3f}`"
                for index, result in enumerate(results, start=1)
            ]
            with st.expander("Retrieved sources"):
                for source in sources:
                    st.markdown(source)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except RAGError as exc:
            logger.exception("Expected query failure")
            st.error(str(exc))
        except Exception:
            logger.exception("Unexpected query failure")
            st.error("An unexpected error occurred. See the session log for details.")

