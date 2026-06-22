"""Document extraction for PDF, CSV, and XLSX uploads."""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path

import httpx
import pandas as pd

from rag_chatbot.config import Settings
from rag_chatbot.exceptions import (
    DocumentExtractionError,
    EmptyDocumentError,
    RAGError,
    UnsupportedDocumentError,
)
from rag_chatbot.models import TextSection

logger = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".xlsx"}


class DocumentLoader:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def load(self, filename: str, content: bytes) -> list[TextSection]:
        extension = Path(filename).suffix.lower()
        logger.info("Extracting document name=%s type=%s bytes=%d", filename, extension, len(content))
        if extension not in SUPPORTED_EXTENSIONS:
            logger.warning("Unsupported upload rejected: %s", filename)
            raise UnsupportedDocumentError(
                f"Unsupported file type '{extension}'. Upload PDF, CSV, or XLSX."
            )
        if not content:
            raise EmptyDocumentError(f"{filename} is empty.")

        try:
            if extension == ".pdf":
                sections = self._load_pdf(filename, content)
            elif extension == ".csv":
                sections = self._load_csv(filename, content)
            else:
                sections = self._load_xlsx(filename, content)
        except RAGError:
            raise
        except Exception as exc:
            logger.exception("Extraction failed for %s", filename)
            raise DocumentExtractionError(f"Could not extract {filename}: {exc}") from exc

        sections = [section for section in sections if section.text.strip()]
        if not sections:
            raise EmptyDocumentError(f"No readable content was found in {filename}.")
        logger.info("Extraction complete name=%s sections=%d", filename, len(sections))
        return sections

    def _load_pdf(self, filename: str, content: bytes) -> list[TextSection]:
        api_key = self.settings.require_llama_key()
        headers = {"Authorization": f"Bearer {api_key}"}
        deadline = time.monotonic() + self.settings.llama_parse_timeout
        logger.info("Submitting PDF to LlamaParse: %s", filename)

        with httpx.Client(
            base_url=self.settings.llama_parse_base_url,
            headers=headers,
            timeout=60,
        ) as client:
            response = client.post(
                "/api/v1/parsing/upload",
                files={"file": (filename, content, "application/pdf")},
            )
            response.raise_for_status()
            job_id = response.json().get("id")
            if not job_id:
                raise DocumentExtractionError("LlamaParse did not return a job ID.")
            logger.info("LlamaParse job created id=%s file=%s", job_id, filename)

            while time.monotonic() < deadline:
                job_response = client.get(f"/api/v1/parsing/job/{job_id}")
                job_response.raise_for_status()
                status = str(job_response.json().get("status", "")).upper()
                if status == "SUCCESS":
                    break
                if status in {"ERROR", "FAILED", "CANCELLED", "CANCELED"}:
                    raise DocumentExtractionError(
                        f"LlamaParse job {job_id} ended with status {status}."
                    )
                time.sleep(1)
            else:
                raise DocumentExtractionError(
                    f"LlamaParse timed out after {self.settings.llama_parse_timeout} seconds."
                )

            result_response = client.get(
                f"/api/v1/parsing/job/{job_id}/result/markdown"
            )
            result_response.raise_for_status()
            markdown = result_response.json().get("markdown", "")

        return [
            TextSection(
                text=markdown,
                source=filename,
                location="LlamaParse markdown",
                metadata={"file_type": "pdf", "llamaparse_job_id": job_id},
            )
        ]

    def _load_csv(self, filename: str, content: bytes) -> list[TextSection]:
        dataframe = pd.read_csv(io.BytesIO(content))
        return self._dataframe_sections(dataframe, filename, "CSV", "csv")

    def _load_xlsx(self, filename: str, content: bytes) -> list[TextSection]:
        workbook = pd.read_excel(io.BytesIO(content), sheet_name=None)
        sections: list[TextSection] = []
        for sheet_name, dataframe in workbook.items():
            sections.extend(
                self._dataframe_sections(dataframe, filename, sheet_name, "xlsx")
            )
        return sections

    @staticmethod
    def _dataframe_sections(
        dataframe: pd.DataFrame, filename: str, sheet_name: str, file_type: str
    ) -> list[TextSection]:
        dataframe = dataframe.where(pd.notna(dataframe), None)
        columns = [str(column) for column in dataframe.columns]
        sections: list[TextSection] = []
        for row_number, values in enumerate(dataframe.itertuples(index=False, name=None), start=2):
            fields = [
                f"{column}: {value}"
                for column, value in zip(columns, values)
                if value is not None and str(value).strip()
            ]
            if fields:
                sections.append(
                    TextSection(
                        text=" | ".join(fields),
                        source=filename,
                        location=f"{sheet_name}, row {row_number}",
                        metadata={
                            "file_type": file_type,
                            "sheet": sheet_name,
                            "row": row_number,
                        },
                    )
                )
        return sections
