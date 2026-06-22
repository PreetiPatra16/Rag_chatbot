"""Timestamped console and file logging."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def setup_logging(log_dir: str | Path = "logs") -> Path:
    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / f"rag_chatbot_{datetime.now():%Y%m%d_%H%M%S_%f}.log"

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    formatter = logging.Formatter(_LOG_FORMAT)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    if not any(getattr(handler, "_rag_console", False) for handler in root.handlers):
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler._rag_console = True  # type: ignore[attr-defined]
        root.addHandler(console_handler)

    logging.getLogger(__name__).info("Application logging initialized: %s", log_path)
    return log_path

