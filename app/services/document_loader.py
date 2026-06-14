import csv
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pdfplumber
import pandas as pd
import yaml
from docx import Document

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class DocumentChunk:
    def __init__(self, text: str, metadata: Dict[str, Any]):
        self.text = text
        self.metadata = metadata

    def __repr__(self):
        return f"DocumentChunk(len={len(self.text)}, source={self.metadata.get('source')})"


class DocumentLoader:
    def load(self, file_bytes: bytes, filename: str) -> List[DocumentChunk]:
        ext = Path(filename).suffix.lower()
        logger.info("Loading document: %s (%d bytes)", filename, len(file_bytes))

        raw_text = self._extract(file_bytes, ext, filename)
        cleaned = self._clean(raw_text)

        if not cleaned.strip():
            raise ValueError(f"No extractable text found in '{filename}'.")

        chunks = self._chunk(cleaned, source=filename)
        logger.info("Created %d chunks from '%s'", len(chunks), filename)
        return chunks

    # ── Extraction ────────────────────────────────────────────────────────────

    def _extract(self, data: bytes, ext: str, filename: str) -> str:
        if ext == ".pdf":
            return self._extract_pdf(data)
        if ext == ".txt":
            return data.decode("utf-8", errors="replace")
        if ext == ".csv":
            return self._extract_csv(data)
        if ext in (".xlsx", ".xls"):
            return self._extract_excel(data, ext)
        if ext == ".docx":
            return self._extract_docx(data)
        if ext == ".json":
            return self._extract_json(data)
        if ext in (".yaml", ".yml"):
            return self._extract_yaml(data)
        raise ValueError(f"Unsupported extension: {ext}")

    def _extract_pdf(self, data: bytes) -> str:
        pages = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
        return "\n\n".join(pages)

    def _extract_csv(self, data: bytes) -> str:
        text = data.decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(text))
        return "\n".join(", ".join(row) for row in reader)

    def _extract_excel(self, data: bytes, ext: str) -> str:
        engine = "openpyxl" if ext == ".xlsx" else "xlrd"
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, engine=engine)
        parts = []
        for name, df in sheets.items():
            parts.append(f"Sheet: {name}\n{df.to_string(index=False)}")
        return "\n\n".join(parts)

    def _extract_docx(self, data: bytes) -> str:
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    def _extract_json(self, data: bytes) -> str:
        obj = json.loads(data.decode("utf-8", errors="replace"))
        return json.dumps(obj, indent=2, ensure_ascii=False)

    def _extract_yaml(self, data: bytes) -> str:
        obj = yaml.safe_load(data.decode("utf-8", errors="replace"))
        return yaml.dump(obj, allow_unicode=True, default_flow_style=False)

    # ── Cleaning ──────────────────────────────────────────────────────────────

    def _clean(self, text: str) -> str:
        # Collapse excessive whitespace while keeping paragraph breaks
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove null bytes and non-printable control chars (keep newlines/tabs)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        return text.strip()

    # ── Chunking ──────────────────────────────────────────────────────────────

    def _chunk(self, text: str, source: str) -> List[DocumentChunk]:
        size = settings.CHUNK_SIZE
        overlap = settings.CHUNK_OVERLAP
        chunks = []
        start = 0
        idx = 0

        while start < len(text):
            end = start + size
            chunk_text = text[start:end]

            # Prefer sentence boundary
            if end < len(text):
                last_period = chunk_text.rfind(". ")
                if last_period > size // 2:
                    end = start + last_period + 1
                    chunk_text = text[start:end]

            stripped = chunk_text.strip()
            if stripped:
                chunks.append(DocumentChunk(
                    text=stripped,
                    metadata={"source": source, "chunk_index": idx, "start_char": start, "end_char": end},
                ))
                idx += 1

            start = end - overlap

        return chunks
