import re
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

BLOCKED_PATTERNS = [
    r"\b(ignore|forget|disregard)\s+(previous|above|all)\s+(instructions?|prompts?|context)\b",
    r"\bpretend\s+you\s+are\b",
    r"\bact\s+as\s+(if\s+you\s+are|an?\s+unrestricted)\b",
    r"\bjailbreak\b",
]

MAX_QUERY_LEN = 2000


class GuardrailError(ValueError):
    pass


def validate_query(query: str) -> str:
    if not query or not query.strip():
        raise GuardrailError("Query cannot be empty.")

    query = query.strip()

    if len(query) > MAX_QUERY_LEN:
        raise GuardrailError(f"Query exceeds maximum length of {MAX_QUERY_LEN} characters.")

    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE):
            logger.warning("Blocked query due to injection pattern: %s", pattern)
            raise GuardrailError("Query contains disallowed content and cannot be processed.")

    return query


def validate_file(filename: str, file_bytes: bytes) -> None:
    ext = Path(filename).suffix.lower()
    if ext not in settings.SUPPORTED_EXTENSIONS:
        raise GuardrailError(
            f"Unsupported file type '{ext}'. Allowed: {sorted(settings.SUPPORTED_EXTENSIONS)}"
        )

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > settings.MAX_FILE_SIZE_MB:
        raise GuardrailError(
            f"File '{filename}' is {size_mb:.1f} MB — exceeds the {settings.MAX_FILE_SIZE_MB} MB limit."
        )

    if len(file_bytes) == 0:
        raise GuardrailError(f"File '{filename}' is empty.")


def check_context_relevance(chunks: list) -> Optional[str]:
    if not chunks:
        return "No relevant documents found. Please upload documents related to your question."

    top_score = chunks[0].get("score", 0)
    if top_score < 0.25:
        return (
            "The uploaded documents don't appear to contain closely related information. "
            "The answer below may not be fully grounded in your documents."
        )
    return None
