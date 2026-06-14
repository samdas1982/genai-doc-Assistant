from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.agents.rag_agent import RAGAgent
from app.services.document_loader import DocumentLoader
from app.services.vector_store import VectorStore
from app.utils.guardrails import validate_file, GuardrailError
from app.core.logging import get_logger

logger = get_logger(__name__)
router = APIRouter()

# Shared singletons (initialised in main.py and injected here)
_loader: DocumentLoader | None = None
_vector_store: VectorStore | None = None
_agent: RAGAgent | None = None


def init_dependencies(loader: DocumentLoader, vector_store: VectorStore, agent: RAGAgent):
    global _loader, _vector_store, _agent
    _loader = loader
    _vector_store = vector_store
    _agent = agent


# ── Health check ──────────────────────────────────────────────────────────────

@router.get("/health-check", tags=["System"])
def health_check():
    """Returns 200 when the API is up and running."""
    return {
        "status": "ok",
        "indexed_chunks": _vector_store.count() if _vector_store else 0,
        "sources": _vector_store.list_sources() if _vector_store else [],
    }


# ── Document upload ───────────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int
    message: str


@router.post("/upload-document", response_model=UploadResponse, tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """Upload a document (PDF, TXT, CSV, Excel, DOCX, JSON, YAML) and index it."""
    content = await file.read()
    try:
        validate_file(file.filename, content)
    except GuardrailError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        chunks = _loader.load(file_bytes=content, filename=file.filename)
        n = _vector_store.add_chunks(chunks)
    except Exception as e:
        logger.exception("Failed to process '%s'", file.filename)
        raise HTTPException(status_code=422, detail=f"Failed to process document: {e}")

    return UploadResponse(
        filename=file.filename,
        chunks_indexed=n,
        message=f"Successfully indexed {n} chunks from '{file.filename}'.",
    )


# ── Ask question ──────────────────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    question: str
    answer: str


@router.post("/ask-question", response_model=AnswerResponse, tags=["Q&A"])
def ask_question(body: QuestionRequest):
    """Ask a natural-language question about the uploaded documents."""
    try:
        answer = _agent.answer(body.question)
    except Exception as e:
        logger.exception("Agent error for question: '%s'", body.question[:80])
        raise HTTPException(status_code=500, detail=f"Agent error: {e}")
    return AnswerResponse(question=body.question, answer=answer)


@router.post("/ask-question/stream", tags=["Q&A"])
def ask_question_stream(body: QuestionRequest):
    """Stream the answer token-by-token (Server-Sent Events)."""
    def event_stream():
        try:
            for chunk in _agent.answer_stream(body.question):
                yield f"data: {chunk}\n\n"
        except Exception as e:
            logger.exception("Stream error")
            yield f"data: [ERROR] {e}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ── Document management ───────────────────────────────────────────────────────

@router.get("/documents", tags=["Documents"])
def list_documents():
    """List all indexed document sources."""
    return {"sources": _vector_store.list_sources(), "total_chunks": _vector_store.count()}


@router.delete("/documents/{source_name}", tags=["Documents"])
def delete_document(source_name: str):
    """Remove a document and its chunks from the knowledge base."""
    deleted = _vector_store.delete_source(source_name)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"No document found with source '{source_name}'.")
    return {"deleted_chunks": deleted, "source": source_name}
