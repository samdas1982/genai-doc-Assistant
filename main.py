"""Entry point — starts the FastAPI server."""
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.services.document_loader import DocumentLoader
from app.services.vector_store import VectorStore
from app.agents.rag_agent import RAGAgent
from app.api.routes import router, init_dependencies

setup_logging()
logger = get_logger(__name__)

settings.validate()

app = FastAPI(
    title="GenAI Document Q&A Assistant",
    description=(
        "Upload enterprise documents and query them via a RAG pipeline powered by Claude. "
        "Supports PDF, TXT, CSV, Excel, DOCX, JSON, and YAML."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

# Initialise shared services once at startup
@app.on_event("startup")
def startup():
    loader = DocumentLoader()
    vector_store = VectorStore()
    agent = RAGAgent(vector_store)
    init_dependencies(loader, vector_store, agent)
    logger.info("GenAI Doc Assistant started. Indexed chunks: %d", vector_store.count())


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=True,
        log_level=settings.LOG_LEVEL.lower(),
    )
