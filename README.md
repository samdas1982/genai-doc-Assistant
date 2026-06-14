# GenAI Document Q&A Assistant

AI-agent-based document Q&A system using RAG (Retrieval-Augmented Generation) powered by Claude.

---

## Folder Structure

```
genai-doc-Assistant/
├── app/
│   ├── api/            # FastAPI routes (/upload-document, /ask-question, /health-check)
│   ├── services/       # Document loader + vector store
│   ├── agents/         # RAG agent (Planner → Retriever → Reasoner → Responder)
│   ├── core/           # Config, logging
│   ├── utils/          # Guardrails, input validation
│   └── ui/             # Streamlit web UI
├── data/               # Sample documents
├── main.py             # FastAPI server entry point
├── requirements.txt
├── .gitignore
└── .env.example
```

---

## Setup

### 1. Create a virtual environment

```bash
python -m venv genai-doc-Assistant
# macOS / Linux
source genai-doc-Assistant/bin/activate
# Windows
genai-doc-Assistant\Scripts\Activate.bat
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env and set your ANTHROPIC_API_KEY
```

### 4. Run — choose one option

**Option A: FastAPI (REST API)**
```bash
python main.py
# API docs: http://localhost:8000/docs
```

**Option B: Streamlit (Web UI)**
```bash
streamlit run app/ui/streamlit_app.py
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health-check` | Health check — status 200 when running |
| POST | `/upload-document` | Upload a document (multipart/form-data) |
| POST | `/ask-question` | Ask a question, get full answer |
| POST | `/ask-question/stream` | Ask a question, stream answer (SSE) |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{source}` | Remove a document |

---

## System Architecture

```
User Question
     │
     ▼
┌─────────────┐
│  Guardrails │  Input validation · file type/size · injection detection
└──────┬──────┘
       │
       ▼
┌──────────────────────────────────┐
│          RAG Agent               │  Claude claude-opus-4-8 + adaptive thinking
│                                  │
│  1. PLANNER   — decide strategy  │
│  2. RETRIEVER — retrieve_context │──► ChromaDB (cosine similarity)
│  3. REASONER  — analyse passages │
│  4. RESPONDER — validate_answer  │
└──────┬───────────────────────────┘
       │
       ▼
   Grounded answer with citations [source.pdf, chunk N]
```

---

## Supported Document Formats

| Format | Library |
|--------|---------|
| PDF | pdfplumber |
| TXT | built-in |
| CSV | csv / pandas |
| Excel (.xlsx/.xls) | pandas + openpyxl |
| DOCX | python-docx |
| JSON | json |
| YAML | pyyaml |

---

## Agent Roles

| Role | Responsibility |
|------|---------------|
| **Planner** | Claude's adaptive thinking decides retrieval strategy |
| **Retriever** | `retrieve_context` tool — semantic search over ChromaDB |
| **Reasoner** | Analyses retrieved passages and forms an answer |
| **Responder** | `validate_answer` tool — checks grounding before responding |

---

## Limitations

- Embeddings generated locally (CPU) — large documents take longer to index
- Context window: top-5 retrieved passages per query (~4k tokens)
- Tabular data converted to plain text; formulas not evaluated
- No authentication on API endpoints (add OAuth2/API keys for production)

## Security Considerations

- API key stored in `.env` (never committed — covered by `.gitignore`)
- Input length capped at 2,000 characters
- Prompt injection detection via regex patterns
- File type whitelist + 20 MB size limit enforced before ingestion
- CORS configured (restrict `allow_origins` in production)

## Assumptions

- Single-user / local deployment (no multi-tenancy)
- Documents are trusted enterprise content
- English-language queries work best with the chosen embedding model

---

## Submission Checklist (Due: 30 June 2026)

- [x] Code
- [ ] Public sample data (add to `data/`)
- [ ] Sample output screenshots
- Zip all four into a single `.zip` for submission
