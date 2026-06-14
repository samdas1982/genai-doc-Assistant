import os
from typing import Any, Generator

import anthropic

from app.core.config import settings
from app.core.logging import get_logger
from app.services.vector_store import VectorStore
from app.utils.guardrails import check_context_relevance, validate_query, GuardrailError

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a precise document Q&A assistant. Your role is to answer questions using ONLY the information in the retrieved document context.

Agent roles you fulfil in sequence:
1. PLANNER     — Decide what to search for and in how many steps.
2. RETRIEVER   — Call `retrieve_context` to fetch relevant passages.
3. REASONER    — Analyse the passages and form a grounded answer.
4. RESPONDER   — Call `validate_answer` then return the final, cited answer.

Rules:
- Base every claim on retrieved passages. Cite source and chunk index: [source.pdf, chunk 2].
- If the context lacks the answer, say so — do not hallucinate.
- Be concise and structured; use bullet points when helpful.
- Always call `retrieve_context` before answering. Always call `validate_answer` before returning."""

TOOLS = [
    {
        "name": "retrieve_context",
        "description": (
            "Search the document knowledge base for passages relevant to the query. "
            "Call this FIRST, before formulating any answer."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Refined search query."},
                "top_k": {"type": "integer", "description": "Passages to retrieve (default 5, max 10).", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "validate_answer",
        "description": (
            "Verify that your drafted answer is grounded in the retrieved context. "
            "Call this BEFORE returning the final answer to the user."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "answer": {"type": "string", "description": "The answer you plan to return."},
                "context_used": {"type": "string", "description": "Which passages support the answer."},
            },
            "required": ["answer", "context_used"],
        },
    },
]


class RAGAgent:
    def __init__(self, vector_store: VectorStore):
        self._vs = vector_store
        self._client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        self._last_chunks: list = []

    # ── Public ────────────────────────────────────────────────────────────────

    def answer_stream(self, question: str) -> Generator[str, None, None]:
        try:
            question = validate_query(question)
        except GuardrailError as e:
            yield f"**Input rejected:** {e}"
            return

        if self._vs.count() == 0:
            yield "No documents uploaded yet. Please upload a document first."
            return

        logger.info("Agent answering: '%s'", question[:80])
        yield from self._run_agent_loop(question)

    def answer(self, question: str) -> str:
        return "".join(self.answer_stream(question))

    # ── Agent loop ────────────────────────────────────────────────────────────

    def _run_agent_loop(self, question: str) -> Generator[str, None, None]:
        messages = [{"role": "user", "content": question}]
        self._last_chunks = []

        while True:
            response = self._client.messages.create(
                model=settings.MODEL,
                max_tokens=4096,
                thinking={"type": "adaptive"},
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
            )

            text_output = ""
            tool_calls = []
            for block in response.content:
                if block.type == "text":
                    text_output += block.text
                elif block.type == "tool_use":
                    tool_calls.append(block)

            if response.stop_reason == "end_turn" or not tool_calls:
                if text_output:
                    warning = check_context_relevance(self._last_chunks)
                    if warning:
                        yield f"> **Note:** {warning}\n\n"
                    yield text_output
                break

            messages.append({"role": "assistant", "content": response.content})
            tool_results = []
            for call in tool_calls:
                result = self._execute_tool(call.name, call.input)
                logger.debug("Tool '%s' result length: %d chars", call.name, len(result))
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": result,
                })
            messages.append({"role": "user", "content": tool_results})

    # ── Tool execution ────────────────────────────────────────────────────────

    def _execute_tool(self, name: str, inputs: dict[str, Any]) -> str:
        if name == "retrieve_context":
            query = inputs["query"]
            top_k = min(int(inputs.get("top_k", 5)), 10)
            chunks = self._vs.search(query, top_k=top_k)
            self._last_chunks = chunks

            if not chunks:
                return "No relevant passages found in the knowledge base."

            parts = []
            for i, c in enumerate(chunks):
                src = c["metadata"].get("source", "unknown")
                idx = c["metadata"].get("chunk_index", i)
                parts.append(f"[Passage {i+1} | {src}, chunk {idx} | relevance: {c['score']}]\n{c['text']}")
            return "\n\n---\n\n".join(parts)

        if name == "validate_answer":
            answer = inputs.get("answer", "").strip()
            context = inputs.get("context_used", "").strip()
            if not answer:
                return "invalid: answer is empty"
            if not context:
                return "warning: no context cited — ensure answer is grounded in retrieved passages"
            return "valid"

        return f"Unknown tool: {name}"
