"""Streamlit web UI — run with: streamlit run app/ui/streamlit_app.py"""
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parents[2]))

from app.core.config import settings
from app.core.logging import setup_logging
from app.services.document_loader import DocumentLoader
from app.services.vector_store import VectorStore
from app.agents.rag_agent import RAGAgent
from app.utils.guardrails import validate_file, GuardrailError

setup_logging()

st.set_page_config(page_title="GenAI Doc Assistant", page_icon="📚", layout="wide")

SUPPORTED = ["pdf", "txt", "csv", "xlsx", "xls", "docx", "json", "yaml", "yml"]


def init_session():
    if "vs" not in st.session_state:
        st.session_state.vs = VectorStore()
    if "loader" not in st.session_state:
        st.session_state.loader = DocumentLoader()
    if "agent" not in st.session_state:
        st.session_state.agent = RAGAgent(st.session_state.vs)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "sources" not in st.session_state:
        st.session_state.sources = set(st.session_state.vs.list_sources())


def check_api_key():
    try:
        settings.validate()
    except EnvironmentError as e:
        st.error(str(e))
        st.stop()


def render_sidebar():
    with st.sidebar:
        st.header("📄 Document Manager")
        files = st.file_uploader(
            "Upload documents",
            type=SUPPORTED,
            accept_multiple_files=True,
        )

        if files:
            for f in files:
                if f.name not in st.session_state.sources:
                    content = f.read()
                    try:
                        validate_file(f.name, content)
                    except GuardrailError as e:
                        st.error(f"❌ {f.name}: {e}")
                        continue
                    with st.spinner(f"Indexing {f.name}…"):
                        try:
                            chunks = st.session_state.loader.load(file_bytes=content, filename=f.name)
                            n = st.session_state.vs.add_chunks(chunks)
                            st.session_state.sources.add(f.name)
                            st.success(f"✅ {f.name} — {n} chunks indexed")
                        except Exception as e:
                            st.error(f"❌ {f.name}: {e}")

        st.divider()
        st.subheader("Indexed Documents")
        sources = st.session_state.vs.list_sources()
        if sources:
            for src in sources:
                c1, c2 = st.columns([5, 1])
                c1.markdown(f"📎 `{src}`")
                if c2.button("🗑", key=f"del_{src}"):
                    st.session_state.vs.delete_source(src)
                    st.session_state.sources.discard(src)
                    st.rerun()
        else:
            st.caption("No documents indexed yet.")

        st.divider()
        total = st.session_state.vs.count()
        st.caption(f"**{total}** chunks | **{len(sources)}** document(s)")

        if st.button("🗑 Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


def main():
    check_api_key()
    init_session()

    st.title("📚 GenAI Document Q&A Assistant")
    st.caption("Upload documents and ask questions — answers are grounded in your documents via RAG + Claude.")

    render_sidebar()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if question := st.chat_input("Ask a question about your documents…"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            full = ""
            with st.spinner("Thinking…"):
                try:
                    for chunk in st.session_state.agent.answer_stream(question):
                        full += chunk
                        placeholder.markdown(full + "▌")
                except Exception as e:
                    full = f"**Error:** {e}"
            placeholder.markdown(full)

        st.session_state.messages.append({"role": "assistant", "content": full})


if __name__ == "__main__":
    main()
