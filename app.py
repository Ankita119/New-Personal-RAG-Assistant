"""Web version. Run locally: streamlit run app.py"""
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from rag_core import (  # noqa: E402
    SUPPORTED,
    build_chain,
    build_memory_store,
    format_sources,
    load_paths,
)

st.set_page_config(page_title="Personal RAG Assistant", page_icon="📚")
st.title("📚 Personal RAG Assistant")
st.caption("Upload your PDFs / notes, then ask questions. Answers come only from your files.")


def get_api_key():
    """Priority: user-typed key > Streamlit secrets > environment variable."""
    if st.session_state.get("user_key"):
        return st.session_state["user_key"]
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


with st.sidebar:
    st.header("1. Your documents")
    uploads = st.file_uploader(
        "PDF, TXT or MD files",
        type=[e.lstrip(".") for e in SUPPORTED],
        accept_multiple_files=True,
    )
    st.text_input(
        "Groq API key (optional if the app owner set one)",
        type="password",
        key="user_key",
    )
    build = st.button("Build knowledge base", type="primary", disabled=not uploads)

    if build:
        api_key = get_api_key()
        if not api_key:
            st.error("No Groq API key found. Paste one above.")
        else:
            with st.spinner("Reading and indexing your documents..."):
                with tempfile.TemporaryDirectory() as tmp:
                    paths = []
                    for f in uploads:
                        p = os.path.join(tmp, os.path.basename(f.name))
                        with open(p, "wb") as out:
                            out.write(f.getbuffer())
                        paths.append(p)
                    docs, warnings = load_paths(paths)
                if not docs:
                    st.error("No readable text found in the uploaded files.")
                else:
                    store, n_chunks = build_memory_store(docs)
                    st.session_state.chain = build_chain(store, api_key=api_key)
                    st.session_state.messages = []
                    st.success(f"Ready: {len(docs)} pages/files, {n_chunks} chunks.")
                for w in warnings:
                    st.warning(w)

if "chain" not in st.session_state:
    st.info("Upload documents in the sidebar and click **Build knowledge base**.")
    st.stop()

for m in st.session_state.get("messages", []):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            st.caption("Sources: " + "; ".join(m["sources"]))

if question := st.chat_input("Ask about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = st.session_state.chain.invoke({"question": question})
                answer = resp["answer"]
                sources = format_sources(resp["source_documents"])
            except Exception as e:
                answer, sources = f"Something went wrong: {e}", []
        st.markdown(answer)
        if sources:
            st.caption("Sources: " + "; ".join(sources))
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
