"""Core RAG logic shared by the CLI (rag.py) and the web app (app.py)."""
import hashlib
import os
import shutil
from functools import lru_cache
from uuid import uuid4

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq

SUPPORTED = (".pdf", ".txt", ".md")
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"

PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a study assistant. Answer ONLY using the context below, which comes from the user's documents.
If the context does not contain the answer, say: "I couldn't find that in your documents."
Do not use outside knowledge. Keep answers clear and organized.
Context:
{context}

Question: {question}

Answer:""",
)


# ---------- loading ----------
def load_file(path):
    """Load one file into LangChain Documents."""
    if path.lower().endswith(".pdf"):
        return PyPDFLoader(path).load()
    return TextLoader(path, encoding="utf-8", autodetect_encoding=True).load()


def load_paths(paths):
    """Load many files. Returns (documents, warnings). One bad file won't crash the run."""
    documents, warnings = [], []
    for path in paths:
        name = os.path.basename(path)
        try:
            docs = [d for d in load_file(path) if d.page_content.strip()]
        except Exception as e:  # corrupt PDF, bad encoding, etc.
            warnings.append(f"Skipped {name}: {e}")
            continue
        if not docs:
            warnings.append(f"{name} has no extractable text (scanned PDF?)")
        documents.extend(docs)
    return documents, warnings


def list_supported(folder):
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(SUPPORTED)
    )


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(documents)


# ---------- vector store ----------
@lru_cache(maxsize=1)
def get_embeddings():
    """Load the embedding model once per process (it is slow to load)."""
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def docs_fingerprint(paths):
    """Hash of file names, sizes and modified times - changes when docs change."""
    h = hashlib.sha256()
    for p in sorted(paths):
        st = os.stat(p)
        h.update(f"{os.path.basename(p)}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()


def load_or_build_store(docs_folder="./docs", persist_dir="./chroma_db"):
    """CLI use: reuse the saved index if docs are unchanged, else rebuild it cleanly.
    Returns (vectorstore, info_message_list)."""
    paths = list_supported(docs_folder)
    fp = docs_fingerprint(paths)
    fp_file = os.path.join(persist_dir, ".fingerprint")

    if os.path.exists(fp_file) and open(fp_file).read() == fp:
        store = Chroma(persist_directory=persist_dir, embedding_function=get_embeddings())
        return store, ["Docs unchanged - reusing saved index."]

    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)  # avoids duplicate chunks piling up

    documents, warnings = load_paths(paths)
    if not documents:
        return None, warnings
    chunks = split_documents(documents)
    store = Chroma.from_documents(
        chunks, get_embeddings(), persist_directory=persist_dir
    )
    os.makedirs(persist_dir, exist_ok=True)
    with open(fp_file, "w") as f:
        f.write(fp)
    return store, warnings + [f"Indexed {len(documents)} pages/files into {len(chunks)} chunks."]


def build_memory_store(documents):
    """Web use: in-memory store with a unique collection name per user session,
    so different visitors never see each other's documents."""
    chunks = split_documents(documents)
    return Chroma.from_documents(
        chunks,
        get_embeddings(),
        collection_name=f"session_{uuid4().hex}",
    ), len(chunks)


# ---------- chain ----------
def build_chain(vectorstore, api_key=None, k=8):
    llm_kwargs = {"model": LLM_MODEL, "temperature": 0.3}
    if api_key:
        llm_kwargs["api_key"] = api_key  # otherwise ChatGroq reads GROQ_API_KEY
    llm = ChatGroq(**llm_kwargs)

    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
        k=10,
    )
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": k}),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": PROMPT},
        verbose=False,
    )


def format_sources(source_documents, limit=4):
    """Unique 'file, p.N' labels, in retrieval order."""
    seen = []
    for d in source_documents:
        name = os.path.basename(d.metadata.get("source", "unknown"))
        page = d.metadata.get("page")
        label = f"{name}, p.{page + 1}" if isinstance(page, int) else name
        if label not in seen:
            seen.append(label)
    return seen[:limit]
