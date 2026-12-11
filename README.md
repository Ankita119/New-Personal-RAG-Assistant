# 📚 Personal RAG Assistant

A chatbot that answers questions from **your own documents** (PDF, TXT, Markdown). It uses Retrieval-Augmented Generation (RAG): your files are split into chunks, embedded, and searched at question time, and only the most relevant chunks are given to an LLM to write the answer. If the answer isn't in your documents, it says so instead of making something up.

It comes in two versions that share the same core logic:

- **Web app** (Streamlit): upload files in the browser and chat.
- **Command-line app**: put files in a `docs/` folder and chat in the terminal.

**Live demo:** _add your Streamlit app link here_

## Features

- Reads `.pdf`, `.txt` and `.md` files
- Answers **only from your documents**, with a fixed fallback: *"I couldn't find that in your documents."*
- Shows **sources** (file name and page number) for every answer
- Remembers the **last 10 exchanges**, so follow-up questions like "what about its limitations?" work
- Embeddings run **locally** (no embedding API needed)
- Skips unreadable files with a warning instead of crashing
- CLI version saves its index and rebuilds only when your documents change
- Web version keeps a **separate in-memory index per visitor session**

## How it works

```
Your files (PDF / TXT / MD)
   │
   ▼
Load text ──► Split into chunks (1000 chars, 200 overlap)
   │
   ▼
Embed chunks with all-MiniLM-L6-v2 ──► Store in ChromaDB
                                             │
Your question ──► (rewritten using chat history if it's a follow-up)
                                             │
                                             ▼
                              Retrieve the 8 most similar chunks
                                             │
                                             ▼
                      Groq LLM answers using only those chunks
                                             │
                                             ▼
                                   Answer + sources
```

## Tech stack

| Part | Tool |
|---|---|
| Framework | [LangChain](https://python.langchain.com/) |
| LLM | `openai/gpt-oss-120b` via the [Groq](https://groq.com/) API |
| Embeddings | `all-MiniLM-L6-v2` ([sentence-transformers](https://www.sbert.net/)), run locally |
| Vector database | [ChromaDB](https://www.trychroma.com/) |
| PDF reading | [pypdf](https://pypdf.readthedocs.io/) |
| Web interface | [Streamlit](https://streamlit.io/) |
| Config | python-dotenv |

## Project structure

```
personal-rag-assistant/
├── app.py            # Streamlit web interface
├── rag.py            # Command-line interface
├── rag_core.py       # Shared RAG logic (loading, splitting, embedding, chain)
├── requirements.txt  # Python dependencies
├── .gitignore
└── README.md
```

`app.py` and `rag.py` are two front ends for the same logic in `rag_core.py`.

## Getting started

### Prerequisites

- Python 3.12
- A free Groq API key from [console.groq.com](https://console.groq.com/)

### Installation

```bash
git clone https://github.com/Ankita119/personal-rag-assistant.git
cd personal-rag-assistant

python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```
GROQ_API_KEY=your_key_here
```

> The first run downloads the embedding model (roughly 90 MB), so it takes a little longer.

### Run the web app

```bash
streamlit run app.py
```

1. Upload one or more files in the sidebar
2. Click **Build knowledge base**
3. Ask questions in the chat box

### Run the command-line app

```bash
mkdir docs        # then copy your PDFs / .txt / .md files into it
python rag.py
```

Type your questions at the `You:` prompt, and `quit` to exit. The index is saved in `chroma_db/` and rebuilt automatically when the files in `docs/` change.

## Deploying to Streamlit Community Cloud

1. Push this repo to GitHub. Make sure `.env`, `docs/` and `chroma_db/` are **not** committed (the included `.gitignore` excludes them).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app**, select this repo and branch, and set the main file to `app.py`.
4. Under **Advanced settings**, choose Python 3.12 and add your key under **Secrets**:
   ```toml
   GROQ_API_KEY = "your_key_here"
   ```
5. Deploy. The first build is slow because PyTorch is installed as part of `sentence-transformers`.

Visitors can also paste their own Groq key in the app's sidebar.

## Configuration

Common settings are at the top of `rag_core.py` and in the functions below:

| Setting | Where | Default |
|---|---|---|
| LLM model | `LLM_MODEL` | `openai/gpt-oss-120b` |
| Embedding model | `EMBED_MODEL` | `all-MiniLM-L6-v2` |
| Chunk size / overlap | `split_documents()` | 1000 / 200 |
| Chunks retrieved | `build_chain(k=...)` | 8 |
| Chat memory | `build_chain()` | last 10 exchanges |
| Temperature | `build_chain()` | 0.3 |
| Prompt wording | `PROMPT` | study-assistant, answer only from context |

## Limitations

- Scanned PDFs (images with no text layer) can't be read without OCR.
- The web app's index lives in memory, so it is lost when the app restarts or the session ends. Re-upload your files after that.
- Retrieved text and your questions are sent to Groq's API to generate answers, so don't upload documents you aren't comfortable sharing with that service. Only the embedding step runs locally.
- Answer quality depends on chunking and retrieval. Very short or highly technical queries may miss relevant passages.

## Ideas for improvement

- Hybrid search (keyword BM25 + vector search)
- A reranker to improve which chunks reach the LLM
- Structure-aware chunking for Markdown headings
- OCR support for scanned PDFs
- Streaming responses
- A small evaluation set to measure retrieval quality
- Migrating from legacy LangChain chains to LangGraph

## Acknowledgements

Built with [LangChain](https://python.langchain.com/), [ChromaDB](https://www.trychroma.com/), [Sentence-Transformers](https://www.sbert.net/), [Groq](https://groq.com/) and [Streamlit](https://streamlit.io/).

## License

_Add a license (for example MIT) via GitHub's "Add file → Create new file → LICENSE" and choose a template._
