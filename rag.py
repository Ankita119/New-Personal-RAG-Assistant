"""Command-line version. Run: python rag.py"""
import os

from dotenv import load_dotenv

load_dotenv()

from rag_core import build_chain, format_sources, load_or_build_store  # noqa: E402


def main():
    os.makedirs("./docs", exist_ok=True)
    print("Preparing documents...")
    store, messages = load_or_build_store()
    for m in messages:
        print(" -", m)
    if store is None:
        print("No usable documents found. Add PDFs/.txt/.md files to docs/ and retry.")
        return

    chain = build_chain(store)
    print("\nRAG Assistant ready. Type your questions ('quit' to exit):\n")
    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            break
        response = chain.invoke({"question": question})
        print(f"\nAssistant: {response['answer']}\n")
        print("Sources: " + "; ".join(format_sources(response["source_documents"])) + "\n")


if __name__ == "__main__":
    main()
