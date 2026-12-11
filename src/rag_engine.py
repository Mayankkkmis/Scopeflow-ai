import glob
import os
import re

import chromadb

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "agency_knowledge"


def _get_collection():
    """Open or create the persistent ChromaDB collection."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def _split_by_heading(text: str) -> list[str]:
    """Split a markdown file into chunks at each '## ' heading."""
    parts = re.split(r"\n(?=## )", text)
    return [p.strip() for p in parts if p.strip()]


def index_documents() -> int:
    """Index all data/*.md files if the collection is empty. Returns the chunk count."""
    collection = _get_collection()
    if collection.count() > 0:
        return collection.count()

    documents, ids, metadatas = [], [], []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "*.md"))):
        filename = os.path.basename(path)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for i, chunk in enumerate(_split_by_heading(text)):
            documents.append(chunk)
            ids.append(f"{filename}-{i}")
            metadatas.append({"source": filename})

    if not documents:
        raise FileNotFoundError(f"No .md files found in {DATA_DIR}")

    collection.add(documents=documents, ids=ids, metadatas=metadatas)
    return collection.count()


def reset_index() -> None:
    """Delete the collection so it can be rebuilt."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # The collection did not exist yet


def retrieve(query: str, k: int = 3) -> list[dict]:
    """Return the k most relevant chunks as {"text": ..., "source": ...} dicts."""
    collection = _get_collection()
    if collection.count() == 0:
        index_documents()
    results = collection.query(
        query_texts=[query[:2000]],
        n_results=min(k, collection.count()),
    )
    return [
        {"text": doc, "source": meta["source"]}
        for doc, meta in zip(results["documents"][0], results["metadatas"][0])
    ]