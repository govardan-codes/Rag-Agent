"""
RAG pipeline: ingest documents -> chunk -> embed -> store in FAISS -> retrieve.

Kept provider-agnostic at the boundaries: swapping OpenAIEmbeddings for
another provider's embedding class is a one-line change here, and nothing
else in the app needs to know about it.
"""

from __future__ import annotations

import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import FAISS_INDEX_DIR, OPENAI_EMBEDDING_MODEL

_embeddings = OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)


def _load_documents(file_path: str):
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path, encoding="utf-8")
    return loader.load()


def ingest_document(file_path: str) -> int:
    """Load a document, chunk it, embed the chunks, and add them to the
    local FAISS index (creating the index if it doesn't exist yet).

    Returns the number of chunks added.
    """
    docs = _load_documents(file_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
    )
    chunks = splitter.split_documents(docs)
    for chunk in chunks:
        chunk.metadata["source"] = os.path.basename(file_path)

    if os.path.exists(FAISS_INDEX_DIR):
        store = FAISS.load_local(
            FAISS_INDEX_DIR, _embeddings, allow_dangerous_deserialization=True
        )
        store.add_documents(chunks)
    else:
        store = FAISS.from_documents(chunks, _embeddings)

    store.save_local(FAISS_INDEX_DIR)
    return len(chunks)


def load_vectorstore() -> FAISS:
    if not os.path.exists(FAISS_INDEX_DIR):
        raise FileNotFoundError(
            "No FAISS index found yet -- upload a document first."
        )
    return FAISS.load_local(
        FAISS_INDEX_DIR, _embeddings, allow_dangerous_deserialization=True
    )


def retrieve(query: str, k: int = 4):
    """Return the top-k most relevant chunks for a query, each with its
    source filename so answers can be grounded and cited."""
    store = load_vectorstore()
    results = store.similarity_search(query, k=k)
    return [
        {"content": doc.page_content, "source": doc.metadata.get("source", "unknown")}
        for doc in results
    ]
