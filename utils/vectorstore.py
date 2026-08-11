"""
Vector Store Module
===================
What is a vector store?

A specialized database for embeddings. Given a query vector, it can find 
the closest stored vectors in milliseconds, even with millions of entries.

Why FAISS (Facebook AI Similarity Search)?
1. Open source and battle-tested.
2. Lightning fast for in-memory search.
3. Easy to save to disk and reload (so we do not re-embed every time).

When would you NOT use FAISS?
If you need:
- Millions of vectors with frequent updates: try Qdrant or Weaviate.
- A managed cloud service: try Pinecone.
- Hybrid search (vectors + keywords): try Weaviate or Elasticsearch.

For a beginner project up to a few hundred thousand chunks, FAISS is perfect.
"""

import os
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from typing import List


def create_vectorstore(
    documents: List[Document],
    embedding_model,
    save_path: str = None,
) -> FAISS:
    """
    Build a FAISS index from documents. Optionally save to disk.

    What happens under the hood:
    1. Each document's text goes through the embedding model.
    2. The resulting vectors are stored in a FAISS index.
    3. FAISS organizes them so nearest-neighbor search is fast.

    Args:
        documents: Your chunks (LangChain Document objects with metadata).
        embedding_model: The embeddings object from embeddings.py.
        save_path: Optional folder to save the index for later reuse.

    Returns:
        A FAISS vector store, ready to search.
    """
    vectorstore = FAISS.from_documents(documents, embedding_model)

    if save_path:
        os.makedirs(save_path, exist_ok=True)
        vectorstore.save_local(save_path)

    return vectorstore


def load_vectorstore(save_path: str, embedding_model) -> FAISS:
    """
    Reload a saved FAISS index from disk.

    Important: you must use the SAME embedding model that created the index.
    Different models produce different vectors, and they will not be compatible.

    Args:
        save_path: Folder where the index was saved.
        embedding_model: Same embedding model used in create_vectorstore.

    Returns:
        The loaded FAISS vector store.
    """
    return FAISS.load_local(
        save_path,
        embedding_model,
        # FAISS uses pickle under the hood. Setting this True is safe for 
        # files you created yourself. Never load untrusted FAISS files.
        allow_dangerous_deserialization=True,
    )
