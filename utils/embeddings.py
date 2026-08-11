"""
Embeddings Module
=================
What is an embedding?

An embedding is a list of numbers that captures the "meaning" of text.
Texts with similar meaning end up with similar numbers.

A very simplified example:
   "king"   -> [0.8, 0.2, 0.9, ...]
   "queen"  -> [0.8, 0.3, 0.9, ...]
   "apple"  -> [0.1, 0.9, 0.2, ...]

"king" and "queen" are close in this number space. "apple" is far away.
This is how the AI knows what content is relevant to your question 
without using keyword matching.

Why sentence-transformers (HuggingFace)?
1. Fully open source.
2. Runs on your own machine, so no API costs and no data leaves your computer.
3. The all-MiniLM-L6-v2 model is tiny (about 80 MB) but very capable.

When to upgrade?
For higher accuracy at a small speed cost, try "BAAI/bge-small-en-v1.5"
or "BAAI/bge-base-en-v1.5". These score higher on the MTEB benchmark.
"""

from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """
    Load a sentence-transformer embedding model.

    First run: the model downloads from HuggingFace (about 80 MB for MiniLM).
    After that, it loads from your local cache instantly.

    Args:
        model_name: HuggingFace model identifier.
                    Defaults to a small, fast, all-around solid model.

    Returns:
        An embeddings object that LangChain can plug into the vector store.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        # Use "cuda" instead of "cpu" if you have a GPU. CPU is fine for this size.
        model_kwargs={"device": "cpu"},
        # normalize_embeddings=True makes cosine similarity work cleanly.
        # Without this, similarity scores can be inconsistent.
        encode_kwargs={"normalize_embeddings": True},
    )
    return embeddings
