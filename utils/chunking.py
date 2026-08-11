"""
Text Chunking Module
====================
The big idea: split long text into small, focused pieces.

Why chunk at all?
1. LLMs have a context window (a limit on how much text they can read).
2. Even with huge context windows, retrieval is more accurate when chunks 
   are small and topic-focused.

Analogy: imagine asking a friend "what does the book say about X?"
They would not read the whole book. They flip to the right pages.
Chunking + retrieval lets the AI do exactly that.

Why overlap between chunks?
Suppose a sentence gets cut in half by a chunk boundary. The first half 
ends one chunk, the second half starts the next. Without overlap, we lose 
that connection. Overlap stitches meaning across boundaries.

Why RecursiveCharacterTextSplitter?
It tries to split on "clean" boundaries first (paragraphs, then sentences, 
then words). This preserves meaning much better than a blind character split.
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from typing import List, Dict


def chunk_pages(
    pages: List[Dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """
    Split each page into smaller chunks, keeping track of which page they came from.

    Args:
        pages: Output of load_pdf, a list of {"page": int, "content": str}.
        chunk_size: Maximum characters per chunk. 1000 is a good starting point.
        chunk_overlap: Characters shared between adjacent chunks (helps context flow).

    Returns:
        A list of LangChain Document objects. Each Document carries:
        - page_content: the chunk text
        - metadata: where it came from (page number, chunk id)

    Tuning tip:
    Chunk size = 1000, overlap = 200 works well for most documents.
    For dense academic papers, try smaller chunks (500, 100).
    For narrative content like books, larger chunks (1500, 300) can help.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # The splitter tries each separator in order, preferring cleaner breaks.
        # Paragraph break first, then line break, then sentence, then word, then character.
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents = []
    for page in pages:
        chunks = splitter.split_text(page["content"])

        # We wrap each chunk in a Document with metadata.
        # That metadata is gold: it lets us cite the source page later.
        for chunk_index, chunk_text in enumerate(chunks):
            documents.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "page": page["page"],
                        "chunk_id": chunk_index,
                    }
                )
            )

    return documents
