"""
PDF Loading Module
==================
This module reads PDF files and extracts text content, one page at a time.

Why pypdf?
1. Pure Python, no system dependencies (so it works everywhere).
2. Lightweight and free.
3. Good quality for text-based PDFs.

What about scanned PDFs (photos of text)?
pypdf cannot read those. You would need OCR (like pytesseract). 
We will keep it simple for now and assume normal text PDFs.
"""

from pypdf import PdfReader
from typing import List, Dict


def load_pdf(file_path: str) -> List[Dict]:
    """
    Read a PDF and return its text, organized by page.

    Why page by page (and not as one big string)?
    Because later we want to tell the user "this answer came from page 12".
    Tracking the page number now saves us from headaches later.

    Args:
        file_path: Path to the PDF on disk.

    Returns:
        A list like:
        [
            {"page": 1, "content": "text from page 1..."},
            {"page": 2, "content": "text from page 2..."},
            ...
        ]
    """
    reader = PdfReader(file_path)
    pages = []

    # enumerate(..., start=1) gives us 1-based page numbers, which match
    # how humans read PDFs ("page 1, page 2..." not "page 0, page 1...").
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        # Some PDFs have blank pages, or pages with only images.
        # We skip them so they do not pollute our chunks.
        if text and text.strip():
            pages.append({
                "page": page_number,
                "content": text.strip()
            })

    return pages
