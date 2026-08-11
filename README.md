# 📄 Document Q&A with RAG

Upload any PDF (research paper, resume, textbook, contract) and chat with it.
Built end to end with open source tools.

## Tech Stack

| Layer | Tool | Why |
|---|---|---|
| UI | Streamlit | Fastest way to build data apps |
| Orchestration | LangChain | Standard RAG framework |
| PDF reading | pypdf | Pure Python, no dependencies |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Free, local, fast |
| Vector store | FAISS | Open source, blazing fast |
| LLM | Llama 3.1 via Groq | Open source weights, fast, free tier |

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate      # Mac or Linux
   venv\Scripts\activate         # Windows
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Get a free Groq API key at https://console.groq.com

4. Create a `.env` file in the project root:
   ```
   GROQ_API_KEY=your_key_here
   ```

5. Run the app:
   ```bash
   streamlit run app.py
   ```

## How RAG Works (the short version)

1. **Load**: read PDF page by page.
2. **Chunk**: split into ~1000 character pieces with overlap.
3. **Embed**: turn each chunk into a vector using sentence-transformers.
4. **Store**: keep vectors in a FAISS index.
5. **Retrieve**: when a question comes in, embed it and find similar chunks.
6. **Generate**: send retrieved chunks + question to the LLM, get the answer.

## Project Structure

```
Document-RAG/
├── app.py                  # Streamlit UI
├── requirements.txt
├── README.md
├── .env                    # Your API key (do NOT commit this)
├── uploads/                # Saved PDFs
└── utils/
    ├── __init__.py
    ├── pdf_loader.py       # Read PDFs page by page
    ├── chunking.py         # Split text into overlapping chunks
    ├── embeddings.py       # HuggingFace sentence transformers
    ├── vectorstore.py      # FAISS create / load
    ├── retriever.py        # Build the QA chain
    └── prompts.py          # LLM prompt templates
```

## Going Local (no API at all)

Want to run completely offline with no external API calls?

1. Install [Ollama](https://ollama.com).
2. Pull a model: `ollama pull llama3.1:8b`
3. In `utils/retriever.py`, replace:
   ```python
   from langchain_groq import ChatGroq
   llm = ChatGroq(model_name=model_name, ...)
   ```
   with:
   ```python
   from langchain_ollama import ChatOllama
   llm = ChatOllama(model="llama3.1:8b", temperature=0.1)
   ```
4. Add `langchain-ollama` to requirements.txt.

## Features to Add Next

These make great portfolio extensions:

- **Multi-PDF support**: upload several PDFs and compare them.
- **Conversational memory**: remember prior questions in the chat.
- **OCR support**: handle scanned PDFs (pytesseract).
- **Evaluation with Ragas**: measure faithfulness, answer relevancy, context precision.
- **FastAPI backend**: separate API and UI for production.
- **Authentication**: per-user document storage.

## Interview Questions to Prepare

1. Why RAG instead of fine-tuning?
2. Why FAISS over other vector stores?
3. How did you pick chunk size and overlap?
4. What happens when the answer is not in the PDF? (Our prompt handles this.)
5. How do you prevent hallucinations? (Strict prompt + return source documents.)
6. How does cosine similarity work?
7. How would you scale this to millions of documents?
