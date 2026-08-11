"""
Document Q&A Streamlit App
==========================
Run with:
    streamlit run app.py

Before running, set your Groq API key. Either:
1. Create a .env file with:  GROQ_API_KEY=your_key_here
2. Or export it in the shell:  export GROQ_API_KEY=your_key_here

Get a free key at: https://console.groq.com
"""

import os
import re
import streamlit as st
from dotenv import load_dotenv

from utils.pdf_loader import load_pdf
from utils.chunking import chunk_pages
from utils.embeddings import get_embedding_model
from utils.vectorstore import create_vectorstore
from utils.retriever import build_qa_chain


def normalize_math_delimiters(text: str) -> str:
    """
    Safety net for LLM math rendering.

    Some LLMs (especially OpenAI-style ones) use LaTeX delimiters that 
    Streamlit's markdown does NOT render:
        \\(...\\)  for inline math
        \\[...\\]  for display math

    Streamlit DOES render:
        $...$    for inline math
        $$...$$  for display math

    This function converts the former to the latter so equations show up 
    as actual math, not as raw LaTeX source.

    We do this in the UI layer (not the prompt) as a belt-and-braces approach: 
    even if the prompt rule is ignored, the user still sees clean math.
    """
    # \[ ... \]  ->  $$ ... $$  (display math, may span lines)
    text = re.sub(r"\\\[(.+?)\\\]", r"$$\1$$", text, flags=re.DOTALL)
    # \( ... \)  ->  $ ... $    (inline math)
    text = re.sub(r"\\\((.+?)\\\)", r"$\1$", text, flags=re.DOTALL)
    return text


# Load variables from .env if present.
load_dotenv()

# Streamlit page setup.
st.set_page_config(
    page_title="Document Q&A",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Chat with your PDF")
st.caption("Upload a PDF, ask anything. Answers come straight from the document.")


# Streamlit reruns the whole script on every interaction.
# session_state is how we keep things alive between reruns.
# Without it, the QA chain would be rebuilt on every click.
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None


# -------------------------------
# Sidebar: PDF upload + pipeline
# -------------------------------
with st.sidebar:
    st.header("1. Upload your PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    # Process the file only if it is new (avoid rebuilding on every rerun).
    if uploaded_file is not None and uploaded_file.name != st.session_state.pdf_name:
        os.makedirs("uploads", exist_ok=True)
        file_path = os.path.join("uploads", uploaded_file.name)

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # The pipeline runs step by step so the user sees progress.
        with st.spinner("Reading the PDF..."):
            pages = load_pdf(file_path)
        st.success(f"Loaded {len(pages)} pages")

        with st.spinner("Splitting into chunks..."):
            documents = chunk_pages(pages)
        st.success(f"Created {len(documents)} chunks")

        with st.spinner("Loading embedding model (first run downloads ~80MB)..."):
            embedding_model = get_embedding_model()

        with st.spinner("Building vector store..."):
            vectorstore = create_vectorstore(documents, embedding_model)

        with st.spinner("Setting up the QA chain..."):
            st.session_state.qa_chain = build_qa_chain(vectorstore)
            st.session_state.pdf_name = uploaded_file.name
            st.session_state.messages = []  # fresh chat for the new PDF

        st.success("Ready. Ask a question on the right.")

    st.divider()
    st.markdown("**Pipeline:**")
    st.markdown(
        "1. Read PDF (pypdf).\n"
        "2. Chunk text (LangChain).\n"
        "3. Embed each chunk (sentence-transformers).\n"
        "4. Store vectors (FAISS).\n"
        "5. Retrieve relevant chunks for your question.\n"
        "6. LLM (Llama 3.1 via Groq) writes the answer."
    )


# -------------------------------
# Main area: chat interface
# -------------------------------
if st.session_state.qa_chain is None:
    st.info("👈 Upload a PDF in the sidebar to begin.")
else:
    # Render chat history.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message:
                with st.expander("View source chunks"):
                    for i, source in enumerate(message["sources"], start=1):
                        st.markdown(f"**Chunk {i} (page {source['page']}):**")
                        st.markdown(f"> {source['text']}")

    # Chat input box at the bottom.
    question = st.chat_input("Ask anything about your document...")

    if question:
        # Show user message immediately.
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Run the chain and show the answer.
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # ConversationalRetrievalChain uses "question" as input key 
                # (RetrievalQA used "query"). The chain handles chat history 
                # internally via its memory object, so we do NOT pass history here.
                result = st.session_state.qa_chain.invoke({"question": question})

            answer = result["answer"]  # output key is now "answer", not "result"
            answer = normalize_math_delimiters(answer)
            source_docs = result["source_documents"]

            st.markdown(answer)

            # Collect citations for display.
            sources = []
            for doc in source_docs:
                sources.append({
                    "page": doc.metadata.get("page", "?"),
                    "text": doc.page_content[:300] + "..."
                })

            with st.expander("View source chunks"):
                for i, source in enumerate(sources, start=1):
                    st.markdown(f"**Chunk {i} (page {source['page']}):**")
                    st.markdown(f"> {source['text']}")

            # Save assistant message with sources so they persist on rerun.
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })