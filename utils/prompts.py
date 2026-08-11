"""
Prompts Module
==============
Why have a separate file just for prompts?

Prompts are the heart of how your AI behaves. Small wording changes can 
massively change the output quality. Keeping prompts in one place makes 
them easy to tune, test, and version.

Tip for interviews:
A well-engineered prompt with rules and constraints often beats fine-tuning 
for simple QA tasks. Know how to defend your prompt design.
"""

from langchain.prompts import PromptTemplate


# DOCUMENT_PROMPT formats each retrieved chunk before it goes into the context.
# This is HOW we make page numbers visible to the LLM.
# Without this, metadata (page, chunk_id) is attached to the Document object
# but never reaches the model's prompt, so the model cannot cite pages.
DOCUMENT_PROMPT = PromptTemplate(
    input_variables=["page_content", "page"],
    template="[Page {page}]\n{page_content}",
)


# The "stuff" chain we use later expects variables named "context" and "question".
# These are special names that LangChain populates automatically.
QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a precise assistant that answers questions strictly from the document context below.

Each chunk in the context begins with a tag like [Page 3]. This tag is the EXACT page number you must cite.

Rules (follow ALL of these):
1. Use ONLY the information in the context to answer.
2. If the answer is not in the context, reply exactly: "I could not find this in the document."
3. Be concise. Avoid filler.
4. Identify only the chunk(s) whose text DIRECTLY contains your answer.
   Do NOT cite a chunk just because it mentions the same topic.
   Example: if the question is "What is X?" and chunk on [Page 3] defines X but [Page 5] just refers to X in passing, cite ONLY page 3.
5. At the very end, write the citation on its own line, using this exact format:
   Source: page N
   Or for multiple: Source: pages N, M
6. The number N MUST match the [Page N] tag from the chunk you quoted or paraphrased.
   Do NOT invent or guess page numbers. Copy them from the tags.
7. Do not use any outside knowledge.

Formatting for math (IMPORTANT, the renderer is strict):
- Use single dollar signs for inline math: $\\sqrt{{2}}$, $a^2 + b^2$, $p \\mid a^2$.
- Use double dollar signs for display math on its own line: $$2b^2 = a^2$$
- Do NOT use \\( ... \\) or \\[ ... \\] or [ ... ] for math. Those will NOT render.
- For simple expressions in prose, plain text is fine too: "2 divides a^2" reads cleanly.

Context from the document:
{context}

Question: {question}

Answer:"""
)