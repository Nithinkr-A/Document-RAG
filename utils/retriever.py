"""
Retriever and QA Chain Module
=============================
This is where everything comes together. The flow is:

1. User asks a question.
2. (NEW) If there is chat history, the LLM rewrites the question as a 
   standalone version that does not rely on prior context.
   Example: "What year?" becomes "In what year did Gauss prove the FToA?"
3. The (possibly rewritten) question gets embedded.
4. FAISS finds the most similar chunks (retrieval).
5. Those chunks plus the question go to the LLM.
6. The LLM writes an answer.
7. The Q&A pair gets appended to chat history for the next turn.

This pattern is called Conversational RAG. The key insight is step 2: 
without question rewriting, follow-ups like "what year?" break, because 
that phrase alone is not retrievable. A small extra LLM call solves it.

We use ConversationBufferWindowMemory to keep only the last N turns, 
so the prompt does not bloat as the chat grows.
"""

import os
from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
from utils.prompts import QA_PROMPT, DOCUMENT_PROMPT


# Prompt used for step 2: question condensation.
# Given the chat history and a follow-up, the LLM produces a self-contained 
# version of the question that retrieval can work with.
CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template(
    """Given the chat history and a follow-up question, rewrite the follow-up 
as a standalone question that can be understood on its own, without the chat history.

If the follow-up is already self-contained, return it unchanged.
Do not answer the question. Only rewrite it.

Chat History:
{chat_history}

Follow-up Question: {question}

Standalone Question:"""
)


def build_qa_chain(
    vectorstore,
    k: int = 3,
    model_name: str = "openai/gpt-oss-120b",
    memory_window: int = 3,
):
    """
    Build a Conversational QA chain with retrieval and short-term memory.

    Args:
        vectorstore: The FAISS index you built earlier.
        k: Chunks to retrieve per question. 3 is a good balance.
        model_name: Which Groq-hosted model to use.
                    "openai/gpt-oss-120b": strong instruction following.
                    "openai/gpt-oss-20b": smaller, faster.
        memory_window: How many past Q&A pairs to remember. 
                       3 is enough for natural follow-ups without bloating the prompt.

    Returns:
        A ConversationalRetrievalChain. 
        Call with chain.invoke({"question": "..."}).
        Note: input key is "question" (not "query"), output key is "answer" (not "result").
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    llm = ChatGroq(
        model_name=model_name,
        temperature=0.1,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    # Memory: a sliding window of the last `memory_window` turns.
    # 
    # Why "window" instead of "buffer"?
    # ConversationBufferMemory keeps EVERYTHING (grows forever, eventually 
    # overflows the context window).
    # ConversationBufferWindowMemory keeps only the last K turns, dropping 
    # older ones. Much safer for long chats.
    #
    # output_key="answer" tells memory which field of the chain output to save.
    # We need this because ConversationalRetrievalChain returns multiple fields 
    # (answer, source_documents) and memory needs to know which one to remember.
    memory = ConversationBufferWindowMemory(
        k=memory_window,
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    # Now stitch it all together.
    # 
    # combine_docs_chain_kwargs lets us pass our existing QA_PROMPT and 
    # DOCUMENT_PROMPT through to the final answer-generation step.
    # condense_question_prompt is for the question-rewriting step.
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        condense_question_prompt=CONDENSE_QUESTION_PROMPT,
        combine_docs_chain_kwargs={
            "prompt": QA_PROMPT,
            "document_prompt": DOCUMENT_PROMPT,
        },
        return_source_documents=True,
        # By default, the rewritten standalone question is hidden. 
        # Setting this True lets us see it for debugging.
        # We will not display it to the user, but it is handy in development.
        return_generated_question=False,
    )

    return qa_chain