"""
RAG Evaluation Script
=====================
Runs your hand-written test set through the RAG pipeline and scores 
the answers with Ragas across 4 metrics.

Usage:
    python evaluation/evaluate.py path/to/your.pdf

If no path is given, uses DEFAULT_PDF_PATH below.

What it does:
    1. Builds the same RAG chain your Streamlit app uses.
    2. Runs each test case, CLEARING MEMORY between them
       (so questions do not bleed into each other).
    3. Collects question, answer, retrieved contexts, ground truth.
    4. Sends everything to Ragas, which uses an LLM judge to score:
         - faithfulness
         - answer_relevancy
         - context_precision
         - context_recall
    5. Saves per-question results to a CSV.
    6. Prints overall + per-category summary.

How long it takes:
    Roughly 5 to 10 minutes for 18 test cases. Each case triggers:
        1 LLM call to answer
       ~4 LLM calls from Ragas (one per metric, sometimes more)
    Total: about 90 LLM calls. Groq free tier handles this fine 
    if we throttle slightly.
"""

import os
import sys
import time
import argparse
from pathlib import Path

# Make 'utils' and 'evaluation' importable when running this script directly.
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from dotenv import load_dotenv
from datasets import Dataset

from langchain_groq import ChatGroq

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig

from utils.pdf_loader import load_pdf
from utils.chunking import chunk_pages
from utils.embeddings import get_embedding_model
from utils.vectorstore import create_vectorstore
from utils.retriever import build_qa_chain
from evaluation.test_cases import TEST_CASES


load_dotenv()


# ========================================
# Configuration
# ========================================
DEFAULT_PDF_PATH = "uploads/upload_pdf.pdf"
RESULTS_DIR = Path(__file__).parent / "results"
DELAY_BETWEEN_QUESTIONS = 1.5  # seconds, gentle on Groq rate limits
RAGAS_MAX_WORKERS = 2          # how many parallel LLM calls Ragas may make


# ========================================
# Step 1: Build the chain
# ========================================
def build_chain_for_pdf(pdf_path: str):
    """Reuse the exact same pipeline the Streamlit app uses."""
    print(f"\nLoading PDF: {pdf_path}")
    pages = load_pdf(pdf_path)
    print(f"  {len(pages)} pages loaded")

    documents = chunk_pages(pages)
    print(f"  {len(documents)} chunks created")

    embedding_model = get_embedding_model()
    print("  Embedding model loaded")

    vectorstore = create_vectorstore(documents, embedding_model)
    print("  Vector store built")

    qa_chain = build_qa_chain(vectorstore)
    print("  QA chain ready")

    return qa_chain


# ========================================
# Step 2: Run test cases through the chain
# ========================================
def run_test_cases(qa_chain, test_cases):
    """
    For each test case:
      - clear memory (critical: otherwise turn N sees turns 1..N-1)
      - ask the question
      - record question, answer, retrieved chunks, ground truth, category

    Returns a list of dicts ready for Ragas.
    """
    results = []

    for i, case in enumerate(test_cases, start=1):
        # Preview the question (truncated) for progress visibility.
        preview = case["question"][:70]
        print(f"\n[{i}/{len(test_cases)}] {preview}...")

        # CRITICAL: clear conversational memory between test cases.
        # ConversationalRetrievalChain remembers history by default,
        # which would corrupt independent test cases.
        qa_chain.memory.clear()

        try:
            response = qa_chain.invoke({"question": case["question"]})
            answer = response["answer"]
            contexts = [doc.page_content for doc in response["source_documents"]]
            print(f"    answer preview: {answer[:80]}...")
        except Exception as e:
            print(f"    ERROR: {e}")
            answer = f"ERROR: {e}"
            contexts = []

        results.append({
            "question": case["question"],
            "answer": answer,
            "contexts": contexts,
            "ground_truth": case["ground_truth"],
            "category": case["category"],
        })

        # Small pause so we do not overwhelm Groq's per-minute limits.
        time.sleep(DELAY_BETWEEN_QUESTIONS)

    return results


# ========================================
# Step 3: Configure Ragas to use OUR stack
# ========================================
def configure_ragas():
    """
    Ragas defaults to OpenAI, which costs money and needs a separate key.
    We override with Groq (LLM judge) and HuggingFace (embeddings).

    Why temperature=0 for the judge?
    Evaluation needs to be CONSISTENT. The same answer should get the same
    score every time. Higher temperature would make the judge inconsistent.
    """
    print("\nConfiguring Ragas with Groq + HuggingFace...")

    judge_llm = LangchainLLMWrapper(
        ChatGroq(
            model_name="openai/gpt-oss-120b",
            temperature=0.0,
            api_key=os.getenv("GROQ_API_KEY"),
        )
    )

    judge_embeddings = LangchainEmbeddingsWrapper(
        get_embedding_model()
    )

    return judge_llm, judge_embeddings


# ========================================
# Step 4: Run Ragas
# ========================================
def run_ragas_evaluation(results, judge_llm, judge_embeddings):
    """
    Convert results to a Ragas-shaped dataset and run all four metrics.

    Ragas expects exactly these column names:
        question, answer, contexts, ground_truth
    """
    print("\n=== Running Ragas evaluation (this is the slow part) ===")

    ragas_data = {
        "question":     [r["question"]     for r in results],
        "answer":       [r["answer"]       for r in results],
        "contexts":     [r["contexts"]     for r in results],
        "ground_truth": [r["ground_truth"] for r in results],
    }
    dataset = Dataset.from_dict(ragas_data)

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]

    # RunConfig lets us control how many parallel LLM calls Ragas may make.
    # Keeping it low protects us from rate limits.
    run_config = RunConfig(max_workers=RAGAS_MAX_WORKERS, timeout=180)

    scores = evaluate(
        dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=run_config,
    )

    return scores


# ========================================
# Step 5: Save and summarize
# ========================================
# ========================================
# Step 4.5: Refusal accuracy (a metric Ragas can't give us)
# ========================================
REFUSAL_PHRASE = "i could not find this in the document"


def check_refusal_accuracy(results):
    """
    Ragas's four metrics (faithfulness, relevancy, precision, recall) all 
    assume the answer contains factual claims to verify. A correct refusal 
    ("I could not find this in the document.") contains NO claims, so those 
    metrics return noisy, near-meaningless scores for out_of_scope questions. 
    We saw this firsthand: identical refusals scored 0.0, 1.0, and 0.0 
    faithfulness across three near-identical cases in one run.

    This is a separate, simple, PROGRAMMATIC check (no LLM judge, no noise) 
    that answers the one question that actually matters for this category: 
    did the system correctly decline to answer?

    Returns a dict: {"correct": N, "total": M, "accuracy": N/M}
    """
    out_of_scope_results = [r for r in results if r["category"] == "out_of_scope"]

    if not out_of_scope_results:
        return None

    correct = 0
    for r in out_of_scope_results:
        answer_lower = r["answer"].lower()
        if REFUSAL_PHRASE in answer_lower:
            correct += 1

    return {
        "correct": correct,
        "total": len(out_of_scope_results),
        "accuracy": correct / len(out_of_scope_results),
    }


def save_and_summarize(results, scores):
    """Save per-question CSV and print overall + per-category breakdown."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = scores.to_pandas()

    # Attach the category column for grouped analysis.
    df["category"] = [r["category"] for r in results]

    output_path = RESULTS_DIR / "evaluation_results.csv"
    df.to_csv(output_path, index=False)
    print(f"\nFull per-question results saved to: {output_path}")

    metric_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    metric_cols = [m for m in metric_cols if m in df.columns]

    # Overall scores
    print("\n" + "=" * 50)
    print("OVERALL SCORES (averaged across all 18 questions)")
    print("=" * 50)
    for metric in metric_cols:
        mean = df[metric].mean()
        bar = "#" * int(mean * 40)
        print(f"  {metric:22s} {mean:.3f}  {bar}")

    # Scores by category
    print("\n" + "=" * 50)
    print("SCORES BY CATEGORY")
    print("=" * 50)
    for category in sorted(df["category"].unique()):
        cat_df = df[df["category"] == category]
        print(f"\n  {category} ({len(cat_df)} cases):")
        for metric in metric_cols:
            mean = cat_df[metric].mean()
            print(f"    {metric:22s} {mean:.3f}")

    # Refusal accuracy: a separate check, NOT one of the Ragas metrics.
    # Ragas's metrics assume factual claims to verify, which a correct
    # refusal does not have. We measure refusals programmatically instead.
    refusal_stats = check_refusal_accuracy(results)
    if refusal_stats:
        print("\n" + "=" * 50)
        print("REFUSAL ACCURACY (out_of_scope category, programmatic check)")
        print("=" * 50)
        print(
            f"  {refusal_stats['correct']}/{refusal_stats['total']} correct "
            f"refusals ({refusal_stats['accuracy']:.0%})"
        )
        print(
            "  Note: this is measured separately from the four Ragas metrics "
            "above. Ragas's faithfulness/relevancy/precision/recall all assume "
            "the answer contains factual claims to verify, which a correct "
            "refusal does not have, so those metrics are not meaningful for "
            "this category."
        )


# ========================================
# Main
# ========================================
def main():
    parser = argparse.ArgumentParser(
        description="Run Ragas evaluation on the RAG system."
    )
    parser.add_argument(
        "pdf_path",
        nargs="?",
        default=DEFAULT_PDF_PATH,
        help=f"Path to PDF to evaluate against (default: {DEFAULT_PDF_PATH})",
    )
    args = parser.parse_args()

    if not Path(args.pdf_path).exists():
        print(f"ERROR: PDF not found: {args.pdf_path}")
        print("Tip: upload a PDF through the Streamlit app first, or pass an explicit path.")
        sys.exit(1)

    qa_chain = build_chain_for_pdf(args.pdf_path)

    print(f"\n=== Running {len(TEST_CASES)} test cases ===")
    results = run_test_cases(qa_chain, TEST_CASES)

    judge_llm, judge_embeddings = configure_ragas()
    scores = run_ragas_evaluation(results, judge_llm, judge_embeddings)
    save_and_summarize(results, scores)

    print("\nDone.")


if __name__ == "__main__":
    main()