"""
Evaluation Dashboard
=====================
Visualizes the results of evaluation/evaluate.py as an interactive dashboard.

This file lives inside a `pages/` folder next to app.py. Streamlit treats 
ANY .py file in `pages/` as a separate page, automatically adding it to the 
sidebar navigation. No extra routing code needed, this is the "multipage 
app" pattern built into Streamlit.

Run with:
    streamlit run app.py
Then click "Evaluation Dashboard" in the sidebar.
"""

import streamlit as st
import pandas as pd
from pathlib import Path


st.set_page_config(page_title="Evaluation Dashboard", page_icon="📊", layout="wide")

# This file lives in pages/, so the project root is one level up.
RESULTS_PATH = Path(__file__).parent.parent / "evaluation" / "results" / "evaluation_results.csv"

REFUSAL_PHRASE = "i could not find this in the document"

# Short, plain-language explanation for each metric. Shown as captions so 
# anyone reading the dashboard (including an interviewer) understands what 
# the numbers mean without needing the README open beside them.
METRIC_INFO = {
    "faithfulness": "Is the answer grounded in the retrieved chunks, or does it contain unsupported claims?",
    "answer_relevancy": "Does the answer actually address what was asked, rather than going off topic?",
    "context_precision": "Of the chunks retrieved, how many were actually useful for answering?",
    "context_recall": "Did retrieval bring back everything needed to fully answer, or was something missing?",
}


@st.cache_data
def load_results(path: Path, file_mtime: float):
    """
    The extra `file_mtime` parameter is the key fix here.

    @st.cache_data caches by function arguments. Previously we only passed
    the file PATH, which never changes even when the file contents do, so
    Streamlit kept serving stale data after a fresh evaluation run.

    Now we also pass the file's last-modified timestamp (mtime). Every time
    evaluate.py rewrites the CSV, mtime changes, which changes the cache key,
    which forces Streamlit to re-read the file from disk automatically.
    No manual cache clearing needed.

    The `file_mtime` argument is not used inside the function body at all.
    Its only job is to sit in the cache key.
    """
    if not path.exists():
        return None
    return pd.read_csv(path)


def get_results():
    """Load results, auto-invalidating cache when the file changes."""
    if not RESULTS_PATH.exists():
        return None
    mtime = RESULTS_PATH.stat().st_mtime
    return load_results(RESULTS_PATH, mtime)


st.title("📊 RAG Evaluation Dashboard")
st.caption("Results from running evaluation/evaluate.py against the test set.")

df = get_results()

if df is None:
    st.warning(
        f"No evaluation results found at `{RESULTS_PATH}`.\n\n"
        "Run the evaluation script first:\n\n"
        "```bash\npython evaluation/evaluate.py uploads/your_pdf.pdf\n```"
    )
    st.stop()

# Ragas 0.2.x names columns user_input / response / reference. We fall back 
# to question / answer / ground_truth in case an older Ragas version (or a 
# manually edited CSV) used the older naming.
question_col = "user_input" if "user_input" in df.columns else "question"
response_col = "response" if "response" in df.columns else "answer"
reference_col = "reference" if "reference" in df.columns else "ground_truth"

metric_cols = [
    c for c in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    if c in df.columns
]


# ============================================================
# Section 1: Overall scores
# ============================================================
st.subheader("Overall scores")
st.caption(f"Averaged across all {len(df)} test questions.")

cols = st.columns(len(metric_cols))
for col, metric in zip(cols, metric_cols):
    mean_score = df[metric].mean()
    with col:
        # delta vs a 0.80 reference point: Streamlit colors it green if 
        # above, red if below, giving an at-a-glance "is this good" signal.
        st.metric(
            label=metric.replace("_", " ").title(),
            value=f"{mean_score:.2f}",
            delta=f"{mean_score - 0.80:+.2f} vs 0.80",
        )
        st.caption(METRIC_INFO[metric])

st.divider()


# ============================================================
# Section 2: Scores by category
# ============================================================
st.subheader("Scores by question category")
st.caption(
    "Each category stresses a different part of the pipeline. "
    "out_of_scope is explained separately below, its scores are not directly comparable to the others."
)

category_means = df.groupby("category")[metric_cols].mean()

try:
    styled = (
        category_means.style
        .format("{:.2f}", na_rep="n/a")
        .background_gradient(cmap="RdYlGn", vmin=0, vmax=1)
    )
    st.dataframe(styled, use_container_width=True)
except ImportError:
    # background_gradient needs matplotlib. If it is not installed, fall
    # back to a plain table rather than crashing the whole dashboard.
    st.dataframe(category_means.round(2), use_container_width=True)
    st.caption("Install matplotlib for a color-coded version of this table.")

st.bar_chart(category_means)

st.divider()


# ============================================================
# Section 3: Refusal accuracy (a check Ragas can't give us)
# ============================================================
if (df["category"] == "out_of_scope").any():
    st.subheader("Refusal accuracy (out-of-scope questions)")
    st.caption(
        "Ragas's four metrics above assume the answer contains factual claims to "
        "verify. A correct refusal has none, so those scores are not meaningful "
        "for this category (you'll see this reflected in the noisy numbers above). "
        "This is a separate, simple, programmatic check instead: did the system "
        "correctly say it could not find the answer?"
    )

    oos = df[df["category"] == "out_of_scope"]
    correct = oos[response_col].str.lower().str.contains(REFUSAL_PHRASE, na=False).sum()
    total = len(oos)

    st.metric("Correct refusals", f"{correct}/{total}", f"{correct/total:.0%}")

    with st.expander("View out-of-scope questions and answers"):
        for _, row in oos.iterrows():
            st.markdown(f"**Q: {row[question_col]}**")
            st.markdown(f"A: {row[response_col]}")
            st.divider()

    st.divider()


# ============================================================
# Section 4: Per-question detail, grouped by category
# ============================================================
st.subheader("All questions")

for category in sorted(df["category"].unique()):
    cat_df = df[df["category"] == category]
    with st.expander(f"{category} ({len(cat_df)} questions)"):
        for _, row in cat_df.iterrows():
            st.markdown(f"**{row[question_col]}**")

            score_parts = []
            for m in metric_cols:
                val = row[m]
                score_parts.append(f"{m}: {val:.2f}" if pd.notna(val) else f"{m}: n/a")
            st.caption(" · ".join(score_parts))

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("*Model answer:*")
                st.markdown(row[response_col])
            with col2:
                st.markdown("*Ground truth:*")
                st.markdown(row[reference_col])
            st.divider()


# ============================================================
# Section 5: Download
# ============================================================
st.download_button(
    "Download full results as CSV",
    df.to_csv(index=False),
    file_name="evaluation_results.csv",
    mime="text/csv",
)