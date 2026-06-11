"""Sandbox app (submission spec §10.5) — Streamlit / HuggingFace Spaces.

Upload a candidate JSONL sample (≤ a few hundred rows), get the ranked CSV.
Runs the exact same RankingPipeline as the submission, on the live path,
within the CPU budget.

    streamlit run sandbox/app.py
"""

import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from redrob_ranker.pipeline import RankingPipeline  # noqa: E402

st.set_page_config(page_title="Redrob Ranker Sandbox", layout="wide")
st.title("Redrob Ranker — Sandbox")
st.caption("Same code path as the submission. Upload a candidates JSONL sample "
           "(≤ a few hundred rows) and get the ranked CSV in under the 5-minute budget.")

uploaded = st.file_uploader("candidates sample (.jsonl)", type=["jsonl", "json"])
top_k = st.slider("Top K", 5, 100, 20)

if uploaded is not None and st.button("Rank candidates", type="primary"):
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = Path(tmp.name)
    with st.spinner("Extracting features, encoding on CPU, scoring ..."):
        result = RankingPipeline().run(tmp_path, top_k=top_k)
    tmp_path.unlink(missing_ok=True)

    st.success(f"Ranked {result.pool_size} candidates in {result.elapsed_seconds:.1f}s "
               f"({result.honeypots_excluded} honeypot-flagged excluded).")
    rows = [{"rank": r.rank, "candidate_id": r.candidate_id,
             "score": r.score, "reasoning": r.reasoning} for r in result.ranked]
    st.dataframe(rows, use_container_width=True)

    csv = "candidate_id,rank,score,reasoning\n" + "\n".join(
        f'{r["candidate_id"]},{r["rank"]},{r["score"]:.6f},"{r["reasoning"]}"'
        for r in rows)
    st.download_button("Download submission CSV", csv, "submission_sample.csv", "text/csv")
