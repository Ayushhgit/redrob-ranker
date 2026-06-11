"""Regex evidence banks used to mine career-history text.

The skills array in this dataset is adversarial (keyword stuffers); career
description text is the trustworthy evidence source. Each bank maps an
evidence dimension to compiled patterns over lowercased career text.
"""

from __future__ import annotations

import re

# Compile to a single alternation per bank — one scan per candidate.
def _bank(*phrases: str) -> re.Pattern:
    return re.compile("|".join(phrases))

EVIDENCE_BANKS: dict[str, re.Pattern] = {
    # Production retrieval / ranking / recommendation systems — the JD's core ask.
    "retrieval_ranking": _bank(
        r"recommendation (system|engine|model)", r"recommender",
        r"semantic search", r"vector search", r"search (relevance|ranking|engine|infrastructure)",
        r"ranking (system|model|pipeline|algorithm)", r"re-?rank", r"learning[- ]to[- ]rank",
        r"\bltr\b", r"retrieval", r"\bbm25\b", r"matching (system|engine|algorithm)",
        r"personali[sz]ation", r"two[- ]tower", r"bi-encoder", r"cross-encoder",
        r"candidate (ranking|matching)", r"feed ranking", r"query understanding",
    ),
    "vector_infra": _bank(
        r"\bfaiss\b", r"elasticsearch", r"opensearch", r"\bqdrant\b", r"\bmilvus\b",
        r"weaviate", r"pinecone", r"\bpgvector\b", r"vector (database|db|index|store)",
        r"\bann\b index", r"\bhnsw\b", r"embedding (index|pipeline|drift|refresh)",
        r"index (refresh|rebuild)", r"\bsolr\b",
    ),
    "embeddings_ml": _bank(
        r"embedding", r"sentence-transformers", r"\bbge\b", r"\be5\b", r"word2vec",
        r"\bbert\b", r"transformer", r"fine-?tun", r"\blora\b", r"\bqlora\b", r"\bpeft\b",
        r"pytorch", r"tensorflow", r"xgboost", r"lightgbm", r"feature (engineering|store|pipeline)",
        r"model (training|serving|deployment)", r"\bmlops\b", r"machine learning", r"deep learning",
    ),
    "llm_work": _bank(
        r"\bllms?\b", r"large language model", r"\brag\b", r"retrieval[- ]augmented",
        r"prompt", r"\bgpt", r"openai", r"anthropic", r"claude", r"llama", r"mistral",
        r"langchain", r"llamaindex", r"agentic", r"chatbot",
    ),
    "eval_rigor": _bank(
        r"\bndcg\b", r"\bmrr\b", r"\bmap@", r"mean average precision", r"a/?b[- ]test",
        r"offline (eval|benchmark|metric)", r"online (eval|experiment|metric)",
        r"evaluation (framework|harness|pipeline|suite)", r"relevance (judgment|metric)",
        r"experiment(ation)? (platform|framework)", r"precision@", r"recall@",
        r"click-?through", r"engagement metric",
    ),
    "nlp_ir": _bank(
        r"\bnlp\b", r"natural language", r"text (classification|mining|understanding|processing)",
        r"named entity", r"\bner\b", r"topic model", r"information retrieval", r"\bir\b system",
        r"tf-?idf", r"language model", r"tokeni[sz]", r"document (ranking|classification)",
        r"resume pars", r"entity (extraction|resolution|linking)",
    ),
    "production": _bank(
        r"production", r"deployed", r"shipped", r"launched", r"serving", r"real users",
        r"live (system|traffic)", r"on-call", r"\bsla\b", r"latency", r"scaled? to",
        r"millions of", r"\bqps\b", r"requests per second", r"uptime", r"monitoring",
        r"incident", r"rollout", r"a/b", r"canary",
    ),
    "leadership": _bank(
        r"mentor", r"led (a |the )?team", r"team lead", r"tech lead", r"managed \d+",
        r"hired", r"grew the team", r"onboarded", r"drove (the )?(technical|architecture)",
        r"technical direction", r"code review", r"coached", r"leading a", r"led \d+",
        r"cross-functional", r"stakeholder",
    ),
    "cv_speech": _bank(
        r"computer vision", r"image (classification|segmentation|recognition|generation)",
        r"object detection", r"\byolo\b", r"opencv", r"speech (recognition|synthesis)",
        r"\basr\b", r"\btts\b", r"robotics", r"\bslam\b", r"autonomous (driving|vehicle)",
        r"\bgans?\b", r"diffusion model", r"video (analytics|processing)",
    ),
    "research_only": _bank(
        r"research lab", r"published (paper|research)", r"academic", r"postdoc",
        r"phd (research|thesis)", r"peer-reviewed", r"conference paper", r"\bsota\b benchmark",
    ),
    "scrappy_product": _bank(
        r"founding", r"early[- ]stage", r"startup", r"0 to 1", r"zero to one", r"mvp",
        r"end[- ]to[- ]end", r"full ownership", r"wore (many|multiple) hats", r"greenfield",
        r"from scratch", r"prototype", r"iterat",
    ),
}

# Management-drift detector: current title suggests no hands-on code.
MGMT_TITLE = re.compile(
    r"architect|head of|director|vp\b|vice president|engineering manager|"
    r"delivery manager|program manager|general manager"
)

SENIORITY_LADDER = [
    (re.compile(r"intern|trainee"), 0),
    (re.compile(r"junior|associate|graduate"), 1),
    (re.compile(r"principal|distinguished|fellow"), 5),
    (re.compile(r"staff|architect"), 4),
    (re.compile(r"head|director|vp|chief|president"), 5),
    (re.compile(r"senior|sr\.?|lead"), 3),
    (re.compile(r"manager"), 4),
]


def seniority_level(title: str) -> int:
    t = title.lower()
    for pat, lvl in SENIORITY_LADDER:
        if pat.search(t):
            return lvl
    return 2  # mid-level default
