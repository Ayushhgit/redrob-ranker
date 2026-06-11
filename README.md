# Redrob Ranker — Intelligent Candidate Discovery & Ranking

Competition entry for the **Redrob Intelligent Candidate Discovery & Ranking Challenge**:
rank the top 100 candidates from a 100,000-candidate pool for the *Senior AI Engineer —
Founding Team* JD, under hard constraints (ranking step ≤ 5 min wall-clock, ≤ 16 GB RAM,
CPU only, **no network / no hosted LLMs**).

## TL;DR — reproduce the submission

```bash
pip install -r requirements.txt

# Phase A — offline precompute (one-time, ~2.5 h on a laptop CPU; may exceed 5 min by design)
python precompute.py --candidates ./candidates.jsonl --artifacts ./artifacts --save-embeddings

# Phase B — the constrained ranking step (seconds with artifacts; THIS is the ≤5-min step)
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

`rank.py` is the single command that produces the submission CSV (submission spec §10.3).
With precomputed artifacts it completes in **seconds**; without them it falls back to live
feature extraction + on-CPU encoding, which is the path the sandbox uses for ≤100-candidate
samples (also well inside the budget).

```bash
# validate before uploading
python validate_submission.py submission.csv
```

## Why this architecture

The spec **forbids LLM calls, GPUs, and network during ranking**. So everything heavy or
LLM-assisted happens offline (Phase A), and the ranking step is pure NumPy over
memory-mapped artifacts:

```
PHASE A (offline, unconstrained)            PHASE B (rank.py, ≤5 min, CPU, no net)
─────────────────────────────────           ──────────────────────────────────────
S1 Job Understanding                        S4 Hybrid retrieval (RRF over 4 channels):
   → config/job_profile.json                   dense cosine · BM25 · verified-skill
S2 Candidate Understanding                     overlap · trajectory match → shortlist
   → features.f32.npy (47 features)         S5 Evidence-weighted rerank
S3 Embedding engine (bge-small-en-v1.5)        (negative-requirement penalties)
   → aspect_sims.f16.npy, bm25.f32.npy      S6 Recruiter simulation rubric
   → offsets.i64.npy (top-100 fact fetch)   S7 Weighted fusion → top-100 CSV
                                               + fact-grounded reasoning per row
```

### What makes it rank well (the traps, handled)

| Trap in the dataset | Counter-measure |
|---|---|
| **Keyword stuffers** (~68K unrelated titles with AI skill lists) | *Evidence-corroborated skill scoring*: a claimed skill counts only if backed by career-text mentions, assessment scores, or endorsement/duration consistency. Plus an explicit unrelated-title penalty (the JD: "a Marketing Manager is not a fit, no matter how perfect their skill list looks"). |
| **Plain-language Tier-5s** (real fits with zero buzzwords) | *Aspect-query embeddings* over career descriptions ("built and deployed a recommendation system serving real users…") — semantic recall without keyword dependence. Two chunks per candidate (profile + career story) so evidence isn't lost to encoder truncation. |
| **Honeypots** (~80 impossible profiles, tier-0 forced) | *Profile forensics*: 8 internal-consistency checks (claimed yoe vs career history, "expert" with 0 months used, duration vs date math, skill older than career, >2 concurrent jobs…). Score ≥ 1.0 → hard exclusion. |
| **Behavioral twins** (identical on paper, different availability) | *Recruiter simulation*: would-interview × would-succeed × would-stay × reachability (activity recency, response rate, notice period, location vs Pune/Noida, relocation, no visa sponsorship). |
| **JD "between the lines"** | The JD's *negative requirements* are first-class multiplicative penalties: consulting-only careers, title-chasers (≤20-month hops with title escalation), research-only, CV/speech-only without NLP/IR, LLM-wrapper-only newbies, management drift. |

## Repository layout

```
rank.py                     ← Phase B entry point (the ≤5-min step)
precompute.py               ← Phase A: features + embeddings + BM25 + offsets
config/job_profile.json     ← Stage-1 job requirement graph (frozen, human-reviewed)
src/redrob_ranker/
  features.py               ← Stage 2: 47 features (skill/career/behavioral intelligence)
  honeypot.py               ← profile forensics
  embeddings.py             ← Stage 3: bge-small encoder, aspect similarities
  bm25.py                   ← lexical channel (anchor BM25)
  retrieval.py              ← Stage 4: hybrid RRF shortlist
  scoring.py                ← Stage 5+7: subscores, penalties, fusion
  recruiter.py              ← Stage 6: recruiter simulation rubric
  explain.py                ← fact-grounded reasoning (anti-hallucination by construction)
  pipeline.py               ← orchestration (fast/artifact + live/fallback paths)
  vectorstore.py            ← ChromaDB integration (API path)
  llm_judge.py              ← OPTIONAL offline judge (never in the ranking path)
  eval/metrics.py           ← NDCG/MAP/MRR/P@K/composite (challenge formula)
  eval/pseudo_labels.py     ← rule-independent local ground truth
api/main.py                 ← FastAPI service
scripts/run_ablation.py     ← per-component contribution study
scripts/learn_weights.py    ← automatic weight learning when labels exist
tests/test_core.py          ← honeypot, anti-hallucination, submission invariants
```

## The FastAPI service

```bash
REDROB_CANDIDATES=./candidates.jsonl uvicorn api.main:app --port 8000
```

* `POST /rank` — upload a JSONL sample, get a ranked list (sandbox path)
* `GET /rank/top?k=100&explain=true` — full-pool top-K with structured explanations
* `GET /candidates/{id}/explanation` — strengths / concerns / matching & missing skills
* `GET /search?q=...` — free-text semantic search (ChromaDB over precomputed embeddings)
* `POST /judge` — optional LLM judge demo (requires `ANTHROPIC_API_KEY`; **not** used for the submission)

## Docker

```bash
docker build -t redrob-ranker .
# ranking with network disabled, exactly like Stage-3 reproduction:
docker run --network none -v "$PWD/data:/data" redrob-ranker
```

## Evaluation & ablation

No labels are released, so `eval/pseudo_labels.py` builds graded tiers from a
*deliberately different* signal combination (holistic recruiter checklist on raw records)
to avoid the ranker grading its own homework. Then:

```bash
python scripts/run_ablation.py --candidates ./candidates.jsonl --out docs/ablation.md
python scripts/learn_weights.py --candidates ./candidates.jsonl   # auto weight tuning
```

Ablation toggles each retrieval channel, the recruiter agent, the negative-requirement
penalties and the honeypot exclusion, reporting the official composite
(0.50·NDCG@10 + 0.30·NDCG@50 + 0.15·MAP + 0.05·P@10), honeypot leakage, and top-100 overlap.

## Compute footprint (measured)

| Step | Time | Memory |
|---|---|---|
| Phase A precompute (100K, laptop CPU) | ~2.5 h (one-time) | < 4 GB |
| **Phase B rank.py, artifacts present** | **seconds** | < 2 GB |
| Phase B fallback, 100-candidate sandbox sample | < 1 min incl. model load | < 2 GB |

## AI tools declaration

Claude (Claude Code) was used as a development assistant for code scaffolding and for
offline rubric calibration via `llm_judge.py`. All architecture decisions, trap analysis,
feature design and threshold tuning were engineering work iterated against the dataset.
No LLM is invoked anywhere in the submission ranking path.
