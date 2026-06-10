# Implementation Plan — Redrob Intelligent Candidate Discovery & Ranking

## 0. The constraint that shapes everything

The submission spec (Section 3) requires the **ranking step** to run in:

| Constraint | Limit |
|---|---|
| Runtime | ≤ 5 min wall-clock |
| Memory | ≤ 16 GB |
| Compute | CPU only |
| Network | **OFF** — no hosted LLM calls |
| Disk | ≤ 5 GB intermediate state |

This means the popular "call an LLM judge per candidate" architecture is **disqualifying** at Stage 3.
Our solution splits into two phases:

- **Phase A — Precompute (offline, unconstrained):** parsing, feature extraction, sentence-transformer
  embeddings of all 100K candidates, BM25 statistics, job-requirement graph authoring (LLM-assisted,
  human-verified, frozen as JSON). Artifacts are committed / reproducible via `precompute.py`.
- **Phase B — Ranking (`rank.py`, ≤ 5 min, CPU, no network):** loads artifacts (NumPy memory-mapped),
  computes all scoring channels vectorized, emits the top-100 CSV with fact-grounded reasoning.
  If artifacts are missing (e.g. sandbox runs on a 100-candidate sample), it falls back to
  on-the-fly feature extraction + encoding — still well inside the budget for small samples.

An **optional LLM reranker / recruiter agent** exists in the FastAPI service for production demo
purposes. It is *never* in the submission path.

## 1. What the dataset actually is (analysis findings)

- 100,000 candidates, exactly. ~75% India.
- **~68K non-tech titles** (HR Manager, Accountant, Graphic Designer, Sales Executive, …) —
  this is the keyword-stuffer trap pool. The `sample_submission.csv` deliberately ranks these
  (e.g. "HR Manager with 9 AI core skills") as a warning.
- **~30K generic tech** (Software Engineer, Java Developer, Cloud Engineer, …).
- **~1K AI-titled** (ML Engineer 167, AI Research Engineer 153, Data Scientist 145,
  Senior Software Engineer (ML) 142, Junior ML Engineer 131, AI Specialist 130, …).
- The **`skills` array is intentionally unreliable**: e.g. CAND_0000001 is a backend/data
  engineer whose skills list claims TTS, GANs, Speech Recognition, Photoshop. Career-history
  `description` text is the trustworthy evidence source.
- **Honeypots (~80)** verified present via consistency scans:
  - `years_of_experience` vs. sum of career-history durations off by > 4 years (42 found)
  - "expert" proficiency with `duration_months = 0` (21 found)
  - plus date-math violations (duration vs start/end), skill duration > career duration.
- `last_active_date < signup_date` occurs on ~7.5K profiles → dataset noise, **not** a honeypot
  marker (too frequent). Used as a mild data-quality penalty only.

## 2. What the JD actually asks for (requirement graph)

Senior AI Engineer, founding team, Series A, Pune/Noida hybrid. Decoded:

**Hard positives** (must see *evidence*, not keywords):
- Production embeddings/retrieval/ranking systems shipped to real users
- Vector DB / hybrid search operational experience
- Strong Python; evaluation rigor (NDCG/MRR/A-B)
- 5–9 yrs (soft band), product-company experience

**Explicit negatives** (most competitors will not model these):
- Pure-research career, no production
- LangChain-era-only AI experience (<12 months, no pre-LLM ML)
- No production code in 18 months (architect/TL drift)
- Title-chasers (company hop every ~1.5 yrs with title escalation)
- Consulting-only careers (TCS/Infosys/Wipro/Accenture/Cognizant/Capgemini…)
- CV/speech/robotics-only without NLP/IR
- Keyword-stuffed skills with unrelated title — explicit trap per the JD's hackathon note

**Behavioral requirements** (JD: "down-weight appropriately"):
- Recently active, decent recruiter response rate, open to work
- Notice period ≤ 30 days preferred; ≤ 60 buyable
- In/relocatable to Pune/Noida (tier-1 India OK); no visa sponsorship → non-India down-weighted

## 3. Architecture (7 stages mapped to the constraint reality)

```
            PHASE A (offline)                      PHASE B (rank.py, ≤5min CPU)
┌──────────────────────────────────┐   ┌────────────────────────────────────────┐
│ S1 Job Understanding             │   │ S4 Hybrid Retrieval (vectorized)       │
│   → config/job_profile.json      │   │   dense cosine + BM25 + verified-skill │
│ S2 Candidate Understanding       │   │   graph overlap + trajectory match     │
│   → features.parquet             │   │ S5 Reranker: evidence-weighted scoring │
│ S3 Embedding Engine              │   │   (distilled judge, no LLM at runtime) │
│   → embeddings.f16.npy (BGE-sm)  │   │ S6 Recruiter Simulation rubric         │
│   + bm25_stats.npz + offsets.npy │   │   (interview/succeed/stay/accept)      │
└──────────────────────────────────┘   │ S7 Weighted fusion → top-100 + reasons │
                                       └────────────────────────────────────────┘
```

### Stage 1 — Job Understanding
`config/job_profile.json`: requirement graph with positive requirements (each with
evidence phrases for semantic matching + lexical anchors), negative requirements
(disqualifier detectors), behavioral expectations, location/notice policies, and weights.
Authored once with LLM assistance, human-reviewed, frozen. No runtime LLM.

### Stage 2 — Candidate Understanding
`features.py` extracts per candidate:
- **Skill intelligence:** explicit skills, *corroboration score* (skill mentioned in career
  text? assessment score exists? endorsements consistent with duration?), inferred/adjacent
  skills from career text regex banks.
- **Career intelligence:** total tenure, product-vs-services ratio, promotion velocity,
  avg tenure per company (title-chaser detector), seniority trajectory, hands-on recency,
  leadership/mentoring evidence.
- **Behavioral intelligence:** activity recency, responsiveness, availability composite
  from the 23 redrob_signals.
- **Forensics:** honeypot consistency score (8 checks).

### Stage 3 — Embedding Engine
`BAAI/bge-small-en-v1.5` (384-d, CPU-fast, strong MTEB retrieval scores). One **evidence
document** per candidate = headline + summary + career descriptions (titled). Multi-aspect
**query set** per requirement (e.g. "built and deployed a recommendation system serving
real users") — this catches **plain-language Tier-5s** that keyword systems miss.
Embeddings stored float16 (~74 MB for 100K×384). ChromaDB used in the API service;
raw NumPy used in the constrained ranking step (faster, smaller).

### Stage 4 — Hybrid Retrieval
Four channels, all vectorized over 100K rows in NumPy:
1. **Dense semantic:** max-pooled cosine vs. aspect queries.
2. **BM25:** lexical anchors from the JD (precomputed doc stats).
3. **Verified-skill graph overlap:** Jaccard-style overlap between JD skill graph and
   the candidate's *corroborated* skill set (uncorroborated skills count ~0 — kills stuffers).
4. **Trajectory match:** yoe band, product ratio, seniority slope vs. JD expectations.
Union of top candidates per channel → top ~500 shortlist.

### Stage 5 — Reranker (distilled judge)
Feature-complete scoring on the shortlist: all JD negative requirements applied as
multiplicative penalties, evidence-aspect subscores (technical fit, experience fit,
industry fit, leadership fit), risk factors. This is the offline-LLM-judge *distilled
into deterministic features* — the design was iterated against LLM-judged dev samples,
then frozen.

### Stage 6 — Recruiter Simulation
Rubric agent answering four questions with explicit subscores:
would-interview (fit), would-succeed (evidence depth), would-stay (tenure pattern,
title-chaser inverse, offer-acceptance), can-we-even-reach-them (activity, response
rate, notice, location). Produces Recruiter Confidence 0–1.

### Stage 7 — Final Ranking
Weighted fusion (defaults follow the challenge brief, configurable, learnable when
labels exist):
technical 0.25, experience 0.20, skill similarity 0.15, trajectory 0.10,
leadership 0.10, behavioral 0.10, recruiter confidence 0.10.
Honeypot score above threshold → hard exclusion. Score ties broken by candidate_id asc
(per spec). Reasoning strings generated **only from verbatim profile facts** (years,
titles, named corroborated skills, signal values, honest concerns), phrasing varied
deterministically — passes all six Stage-4 reasoning checks by construction.

## 4. Innovations (what competitors will miss)

1. **Evidence-corroborated skill scoring** — a skill counts only in proportion to
   corroboration (career-text mention, assessment score, endorsement/duration consistency).
   Directly neutralizes the keyword-stuffer trap pool (~68K profiles).
2. **Plain-language capability mining** — aspect-query embeddings over career *descriptions*
   ("built a recommendation system at a product company") recover Tier-5 candidates with
   zero AI buzzwords. Explicitly the failure mode the JD warns about.
3. **Profile forensics / honeypot layer** — 8 internal-consistency checks; impossible
   profiles are excluded, satisfying the < 10% honeypot Stage-3 gate by design.
4. **Negative-requirement graph** — the JD's "what we do NOT want" section modeled as
   first-class multiplicative penalties (consulting-only, title-chaser, research-only,
   CV/speech-only, LangChain-newbie).
5. **Recruiter simulation rubric** — hireability = fit × reachability × stayability,
   mirroring how an elite recruiter actually triages.
6. **Compute-constraint-native design** — entire ranking step is NumPy over memory-mapped
   artifacts; runs in seconds, not minutes, on the full 100K pool.

## 5. Evaluation without labels

- **Metrics module:** NDCG@K, MAP, MRR, P@K, R@K, Kendall/Spearman correlation.
- **Pseudo-ground-truth:** rule-independent LLM-judged relevance tiers on a stratified dev
  sample (offline, declared as AI tool use) + hand-checked seeds; used to tune channel
  weights and verify ranking sanity.
- **Ablation study:** drop each channel (semantic / BM25 / skill-graph / trajectory /
  recruiter / forensics) and report metric deltas + honeypot leakage rate.
- **Honeypot leakage** is itself a tracked metric (must be 0 in top 100).

## 6. Deliverables map

| Deliverable | Where |
|---|---|
| Repo structure, code | this repo |
| FastAPI service | `api/main.py` |
| ChromaDB integration | `src/redrob_ranker/vectorstore.py` (API path) |
| Embedding pipeline | `precompute.py`, `src/redrob_ranker/embeddings.py` |
| Retrieval + rerank | `src/redrob_ranker/retrieval.py`, `scoring.py` |
| Evaluation + ablation | `src/redrob_ranker/eval/` |
| Docker | `Dockerfile` |
| README + reproduce | `README.md` |
| Architecture diagram | `docs/ARCHITECTURE.md` (mermaid) |
| PPT deck content | `docs/PRESENTATION.md` |
| Submission CSV | `python rank.py --candidates … --out submission.csv` |
| Metadata | `submission_metadata.yaml` |
