# Architecture

## System overview

```mermaid
flowchart TB
    subgraph PhaseA["PHASE A — Offline precompute (unconstrained)"]
        JD[Job Description] --> S1[Stage 1: Job Understanding<br/>LLM-assisted, human-frozen]
        S1 --> JPG[job_profile.json<br/>requirement graph:<br/>aspects · anchors · negatives · policies]
        POOL[(candidates.jsonl<br/>100K records)] --> S2[Stage 2: Candidate Understanding<br/>47 features/candidate]
        POOL --> S3[Stage 3: Embedding Engine<br/>bge-small-en-v1.5, 2 chunks/candidate]
        JPG --> S3
        S2 --> ART[(Artifacts<br/>features.f32 · aspect_sims.f16<br/>bm25.f32 · offsets.i64 · ids)]
        S3 --> ART
        POOL --> HP[Profile Forensics<br/>8 consistency checks] --> S2
    end

    subgraph PhaseB["PHASE B — rank.py (≤5 min · CPU · no network)"]
        ART --> S4[Stage 4: Hybrid Retrieval<br/>RRF: dense · BM25 · verified skills · trajectory]
        S4 --> S5[Stage 5: Evidence-weighted Rerank<br/>negative-requirement penalties]
        S5 --> S6[Stage 6: Recruiter Simulation<br/>interview · succeed · stay · reachable]
        S6 --> S7[Stage 7: Weighted Fusion<br/>7 subscores → final score]
        S7 --> OUT[submission.csv<br/>top-100 + fact-grounded reasoning]
    end

    subgraph API["FastAPI service (production demo)"]
        ART --> CHROMA[(ChromaDB)]
        CHROMA --> EP["/search /rank /explanation"]
        LLM[LLM judge<br/>optional, async] -.-> EP
    end
```

## Scoring data flow

```mermaid
flowchart LR
    F[Feature matrix N×47] --> T[technical_fit 25%]
    S[Aspect sims N×6] --> T
    B[BM25 N] --> T
    F --> E[experience_fit 20%]
    F --> K[skill_similarity 15%]
    F --> C[career_trajectory 10%]
    F --> L[leadership 10%]
    S --> L
    F --> BH[behavioral 10%]
    T --> R[recruiter_confidence 10%]
    E --> R
    F --> R
    T & E & K & C & L & BH & R --> W[weighted sum]
    F --> NEG[negative multipliers<br/>consulting-only ×0.55 · title-chaser ×0.65<br/>research-only ×0.4 · CV-only ×0.5<br/>LLM-newbie ×0.55 · mgmt-drift ×0.5<br/>unrelated title ×0.25 · stuffer ×1−0.5·idx]
    W --> MUL[×]
    NEG --> MUL
    F --> HPX{honeypot ≥ 1.0?}
    HPX -- yes --> EXCL[excluded]
    HPX -- no --> MUL
    MUL --> FINAL[final score → rank 1..100]
```

## Design decisions & trade-offs

1. **No LLM at rank time.** Required by spec. The LLM judge was used *offline* to
   sanity-check the deterministic rubric on stratified samples; the rubric is the
   distilled, reproducible artifact.

2. **NumPy over ChromaDB in the hot path.** Scoring 100K candidates is a handful of
   matrix ops (<1 s). A vector DB adds I/O and dependency weight for zero benefit when
   the query set is fixed. ChromaDB serves the API where ad-hoc queries exist.

3. **Two-chunk embedding.** bge-small truncates at 512 tokens; one concatenated document
   loses older career evidence. Profile chunk + career chunk with max-pooled aspect
   similarity recovers plain-language evidence at 2× encode cost (offline anyway).

4. **RRF for channel fusion.** Rank-based fusion needs no cross-channel calibration and
   is robust to score distribution drift between pools (full 100K vs sandbox samples).

5. **Multiplicative penalties, additive fit.** Fit dimensions trade off against each
   other (additive), but disqualifiers are conditions, not trade-offs — a consulting-only
   career doesn't become acceptable because the BM25 score is high (multiplicative).

6. **Byte-offset record fetch.** The ranking step never re-parses 487 MB of JSON; it
   seeks directly to the 100 winning records for reasoning facts. This is what makes
   the artifact path run in seconds.

7. **Honeypot exclusion, not down-weighting.** Tier-0 forced in ground truth + a >10%
   leakage disqualification rule means the expected value of including a suspected
   honeypot is sharply negative. Threshold tuned so single strong impossibilities
   exclude, accumulated weak noise does not.
