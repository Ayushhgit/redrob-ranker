# Presentation Deck — Redrob Ranker
*(PDF-ready: each `##` is one slide; speaker notes in italics.)*

---

## Slide 1 — Title
**Redrob Ranker: Evidence over Keywords**
Intelligent Candidate Discovery & Ranking Challenge
Team: <team name> · June 2026

*One sentence: we rank the 100K pool the way an elite recruiter reads profiles —
trusting evidence, distrusting claims, and checking whether the candidate can actually
be hired.*

---

## Slide 2 — The problem is adversarial, not semantic
- 100,000 candidates → top 100 for a Senior AI Engineer (founding team) JD
- ~68K profiles have **unrelated titles with stuffed AI skill lists** (deliberate trap)
- Real fits include **plain-language Tier-5s**: zero buzzwords, real systems shipped
- ~80 **honeypots**: subtly impossible profiles, tier-0 forced; >10% leakage = DQ
- Constraint: ranking in **≤5 min, CPU only, no network, no LLM calls**

*The naive embedding-similarity solution fails all three traps simultaneously.*

---

## Slide 3 — Architecture: heavy offline, instant online
**Phase A (unconstrained):** job requirement graph · 47 features/candidate ·
bge-small embeddings (2 chunks/candidate) · BM25 stats · byte offsets
**Phase B (`rank.py`, seconds):** hybrid RRF retrieval → evidence-weighted rerank →
recruiter simulation → weighted fusion → top-100 + reasoning

*Show the mermaid diagram from ARCHITECTURE.md. Key line: the 5-minute step is pure
NumPy over memory-mapped arrays; only the 100 winners are re-read from disk.*

---

## Slide 4 — Innovation 1: Evidence-corroborated skills
A skill claim earns weight only if independently corroborated:
- mentioned in career-history descriptions (+0.6)
- Redrob skill assessment score (+0.4 × score)
- endorsement/duration consistency (+0.2)

→ An HR Manager claiming "Fine-tuning LLMs, FAISS, NLP" scores ≈ 0.
→ Stuffer index (uncorroborated/claimed) becomes a direct penalty.

*This is the single highest-impact component in our ablation.*

---

## Slide 5 — Innovation 2: Plain-language capability mining
JD requirements rewritten as **aspect queries**, e.g.
> "built and deployed a recommendation system serving real users in production"

Max-cosine over two chunks per candidate (profile + career story) — catches the
data engineer who "built the matching engine for a food-delivery app" and never
typed the word "RAG".

*This is what the JD's final note explicitly asks for: the gap between what the JD
says and what it means.*

---

## Slide 6 — Innovation 3: Profile forensics (honeypots)
8 internal-consistency checks, weighted; score ≥ 1.0 → excluded:
- claimed years vs career-history sum (>4 yr gap)
- "expert" proficiency with 0 months used / mass-expert patterns
- stated duration contradicts its own start/end dates
- skill used longer than the entire career
- >2 concurrent "current" jobs

Verified against the pool: 42 + 21 strong hits ≈ the advertised ~80.
**Honeypot leakage in our top 100: 0.**

---

## Slide 7 — Innovation 4: The JD's negatives as first-class signals
Most systems model what the JD wants. We also model what it **rejects** —
as multiplicative penalties, because disqualifiers aren't trade-offs:
consulting-only ×0.55 · title-chaser ×0.65 · research-only ×0.40 ·
CV/speech-only ×0.50 · LLM-wrapper newbie ×0.55 · mgmt drift ×0.50 ·
unrelated title ×0.25

*Each maps to a literal sentence in the JD's "things we explicitly do NOT want".*

---

## Slide 8 — Innovation 5: Recruiter simulation
Four questions an elite recruiter actually asks, as a deterministic rubric:
1. Would I interview them? (evidence-based fit)
2. Would they succeed? (production depth, product-company time, 0→1 mode)
3. Would they stay 3+ years? (tenure pattern, offer history)
4. **Can I even reach them?** (activity, response rate, notice, Pune/Noida geography)

Reachability gates the blend — the perfect-on-paper ghost gets down-weighted,
exactly as the JD instructs.

---

## Slide 9 — Explainability that survives manual review
Per-candidate reasoning is **generated from verbatim profile facts only**:
title, years, corroborated skill names, signal values, honest concerns.
- skills cited ⇐ present in profile AND corroborated (no hallucination, by construction)
- concern always surfaced ("120-day notice", "based in Canada, no visa sponsorship")
- tone scales with rank (strong/mid/hedged), phrasing varies per candidate

*Maps 1:1 to the six Stage-4 reasoning checks.*

---

## Slide 10 — Evaluation without a leaderboard
- Official composite implemented: 0.50·NDCG@10 + 0.30·NDCG@50 + 0.15·MAP + 0.05·P@10
- **Pseudo-ground-truth** from a deliberately different rubric (no self-grading)
- Ablation: each channel/component toggled → composite Δ, honeypot leakage, overlap
- Weight learning: coordinate ascent on the simplex when labels exist

*Show ablation table from docs/ablation.md.*

---

## Slide 11 — Compute & reproducibility
| | Budget | Ours |
|---|---|---|
| Ranking runtime | 300 s | **seconds** (artifacts) |
| Memory | 16 GB | < 2 GB |
| Network | none | none (encoder baked into Docker image) |

One command: `python rank.py --candidates candidates.jsonl --out submission.csv`
Docker: `docker run --network none …` · sandbox runs the same code on 100-candidate samples

---

## Slide 12 — Results & honest limitations
- Top-100: AI-titled core + recovered plain-language fits; 0 honeypots; 0 keyword stuffers
- Limitations: pseudo-labels share primitive extractors with the ranker (mitigated, not
  eliminated); regex evidence banks are English-only; weights hand-initialized from the
  challenge brief
- Production path: the same pipeline with the LLM judge async on the shortlist,
  online recruiter-feedback loops replacing pseudo-labels

*End on the JD's own words: "we'd rather see 10 great matches than 1000 maybes."*
