---
title: German Labour Law RAG
emoji: ⚖️
colorFrom: gray
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: German labour-law RAG, graded including its failures
---

# German Labour Law RAG — the evaluation

Question answering over **82 sections** of five German labour-law statutes
(ArbZG, MiLoG, BUrlG, EntgFG, EStG § 3b). Ask in German or English; it answers
in English and cites the § it used.

This page is the project's **evaluation**: 25 hand-keyed questions, graded,
*failures included*. That is the part worth showing — a frontier model answers
labour-law questions unaided; what it does not do is tell you where it is wrong.

| metric | |
|---|---:|
| sufficient accuracy | 0.92 |
| citation recall | 0.86 |
| citation precision | 0.73 |
| verbatim figures | 1.00 |
| fabricated citations | **0** |

**All three failures are retrieval failures.** The generator cited nothing it
was not given and misquoted no figure across 25 answers; every lost mark traces
to a section that never reached the prompt. One of those failures (q16) is
fluent, correctly cited and confidently **wrong** — which is why the grades and
the retrieved German text are on screen together.

Live retrieval is not on this page: an arbitrary question needs the ~500 MB
embedding model, so it needs a Python process. There is deliberately **no
client-side search substitute** — a lexical JS index would be easy and would
contradict the project's own finding that BM25 scores 0.021 MRR on English
questions here. The full app runs locally in one command; see the page.

**Not legal advice.**
