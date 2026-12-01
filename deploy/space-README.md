---
title: German Labour Law RAG
emoji: ⚖️
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
python_version: "3.12"
pinned: false
license: mit
short_description: RAG over five German labour-law statutes, with its own eval
---

# German Labour Law RAG

Question answering over **82 sections** of five German labour-law statutes
(ArbZG, MiLoG, BUrlG, EntgFG, EStG § 3b). Ask in German or English; it answers
in English and cites the § it used.

A learning project, written to be read. This Space exists to show the
**evaluation** — 25 hand-keyed questions, graded, failures included.

| metric | |
|---|---:|
| sufficient accuracy | 0.92 |
| citation recall | 0.86 |
| citation precision | 0.73 |
| verbatim figures ok | 1.00 |
| fabricated citations | **0** |

All three failures are retrieval failures: the generator cited nothing it was
not given and misquoted no figure across 25 answers. One of those failures is
fluent, correctly cited and **confidently wrong** — which is why the grades are
on screen.

Retrieval runs free and offline, so the "Ask it yourself" tab always works.
Generating an answer for a *novel* question costs a request and uses your own
[Google AI Studio](https://aistudio.google.com/apikey) key (free, no card);
nothing is stored.

**Not legal advice.**
