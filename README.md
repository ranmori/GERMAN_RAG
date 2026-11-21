# German Labour Law RAG

Question answering over five German labour-law statutes. You ask in German or
English, it answers in English and cites the paragraph it used.

> **Q:** *Darf ich meinen Mitarbeiter 11 Stunden am Tag arbeiten lassen?*
>
> **A:** No — ArbZG § 3 caps the working day at 8 hours, extendable to 10 only
> if the six-month average stays at 8. (Reaching 11 needs a *Tarifvertrag*
> under § 7.)

A learning project, written to be read. [`notes.md`](notes.md) is the real
document: ~1,000 lines on what was built, **why each decision went the way it
did**, and the gotchas actually hit. This README is just the map.

## Why RAG rather than asking a model directly

1. **Citations.** It can point at the § it actually retrieved.
2. **Currency.** The corpus is re-downloadable; model weights are frozen.
3. **Refusal.** It can say "the indexed law does not cover this" — and is
   graded on whether it does.

## The corpus

| Law | Covers | Sections kept |
|---|---|---:|
| ArbZG | working time, breaks, rest, Sunday work | 26 |
| MiLoG | minimum wage | 23 |
| BUrlG | annual leave | 17 |
| EntgFG | sick pay, public-holiday pay | 15 |
| EStG | income tax — **only § 3b**, the night/Sunday premium exemption | 1 |
| **total** | | **82** |

Source: [gesetze-im-internet.de](https://www.gesetze-im-internet.de) XML. The
**German** text is indexed, because that is the legally current wording;
English is used only to understand it and to write tests.

## Pipeline

```
INGEST (offline, once per law change)
  gesetze-im-internet.de --[01]--> raw XML
                         --[02]--> chunks.jsonl   (one record per §)
                        --[02b]--> xrefs.json     (citation graph)
                         --[03]--> vector index

QUERY (per question)
  question --[04]--> top-5 §§ (+1 via xrefs) --[05]--> answer + "ArbZG § 3"
```

| # | Step | Status | Script |
|---|---|---|---|
| 1 | Download law XML | ✅ | `scripts/01_fetch.py` |
| 2 | Parse to one record per § | ✅ | `scripts/02_parse.py` |
| 2b | Build the § citation graph | ✅ | `scripts/02b_xref.py` |
| 3 | Embed + build index | ✅ | `scripts/03_embed.py` |
| 4 | Retrieve top-k (+ xref expansion) | ✅ | `scripts/04_search.py` |
| 5 | Answer with citations | 🟡 written, never run live | `scripts/05_answer.py` |
| 6 | Evaluate | 🟡 retrieval graded; answers blocked | `eval/` |

Steps 5 and 6b need an Anthropic API key. Everything else — ingest, retrieval,
retrieval evaluation — is **free and offline**: embeddings run locally through
`sentence-transformers` with `intfloat/multilingual-e5-base`.

## Running it

```sh
pip install requests lxml numpy sentence-transformers

py scripts/01_fetch.py                  # download the XML
py scripts/02_parse.py                  # -> data/chunks.jsonl
py scripts/02b_xref.py                  # -> data/xrefs.json (no model needed)
py scripts/03_embed.py                  # -> data/index/ (~500 MB model on first run)
py scripts/04_search.py "Wie lange Pause bei acht Stunden?"
py scripts/04_search.py --expand-xref 1 "..."   # + cross-referenced §§
py scripts/05_answer.py --dry-run "..." # show the prompt without spending anything
```

Everything under `data/` is downloaded or derived, so it is not in version
control; steps 1–3 rebuild it. On Windows, prefix with
`PYTHONUTF8=1 PYTHONIOENCODING=utf-8` — the corpus is full of umlauts.

## Evaluation

Retrieval and answering are graded separately, because retrieval grading is
free and answer grading costs a request per question. If the right § was never
retrieved, no prompt can recover it — so retrieval is graded first.

```sh
py eval/run_retrieval.py                # free, no key
py eval/run_retrieval.py --per-question # gold rank for every question
py eval/run_retrieval.py --expand-xref 0 --expand-xref 1   # both arms
py eval/test_grading.py                 # 10 unit tests, no key
py eval/test_xref.py                    # 29 graph checks, no key, no model
py eval/grade_answers.py                # needs a key
```

`eval/questions.jsonl` is a hand-built answer key: 25 questions, each with the
§ that must be retrieved, verified by reading the German text.

Best config (`data/index`, `--mode semantic`), 22 questions with gold:

| metric | easy tier | all 22 | all 22, `--expand-xref 1` |
|---|---:|---:|---:|
| hit@1 | 0.67 | 0.59 | 0.59 |
| recall | 1.00 | 0.91 | **0.955** |
| MRR | 0.833 | 0.709 | 0.717 |

The control for that last column is the point: plain **k=8 scores 0.91**, the
same as k=5. Three more similarity slots buy nothing; one slot spent on the
citation graph buys a question. See notes.md §12.

The two tiers matter. The first 13 questions scored **recall@5 = 1.00** — a
saturated metric measures nothing, and the cause was that questions written
in-house accidentally reuse the statute's own vocabulary. 12 harder questions
(`provenance: "invented-hard"`) deliberately avoid it, and they broke the
ceiling and found two real bugs.

### Findings worth the detour

- **Hybrid retrieval *hurts*.** Fusing BM25 into semantic search drops
  recall@5 from 0.91 to 0.55. BM25 alone scores 0.021 MRR on English
  questions: an English question shares almost no tokens with German statute
  text (`"vacation days"` vs `Urlaub`/`Werktage`), and German compounding
  finishes the job (`Ruhepausen` does not match `Pause`).
- **The cross-lingual penalty was mostly self-inflicted.** On the easy tier,
  German MRR 1.000 vs English 0.714 looked damning. Across all 22: 0.740 vs
  0.683. The German questions were paraphrases of the statute. The embedding
  model was never the bottleneck — question style was.
- **Cross-reference expansion works, and ranking it by cosine does not.**
  Letting the citation graph choose *membership* while similarity chose
  *order* reproduced the original failure exactly — the graph surfaced
  ArbZG § 10 and cosine then dropped it at 0.753 behind three less relevant
  sections. German statute marks the relationship in words (`abweichend von`
  = derogation, 24x; `entgegen` = penalty listing, 33x), so edge *kind* became
  the ordering signal and penalty edges were excluded. ArbZG § 22
  (*Bußgeldvorschriften*) cites nearly every section under `entgegen`, which
  made it a neighbour of everything.
- **Derogation sections are unreachable, and the system fails *confidently*.**
  ArbZG § 10 (*"Abweichend von § 9 dürfen Arbeitnehmer ... in Bäckereien ..."*)
  and § 18 (*"Dieses Gesetz ist nicht anzuwenden auf ..."*) never restate their
  own subject, so there is nothing topical to match — and the § they override
  is a near-perfect match that crowds them out. Asked whether a bakery may work
  Sunday morning, retrieval returns § 9 (Sunday work is prohibited) and the
  exemption is absent, so the honest answer from that prompt is fluent,
  correctly cited, and **wrong**. No confidence score catches it: see
  `notes.md` §6 on why E5 cosines cannot be thresholded. Expansion
  (step 2b) fixes the bakery case and **cannot** fix the Chefarzt one:
  ArbZG § 18 is an *isolated node* — both of its § references point at other
  statutes, so there is no edge to walk. A *Nichtanwendung* provision never
  names the statute it disapplies. 16 of 82 sections are isolated this way.

## Known limitations

- **The questions are written in-house.** The hard tier narrows that bias but
  cannot remove it — the traps were chosen by the same person who built the
  system, so only imagined failure modes get tested. Real questions from real
  users are the one input that cannot be faked, and until they land every
  number here is an **upper bound**.
- **Step 5 has never been run against the API.** Prompt assembly is verified
  via `--dry-run`; the request itself is unexercised.
- **Cross-reference expansion is off by default.** It is a real mechanism with
  an unmeasured effect size: the gain is one question out of 22, and the
  mechanism was built after looking at the two failures it addresses, so it is
  fitted to them in exactly the way notes.md §9 warns about. Pass
  `--expand-xref 1` to turn it on.
- Five statutes only. Notice periods (§ 622 BGB), dismissal protection
  (KSchG), parental leave (BEEG) and maternity protection (MuSchG) are **not**
  indexed — the eval includes negative cases that check the system admits this
  rather than improvising.
- Not legal advice.
