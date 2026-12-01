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

## Demo

Both front ends are built around the **eval**, not the answer box: all 25
graded questions with their marks, failures included and explained, and the
retrieved German text beside every answer.

**Hosted** — a static page, free to host, with no server anywhere:

```sh
py deploy/build_static.py        # -> deploy/static/index.html
py deploy/push_space.py --space <user>/<name>
```

Live retrieval still works on it, *in the visitor's browser*: the same
`intfloat/multilingual-e5-base` via transformers.js, scoring all 82 sections
locally, with the 0.25 MB index fetched as float32. It runs at **fp16, not
int8** — int8 halves the download and reorders near-tied sections (identical
top-5 only 1/7 vs fp16's 7/7), which would stop the box being the system these
numbers describe. Answer generation uses the visitor's own free Gemini key,
sent straight from their browser to Google. Details and the measurements:
[`deploy/DEPLOY.md`](deploy/DEPLOY.md).

**Local** — `app.py`, the Gradio version, if you'd rather not download a model
into a browser tab:

```sh
py -m pip install -r requirements.txt
py app.py                        # http://127.0.0.1:7860
```

Retrieval is free and offline either way, so it always runs. The 25 gallery
answers ship pre-computed, so the demo costs nothing to show and cannot be run
up by traffic.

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
| 5 | Answer with citations | ✅ run live on a free backend | `scripts/05_answer.py` |
| 6 | Evaluate | ✅ retrieval and answers both graded | `eval/` |

Steps 5 and 6b need a remote model; everything else — ingest, retrieval,
retrieval evaluation — is **free and offline**, with embeddings running locally
through `sentence-transformers` and `intfloat/multilingual-e5-base`.

For steps 5/6b, `--backend` picks who generates. `claude` uses the Anthropic
SDK; the rest speak the OpenAI-compatible protocol, which covers the
no-cost options:

| `--backend` | What it is | Cost |
|---|---|---|
| `claude` | Anthropic SDK (`ANTHROPIC_API_KEY`) | paid |
| `gemini` | Google AI Studio (`GEMINI_API_KEY`) | free tier, no card |
| `groq` | Groq, open-weights (`GROQ_API_KEY`) | free tier, no card |
| `openrouter` | Aggregator; `:free` model ids (`OPENROUTER_API_KEY`) | free ids |
| `local` | Ollama / llama.cpp on localhost | free, offline |

The whole 25-question eval is ~75k tokens, which fits inside every free tier
listed. Model ids churn, so none is hardcoded — ask the provider:

```sh
py scripts/05_answer.py --backend gemini --list-models
py scripts/05_answer.py --backend gemini --model <id> "..."
py eval/grade_answers.py --backend gemini --model <id>
```

Both backends share one prompt and one JSON schema, so step 6's grading cannot
tell them apart — which is what makes the runs comparable. One caveat: where a
model rejects server-enforced `json_schema`, step 5 retries in `json_object`
mode and says so on stderr. Valid JSON is then still guaranteed; conformance to
the schema is not, so it is checked client-side instead.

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
py eval/grade_answers.py                                      # Claude, paid
py eval/grade_answers.py --backend gemini --model <id>        # free tier
py eval/grade_answers.py --report                             # re-score, no calls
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

### Answer quality

All **25** questions, `gemini-2.5-flash`, `--mode semantic -k 5`:

| metric | | |
|---|---:|---|
| n | 25 | |
| sufficient accuracy | 0.92 | answerable 0.90, negative **1.00** |
| citation recall | 0.86 | |
| citation precision | 0.73 | the key allows `also_relevant` §§ |
| verbatim figures ok | 1.00 | no misquoted numbers |
| fabricated citations | **0** | nothing cited that was not retrieved |

The two numbers that matter most are the cheap ones to get wrong. **Zero
fabricated citations** and **1.00 on verbatim figures** mean the prompt's
"quote the statute, cite only what you were given" constraints held across 25
answers. **Negative accuracy 1.00** is 4 for 4: gym membership, the 2025
minimum-wage rate that lives in a *Rechtsverordnung*, notice periods (§ 622
BGB) and parental leave (BEEG/MuSchG) were all refused rather than improvised —
the job no cosine threshold could do (notes.md §6).

**Every one of the three failures is a retrieval failure.** q16 and q19 never
received their gold § at all (ArbZG § 18, § 10 — the derogation problem below);
q17 received BUrlG § 4 but not the § 5 that completes the answer. The
generator's own contribution to the error count is zero. That is the single
most useful thing the answer-side run established, and it says where the next
work goes: retrieval, not prompting.

Precision 0.73 is the weak spot, and it is over-citation rather than error: the
model tends to cite most of what it was handed (q12 cites 3 §§ at 0.33, q19
cites 4 at 0.25). Cheap to improve from the prompt side; nothing is *wrong* in
those answers, there is just padding around the operative §.

Re-score the saved run with no API calls:

```sh
py eval/grade_answers.py --report      # finds whichever model's run is on disk
```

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
  exemption is absent, so the answer available from that prompt is fluent,
  correctly cited, and **wrong**. No confidence score catches it: see
  `notes.md` §6 on why E5 cosines cannot be thresholded. Expansion
  (step 2b) fixes the bakery case and **cannot** fix the Chefarzt one:
  ArbZG § 18 is an *isolated node* — both of its § references point at other
  statutes, so there is no edge to walk. A *Nichtanwendung* provision never
  names the statute it disapplies. 16 of 82 sections are isolated this way.
- **…but "fails confidently" was only half right, and the live run is what
  showed it.** Both derogation traps were predicted to produce confident wrong
  answers. Only one did. On the **bakery** question (q19, gold ArbZG § 10) the
  model declined — `sufficient: false`, naming § 9 as the prohibition and
  saying the sections given do not establish a bakery exemption. On the
  **Chefarzt** question (q16, gold ArbZG § 18) it did exactly what was
  predicted: fluent, five citations, `sufficient: true`, and wrong — it ruled
  on rest periods under §§ 5/7 when § 18 exempts *Chefärzte* from the Act
  entirely. The difference is the shape of the hole. In the bakery case
  retrieval returns a **prohibition**, and a prohibition plus a question about
  an exception reads as incomplete, so the model notices. In the Chefarzt case
  retrieval returns a **rule that appears to apply**, and nothing in the
  prompt hints that it has been disapplied — so there is nothing to notice.
  Confident failure needs an absence the context cannot reveal, which is a
  sharper and narrower claim than the one above it.

## Known limitations

- **The questions are written in-house.** The hard tier narrows that bias but
  cannot remove it — the traps were chosen by the same person who built the
  system, so only imagined failure modes get tested. Real questions from real
  users are the one input that cannot be faked, and until they land every
  number here is an **upper bound**.
- **The answer-side numbers are one model, one run.** All 25 questions, but a
  single `gemini-2.5-flash` pass, so nothing separates "this system answers
  well" from "this model answers well". The `--backend` switch exists precisely
  to settle that and has not yet been used in anger. The Claude path
  (`ask_claude`) is still unexercised against the real API.
- **`invented-hard` is not a difficulty ordering, and the aggregate hides
  that.** Two of the twelve hard questions (q24, q25) are out-of-corpus
  negatives, which test the `sufficient` boolean rather than retrieval — and
  refusal is the system's strongest behaviour, so they score free. Three more
  (q21–q23) avoid statute vocabulary but still have a single topically
  findable §. The tier's real traps are the derogation and multi-section
  questions, and *all three* of the run's failures sit there. Adding
  questions to the tier can therefore move the headline numbers either way
  without the system having changed, which is the same saturation trap the
  easy tier fell into — see notes.md §11.
- **One grading disagreement is unresolved, and it may be the key's fault.**
  q17 is scored wrong on `sufficient`: the key says answerable, the model said
  no. But the model's reasoning is right — retrieval gave it BUrlG § 4 (full
  entitlement after six months) and not BUrlG § 5 (the twelfths rule that
  actually answers the question), and it said so by name. Refusing on an
  incomplete prompt is the behaviour the prompt asks for, so this is arguably a
  retrieval failure being charged to the generator. Deciding that means
  deciding whether `sufficient` is graded against the corpus or against the
  five sections retrieved — notes.md §11 assumed the corpus, and this is the
  first case where the two come apart.
- **A free backend is not a free lunch.** Small or non-English-first models are
  weaker at German, and the corpus is German statute where a misread *Absatz*
  is the whole failure mode. Grade the backend before trusting it: that is what
  `eval/grade_answers.py --backend ...` is for.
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
