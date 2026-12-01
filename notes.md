# Notes — German Labour Law RAG

My running notebook for this project. Written so I can pick it up cold after a
week away: what we're building, *why* each decision went the way it did, and
the gotchas we actually hit (not the ones tutorials warn about).

---

## 1. What is this thing?

A question-answering system over German labour law. You ask, in German or
English, *"Darf ich meinen Mitarbeiter 11 Stunden am Tag arbeiten lassen?"*
and it answers in English, citing the paragraph: *"No — ArbZG § 3 caps the
working day at 8 hours, extendable to 10 only if the 6-month average stays
at 8."*

It's a **RAG** system: Retrieval-Augmented Generation. Three parts, and it's
worth keeping them separate in your head because they fail differently:

```
       INGEST (offline, run once per law change)
  ┌──────────────────────────────────────────────────┐
  │  gesetze-im-internet.de                          │
  │        ↓  download XML            [step 1]       │
  │  raw law files                                   │
  │        ↓  parse to one record per §  [step 2]    │
  │  chunks.jsonl                                    │
  │        ↓  turn each § into a vector  [step 3]    │
  │  vector index on disk                            │
  └──────────────────────────────────────────────────┘

       QUERY (online, runs per question)
  ┌──────────────────────────────────────────────────┐
  │  "Darf ich ... 11 Stunden ...?"                  │
  │        ↓  find the 5 closest §      [step 4]     │
  │  ArbZG § 3, § 7, § 21a ...                       │
  │        ↓  Claude reads them, answers [step 5]    │
  │  English answer + "ArbZG § 3"                    │
  └──────────────────────────────────────────────────┘
```

### Why RAG instead of just asking Claude directly?

Three reasons, in order of how much they matter here:

1. **Citations.** We can point at the § we actually retrieved. A model
   answering from memory will produce a § number that *looks* right and
   sometimes isn't — and in legal work a confidently wrong citation is worse
   than "I don't know."
2. **Currency.** When MiLoG raises the minimum wage, we re-run step 1 and
   we're current. Nothing is retrained.
3. **Auditability.** When an answer is wrong we can see *which* part broke:
   did retrieval fetch the wrong §, or did it fetch the right § and the model
   misread it? Those have completely different fixes. One prompt-only system
   gives you nowhere to look.

---

## 2. Where we are

| # | Step | Status | Script |
|---|------|--------|--------|
| 1 | Download law XML | ✅ done | `scripts/01_fetch.py` |
| 2 | Parse to one record per § | ✅ done | `scripts/02_parse.py` |
| 3 | Embed + build index | ✅ done | `scripts/03_embed.py` |
| 4 | Retrieve top-k for a question | ✅ done | `scripts/04_search.py` |
| 5 | Answer in English, cite § | ✅ run live (gemini, free tier) | `scripts/05_answer.py` |
| 6 | Evaluate on real questions | ✅ both graded; questions in-house | `eval/` |

**Step 5 ran live on 2026-11-29.** The block was never really "no credentials",
it was "no *Anthropic* credentials" — so step 5 grew a second backend speaking
the OpenAI-compatible protocol, and `--backend gemini` answers on a free tier
with no card. Same prompt, same SCHEMA, so the two are comparable by
construction. See §7 and the PRESETS table in the script.

Step 6 is no longer blocked. Retrieval grading was always free and is done
(§11). **Answer grading now has real numbers on all 25 questions:** sufficient
accuracy 0.92 (answerable 0.90, negatives 4/4), citation recall 0.86,
precision 0.73, verbatim figures 1.00, **0 fabricated citations**.

**The headline result: all three failures are retrieval failures.** q16 and
q19 never received their gold § (ArbZG § 18, § 10 — §6's derogation problem);
q17 got BUrlG § 4 but not the § 5 that completes it. The generator contributed
zero errors of its own. Step 5 was the step I was most worried about and it is
not where the remaining loss is — §12's territory is.

Four things that only the live run could show:

1. **The anti-fabrication constraints held.** Zero invented citations and zero
   misquoted figures across 20 answers. That was the single biggest risk in
   §7's design and it is now measured rather than hoped for.
2. **"Fails confidently" was half right.** q16 (Chefarzt, ArbZG § 18) failed
   exactly as predicted — fluent, cited, wrong. q19 (bakery, ArbZG § 10)
   *refused* instead. The difference: a retrieved **prohibition** plus a
   question about an exception looks incomplete, so the model balks; a
   retrieved rule that merely *appears to apply* gives it nothing to balk at.
   Confident failure needs an absence the context cannot reveal. Sharper claim
   than §6's, and narrower.
3. **The `sufficient` metric has an ambiguity the harness never had to face.**
   q17 is marked wrong, but the model correctly identified that BUrlG § 5 was
   missing from its five sections. Graded against the corpus it failed; graded
   against the prompt it was right. §11 assumed the corpus without noticing
   there was a choice.
4. **`invented-hard` is not a difficulty ordering.** I expected q21–q25 to
   pull the numbers down, being hard-tier. They went *up* (0.90 → 0.92,
   recall 0.84 → 0.86). Two of them (q24 notice periods, q25 parental leave)
   are out-of-corpus negatives, so they test the `sufficient` boolean rather
   than retrieval, and refusal is this system's strongest behaviour — free
   marks. The other three avoid statute vocabulary but still have one
   topically findable §. So the tier mixes three different kinds of hard:
   *vocabulary-hard* (findable, just not phrased like the statute),
   *out-of-corpus* (easy, if refusal works), and *structurally hard*
   (derogations and multi-section answers — where every actual failure is).
   Only the third kind is hard for the reason the tier was built. Which means
   the aggregate can move either way as questions are added, with nothing
   about the system having changed: the same saturation trap as the easy tier,
   wearing different clothes. **Report the three kinds separately, or the
   metric drifts.**

The eval set is now **25 questions in two tiers**: the original 13, and 12
*hard* ones written to avoid the statute's own vocabulary. That split was
forced on us — the first 13 scored **recall@5 = 1.00**, which measures nothing:
a saturated metric cannot tell you whether a change helped. The hard tier
breaks the ceiling (recall **0.80**) and found two reproducible retrieval
failures (§11). All 25 are still **in-house**, which §9 warned is the one
thing that can't be faked, so these remain an upper bound and the harness
prints that warning on every run.

**Decision made:** embeddings run **locally** via `sentence-transformers`
(free, offline, no API key, re-runnable while learning). Tradeoff: a ~500 MB
model download and slightly weaker retrieval than the best paid embedding
APIs. Worth it for learning; revisit if retrieval quality disappoints at
step 6.

---

## 3. Step 1 — getting the law text

**Run it:** `py scripts/01_fetch.py`

### What it does
Downloads five laws as XML from `gesetze-im-internet.de` (the Federal
Ministry of Justice's official site) into `data/raw/<slug>/`.

| Law | Covers | Sections | We keep |
|-----|--------|----------|---------|
| ArbZG | working time, breaks, rest, Sunday work | 27 | all |
| MiLoG | minimum wage | 24 | all |
| BUrlG | annual leave | 17 | all |
| EntgFG | sick pay, public-holiday pay | 15 | all |
| EStG | income tax (huge) | 239 | **only § 3b** |

Every law has the same URL shape: `/arbzg/` is the human page,
`/arbzg/xml.zip` is the machine-readable XML.

### Why XML and not scraping the HTML
This is the single highest-leverage decision in the project. The XML looks
like this:

```xml
<norm>
  <metadaten>
    <jurabk>ArbZG</jurabk>              <!-- which law -->
    <enbez>§ 3</enbez>                   <!-- the § number → OUR CITATION -->
    <titel>Arbeitszeit der Arbeitnehmer</titel>
  </metadaten>
  <textdaten><text><Content>
    <P>Die werktägliche Arbeitszeit ... darf acht Stunden nicht …</P>
  </Content></text></textdaten>
</norm>
```

**One `<norm>` = one §.** The section boundaries and the § numbers are handed
to us as data. If we scraped the HTML we'd be inferring "this `<div>` starts a
new section" from styling — and every such inference is a future wrong
citation. Always look for the structured feed before writing a scraper.

### Why EStG is special
EStG is the entire income tax act — 301 KB, 239 sections, about 97% of which
is corporate depreciation rules and has nothing to do with HR. We want exactly
one section: **§ 3b**, which makes night/Sunday/holiday premiums tax-free. If
we indexed all 239, the retriever would have 238 plausible-looking tax
sections to confuse itself with. **Indexing less can make retrieval better.**

### Gotcha: encoding
German text showed up as `gew�hrleisten` in the terminal. It *looked* like
corrupted data. It wasn't — the file bytes are `\xc3\xa4`, perfectly valid
UTF-8 for `ä`. The Windows console just can't print it in its default
codepage.

**Fix:** prefix commands with `PYTHONUTF8=1 PYTHONIOENCODING=utf-8`, or set
them once in your shell profile.

**Lesson:** before debugging "corrupt" text, check whether it's merely being
*displayed* wrong. Look at the raw bytes. With German/umlaut data this will
bite more than once.

---

## 4. Step 2 — parsing to chunks

**Run it:** `py scripts/02_parse.py` → writes `data/chunks.jsonl`

### Output: 82 chunks
One JSON object per line (JSONL — one record per line, so you can `head` it,
diff it, and stream it without loading the whole file):

```json
{
  "id": "ArbZG_3",
  "law": "ArbZG",
  "law_title": "Arbeitszeitgesetz",
  "section": "§ 3",
  "title": "Arbeitszeit der Arbeitnehmer",
  "text": "Die werktägliche Arbeitszeit der Arbeitnehmer darf acht …",
  "source_url": "https://www.gesetze-im-internet.de/arbzg/"
}
```

| Law | Kept | Skipped |
|-----|------|---------|
| ArbZG | 26 | 1 (repealed) |
| BUrlG | 17 | 0 |
| EntgFG | 15 | 0 |
| EStG | 1 | 238 (not § 3b) |
| MiLoG | 23 | 1 (repealed) |
| **total** | **82** | |

### Why chunk at the § and not at, say, every 500 characters
The standard RAG tutorial says "split your text into 500-token chunks with
50-token overlap." **Don't do that here.** The § is the *citation* unit — it's
what the answer has to name. Chunking on character count would:

- split one rule across two chunks, so retrieval returns half a rule;
- merge the end of § 4 with the start of § 5, so the model can't tell which §
  a sentence came from.

Chunk on whatever unit your *answer* needs to cite. For law, that's the §. The
arbitrary-length advice exists for unstructured prose, where there's no better
boundary available. We have a better boundary, for free.

### The structure that had to survive parsing
German law cites down to **`§ 7 Abs. 1 Nr. 3`** — section, Absatz, Nummer. In
the XML these are encoded three *different* ways:

| Level | German | In the XML |
|-------|--------|-----------|
| § 7 | Paragraf | `<enbez>§ 7</enbez>` |
| Abs. 1 | Absatz | plain text `(1)` at the start of each `<P>` |
| Nr. 3 | Nummer | `<DT>3.</DT>` marker + `<DD>` holding the text |
| lit. a | Buchstabe | a nested `<DL>` inside the `<DD>` |

So the parser renders markers inline and indents by nesting depth:

```
(1) In einem Tarifvertrag … kann zugelassen werden,
    1. abweichend von § 3
        a) die Arbeitszeit über zehn Stunden werktäglich zu verlängern, …
        b) einen anderen Ausgleichszeitraum festzulegen,
        c) (weggefallen)
    2. abweichend von § 4 Satz 2 …
```

If we'd flattened that, the model could still find the right rule but could
not tell you *which Nummer* it's in — and "ArbZG § 7" alone is a much weaker
answer than "ArbZG § 7 Abs. 1 Nr. 3".

### Two real bugs we hit here

**1. Mixed content and `.tail`.** In XML, text can live in two places:

```xml
<LA>abweichend von <DL>…</DL> gilt Folgendes</LA>
      ↑ element.text          ↑ this is DL.tail, NOT LA.text
```

Text sitting *after* a closing tag is that child's `.tail`. If you only
collect `.text`, words vanish **silently** — no error, just quietly missing
legal text. The `flatten()` function collects both. This is the classic
XML-parsing bug and it's nasty precisely because nothing crashes.

**2. Indentation is content, not formatting.** My first `tidy()` collapsed all
whitespace, including leading spaces. That flattened `a)` to the same indent as
`1.`, destroying the hierarchy — exactly the thing we'd just worked to
preserve. Fixed by collapsing spaces *per line*, keeping each line's leading
whitespace. Worth remembering: "normalise whitespace" is not always safe.

### Known issue, deliberately deferred
`MiLoG § 17` is 7,030 chars — the longest chunk. Most are far shorter. Very
long chunks can hurt retrieval (the distinctive bit gets diluted by
boilerplate). **Not splitting it yet** — I want to see at step 6 whether it
actually causes a miss before adding complexity. Premature optimisation is
real; measure first.

---

## 5. Step 3 — embedding and the index

**Run it:** `PYTHONUTF8=1 py scripts/03_embed.py` -> writes `data/index/`

Needs `sentence-transformers` (pulls in torch; ~2.5 GB installed). The model
itself downloads on first run into the HuggingFace cache, not into this repo.

### What it does
Turns each of the 82 chunks into a 768-number vector and saves the matrix plus
its metadata. Embedding positions text so that *distance is meaning*: "wie
lange Pause" lands near a § saying "Ruhepausen" with no word in common. German
makes that essential rather than nice -- compounds like
"Arbeitszeitverlaengerung" mean keyword matching misses constantly.

| File | Holds |
|------|-------|
| `data/index/vectors.npy` | 82 x 768 float32, L2-normalised (0.25 MB) |
| `data/index/meta.json` | model, fields, prefixes, chunk ids in row order, digest |

### Model: `intfloat/multilingual-e5-base`
Multilingual matters twice over: the corpus is German, and questions may be
English. E5 handles that cross-lingual case well. `multilingual-e5-small`
(384-dim, ~470 MB) is the lighter option via `--model` if the ~1 GB download
is annoying; revisit at step 6, where it can be measured instead of guessed.

### Gotcha: E5 needs prefixes, and silently degrades without them
E5 was trained with `"passage: "` on documents and `"query: "` on questions.
Omit them and retrieval gets *quietly worse* -- no error, no crash, just a
permanently weaker system with nothing to debug. Same shape of bug as the
`.tail` one in step 2: the failure is silence.

So the prefixes are recorded in `meta.json`, and **step 4 must read them from
there** rather than hardcode its own. One definition, used by both writer and
reader -- the same lesson as `store.repo_key()` in the diff-quiz build.

### Why no FAISS
82 x 768 floats is 250 KB. Brute-force cosine over it is well under a
millisecond: `vectors @ query`, one matrix multiply. An approximate-
nearest-neighbour index would add a dependency *and* an approximation to save
nothing measurable. Vectors are normalised at encode time, which is what makes
dot product and cosine the same thing here.

Reach for FAISS at perhaps 100k+ chunks. Not at 82.

### The open question from step 2, now measurable
notes.md asked: embed just `text`, or `law + section + title + text`? Rather
than decide by intuition, `--fields` builds either, into separate directories:

```sh
py scripts/03_embed.py                 # 'full'  -> data/index/
py scripts/03_embed.py --fields text   # 'text'  -> data/index-text/
```

Both are built. `meta.json` records which is which, so step 6 can never
silently compare two indexes that differ in some *other* way. First hint, from
the nearest neighbours of ArbZG § 3 (`Arbeitszeit der Arbeitnehmer`):

| rank | `full` | `text` |
|------|--------|--------|
| 1 | ArbZG § 4 Ruhepausen (0.943) | ArbZG § 4 Ruhepausen (0.936) |
| 2 | ArbZG § 5 Ruhezeit (0.920) | **BUrlG § 3 Dauer des Urlaubs** (0.920) |
| 3 | BUrlG § 3 Dauer des Urlaubs (0.920) | ArbZG § 5 Ruhezeit (0.897) |

`full` keeps the two working-time neighbours above the annual-leave one;
`text` lets leave cut in. Suggestive, not evidence -- it is one probe, and the
margin is 0.000. Decide at step 6 with real questions.

### Gotcha: E5 cosine scores live in a narrow high band
Note those numbers. 0.943 for a close match and 0.897 for an unrelated law is
a **0.046 spread**. E5 scores are compressed near the top of the range, so:

- an absolute threshold like "reject below 0.8" would reject nothing;
- 0.92 does *not* mean "92% relevant";
- only the **ranking** is meaningful, not the gaps between scores.

This is the trap to avoid at step 4: no `if score < X` cutoff on raw cosine.
If "I don't know" is needed, it has to come from the *margin* between top
hits, or from the answering model judging the retrieved text in step 5 -- not
from a hand-picked number.

### Two self-checks on the way out
A broken index still looks plausible, so the script prints:

1. **Vector norms**, which must read `1.0000`. Anything else means
   normalisation didn't happen, and every cosine score afterwards is wrong
   while still looking like a number.
2. **The nearest neighbours of ArbZG § 3**, which must be other working-time
   sections. If that looks random, the space is broken -- stop there rather
   than build step 4 on top of it.

`meta.json` also stores `chunks_digest`, a hash of `chunks.jsonl`. Re-parsing
the laws changes it, so step 4 can warn that the index is stale instead of
citing text that no longer exists.

---

## 6. Step 4 — retrieval

**Run it:**

```sh
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 py scripts/04_search.py "wie lange Pause bei 8 Stunden?"
py scripts/04_search.py --mode bm25 "Mindestlohn Höhe"       # no torch needed
py scripts/04_search.py --index data/index-text "Urlaub"     # the other index
py scripts/04_search.py                                      # REPL
py scripts/04_search.py --json "..."                         # for step 5 / eval
```

### What it does
Embeds the question, computes `vectors @ q`, prints the top-k §. That is the
entire search: one matrix multiply over an 82 x 768 matrix, sub-millisecond.
The model load (~10 s) dominates, which is why there is a REPL — it pays that
once instead of per question.

It deliberately **answers nothing**. Retrieval and generation stay separate so
that a bad answer is diagnosable: if the right § is not in this list, no
prompt in step 5 can rescue it, and the fix belongs here.

### Reading the config from the index, not from this script
`04_search.py` takes the **model name**, the **query prefix** and the **row
order** from `meta.json`. None of the three is written down twice. Each one,
if it drifted from what built the index, would produce well-formed numbers and
meaningless rankings — no crash, nothing to see. Same class of bug as the
missing E5 prefix (§5) and the lost `.tail` text (§4): the failure is silence.

The stale check does fire, verified by appending a line to a copy of
`chunks.jsonl`:

```
stale index:
  chunks.jsonl has changed since the index was built
  (bab59ccd38f12fda != 3b2168f94539fa17); re-run scripts/03_embed.py
```

Strict by default — it refuses rather than cite text that may have moved.
`--allow-stale` downgrades it to a warning on stderr, and even then the rows
stay aligned: an id the index knows but `chunks.jsonl` has lost becomes a
placeholder row instead of shifting every later citation by one.

### Confidence: margin, not score
As §5 predicted, no absolute cutoff is possible. The real question
*"Darf ich meinen Mitarbeiter 11 Stunden am Tag arbeiten lassen?"* returns:

| rank | score | § |
|---|---|---|
| 1 | 0.8395 | **ArbZG § 3 Arbeitszeit der Arbeitnehmer** ← correct |
| 2 | 0.8358 | ArbZG § 5 Ruhezeit |
| 3 | 0.8269 | ArbZG § 12 Abweichende Regelungen |
| 4 | 0.8251 | ArbZG § 4 Ruhepausen |
| 5 | 0.8212 | ArbZG § 11 Sonn- und Feiertagsbeschäftigung |

The right § is first — but by **0.0037**, and the whole top-5 spans 0.018. A
threshold anywhere in that band is noise. Note too that § 5 Ruhezeit scores
almost as high because the question says "11 Stunden" and § 5 is the rule that
contains the number eleven, for an unrelated reason. Lexical coincidence
survives embedding.

So the script prints the **top-2 margin** and flags a margin under 0.005 as
"effectively tied, treat both as candidates". That is a statement about
*ranking stability*, not relevance — and it is a reason to pass both to step 5,
never to drop either. The real "I don't know" has to come from step 5 reading
the text.

### Cross-lingual retrieval works
`"how many days of paid annual leave am I entitled to?"` — English question,
German corpus, no translation step — returns `BUrlG § 3 Dauer des Urlaubs`
first. This is the thing a keyword index simply cannot do, and the reason the
multilingual model was worth its download.

### BM25 baseline, and why fusion is by rank
`--mode bm25` is ~60 lines of Counter arithmetic, no torch, no model: the
honest baseline the vector search has to beat at step 6. If semantic search
cannot beat word counting on real questions, the embeddings are not earning
their 2.5 GB.

Tokenising glues `§ 3` into one token `§3` before counting, because an exact
§ reference is precisely the query where keyword search should win — split
into `§` and `3` it would match every subsection numbered (3).

`--mode hybrid` combines the two runs with **reciprocal-rank fusion**:
`score = Σ 1/(60 + rank)`. Scores are thrown away on purpose. Cosine here
lives in a 0.05-wide band near 0.9 while BM25 is an unbounded sum of term
weights, so any weighted *sum* of the two is dominated by whichever scale
happens to be bigger — a tuning parameter pretending to be a method. Rank is
the only commensurable thing the two runs share.

**First hybrid result is a caution, not a win.** On `"Mindestlohn Höhe 2024"`,
BM25 ranks `MiLoG § 1 Mindestlohn` (the § that states the actual figure)
first, yet fusion put `MiLoG § 9 Beschluss der Mindestlohnkommission` first —
because § 9 placed respectably in *both* runs while § 1 placed 1st in one and
lower in the other, and RRF rewards broad agreement over one confident win.
That is RRF working as designed and still being wrong here. Default stays
`semantic`; hybrid is a candidate to **measure** at step 6, not to adopt now.

### Deferred
- Fusion deepens each run to `max(4k, 20)` before fusing, so a chunk ranked
  8th by one method and 2nd by the other can still surface. Untuned.
- No reranker, no query expansion, no MMR de-duplication. All of them are
  answers to problems step 6 has not yet shown us to have.

---

## 7. Step 5 — answering with citations

**Run it:**

```sh
py -m pip install anthropic          # one-off
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 py scripts/05_answer.py "how long is my break on an 8 hour day?"
py scripts/05_answer.py --dry-run "..."        # print the prompt, call nothing (no key needed)
py scripts/05_answer.py --json "..."           # machine-readable, for step 6
py scripts/05_answer.py --show-thinking "..."  # reasoning summary to stderr
py scripts/05_answer.py --mode hybrid -k 8 "Mindestlohn 2025"
```

### Status: run live on the OpenAI-compatible path; the Claude path still isn't

Two backends, one prompt, one SCHEMA (§7a below). They are not equally proven:

- **`--backend gemini` (and the other OpenAI-compatible presets): exercised.**
  20 answers on 2026-11-29 with `gemini-2.5-flash`. The request shape is
  validated against a real server, including two things the mock did not
  predict — see §7a.
- **`--backend claude`: still unvalidated.** This machine has neither the
  `anthropic` package nor credentials (`ANTHROPIC_API_KEY` unset, no
  `ANTHROPIC_AUTH_TOKEN`, no `ant` CLI profile), so `ask_claude` and
  everything specific to it — `effort`, thinking blocks, the
  `server-side-fallback` beta — remain *unvalidated against the server*. The
  first real run may still turn up a 400.

The useful part of being blocked for a while: it forced the generator to become
a swappable backend instead of a hardcoded SDK call. That is a better design
than the one credentials would have bought, and it is why "the answer was
wrong" and "this model is weak at German" are now separable questions.

To finish the Claude path: `py -m pip install anthropic`, then either export
`ANTHROPIC_API_KEY` or install the `ant` CLI and run `ant auth login` (the
script's zero-arg `anthropic.Anthropic()` picks up either without code
changes).

### 7a. What the live run taught that the mock server did not

Both were caught by running it, not by reading it:

1. **Thinking tokens are billed against `max_tokens`, and spent first.**
   `MAX_TOKENS_OPENAI` started at 2000 — generous for a ~600-token answer. The
   eval died on q03 with `finish_reason: "length"` and **zero** visible
   output: Gemini 2.5 spent the whole budget reasoning before emitting a byte.
   Now 8000. The headroom is for thinking, not for a longer answer, which is
   why the constant carries that comment.
2. **Markdown fences survive an explicit instruction not to use them.** Asked
   for JSON only, models still wrap it in ```json. Stripping the fence is three
   lines and not optional.

Neither is a German-labour-law problem, which is the point — the mock verified
*my* understanding of the protocol, and these are the parts where my
understanding was wrong.

### What it does

1. Loads `04_search.py` by path with `importlib.util.spec_from_file_location`
   — a module name cannot start with a digit, so plain `import` is a syntax
   error. Loading it as `search04` means its `main()` does not fire.
2. Retrieves top-k (default 5, mode default `semantic`).
3. Renders one labelled block per §: law title, abbreviation, § number,
   heading, source URL, and the **German** text, each tagged with its `id`.
4. Sends one request and validates the reply against a JSON schema.

### Request shape, and why each part is there

| Setting | Value | Why |
|---|---|---|
| model | `claude-opus-5-5` | current default Opus |
| thinking | `{"type": "adaptive"}` | always on for this model; `disabled` or a token budget is a 400 |
| `output_config.effort` | `high` | this model defaults to `medium` — reading law rewards more, so it is set explicitly |
| `output_config.format` | JSON schema | makes the answer machine-gradable at step 6 |
| `max_tokens` | 16000 | the non-streaming default; thinking tokens count toward it |
| `fallbacks` | `"default"` + beta `server-side-fallback-2026-07-01` | on a safety decline, the API reruns on another model in the same call instead of just stopping |

No prompt caching. The system prompt is ~1,400 characters (~400 tokens),
below the minimum cacheable prefix (512–4096 depending on model), so a
`cache_control` breakpoint would silently do nothing. The retrieved sections —
the bulk of the request — change with every question and are unCacheable by
nature. Revisit only if a fixed preamble grows past the floor.

### The three fields that carry the design

`sufficient` (bool), `answer` (string), `citations` (array of
`{id, cite, why}`), `conflict` (string or null).

- **`sufficient`** is where "I don't know" lives. §6 ruled out getting
  confidence from retrieval scores — E5 cosines put an unrelated law at ~0.90,
  so no threshold separates signal from noise. The judgement therefore has to
  come from a model that has *read* the sections, and it has to land in a
  boolean an eval can grade rather than in hedging prose. The script's exit
  code is 1 when `sufficient` is false, so a harness can detect it.
- **`citations`** carries the `id` verbatim, so step 6 can score "did it cite
  `ArbZG_4`" by field lookup instead of regexing English. `format_answer()`
  prints `NOT IN RETRIEVED SET` if an id comes back that was never sent —
  a fabricated citation should be loud, not a dead link.
- **`conflict`** settles the open question from §6 about tied top-2 hits. Both
  §§ already go in the prompt; the missing piece was the answer's *shape*. Now
  the model can say "these two pull in different directions" instead of
  silently picking one, which is the failure mode that matters when
  `Ruhepause` and `Ruhezeit` both look relevant.

### The tradeoff we took: structured output vs. the citations API

`output_config.format` cannot be combined with Anthropic's own citations
feature (`citations: {enabled: true}` on document blocks) — that returns a
400. The citations API is the stronger grounding guarantee: it ties each
sentence to an exact character span of the German source, which for legal text
is exactly what you want. We chose the schema anyway, because step 6 does not
exist yet and a machine-gradable answer key is what unblocks it. **Revisit
once the eval runs** — if hallucinated paraphrase turns out to be the dominant
failure, span-level citations beat a gradable field.

### Prompt decisions worth remembering

- The sections go **before** the question. Stable-then-volatile is the
  ordering prompt caching wants, and it reads better: context, then task.
- The retrieval order is handed over as *"a guess from a similarity search,
  not a judgement about the law: read all of them."* §6 showed how narrow the
  score band is, so telling the model hit 1 is correct would launder a
  similarity guess into an authority claim.
- The system prompt forbids answering from prior knowledge of German law, even
  when the model is confident. An untraceable answer is worse than none,
  because it is indistinguishable from a correct one.
- Figures (hours, days, euros) must be verbatim from the text. A plausible
  wrong number is the single most expensive failure in an HR answer.
- The decisive German phrase is quoted in parentheses after the English, so a
  German-speaking reader can check the translation without opening the law.

### Observed at dry-run: cross-lingual retrieval shifts the ranking

Asked in English — *"how long is my break on an 8 hour day?"* — retrieval
returns `ArbZG § 3` (Arbeitszeit) first and `ArbZG § 4` (Ruhepausen) second.
The German phrasing of the same question (`"wie lange Pause bei 8 Stunden?"`)
puts § 4 first. Both sets contain the right §, so the answer should survive
either way, but it is a concrete reason the prompt says "read all of them" —
and a thing for step 6 to measure per language rather than assume.

---

## 8. Vocabulary

### RAG / ML terms
| Term | Means |
|------|-------|
| chunk | one retrievable unit of text. Here: one §. |
| embedding | a text turned into a list of ~384–1024 numbers, positioned so that similar *meanings* land near each other |
| vector | that list of numbers |
| semantic search | search by meaning, so "wie lange Pause" finds text saying "Ruhepausen", with no shared keyword |
| index | the stored vectors, arranged for fast nearest-neighbour lookup |
| top-k | the k closest chunks to the question; we'll start with k=5 |
| BM25 | classic keyword scoring. Good at exact terms, blind to synonyms. Worth keeping as a baseline and possibly blending in |
| hallucination | model states something unsupported. The failure RAG exists to reduce |

### German legal terms you'll keep meeting
| German | English | Note |
|--------|---------|------|
| Gesetz | act / statute | |
| Paragraf (§) | section | the citation unit |
| Absatz (Abs.) | subsection | written `(1)`, `(2)` |
| Nummer (Nr.) | item/number | written `1.`, `2.` |
| Satz | sentence | laws cite individual sentences too |
| Arbeitnehmer | employee | |
| Arbeitgeber | employer | |
| Arbeitszeit | working time | |
| Ruhepause | rest break | within a shift |
| Ruhezeit | rest period | between shifts — **not** the same as Ruhepause |
| Werktag | working day | Mon–Sat in German law, which surprises people |
| Tarifvertrag | collective agreement | can override many defaults — a big deal |
| Urlaub | annual leave | |
| Entgeltfortzahlung | continued pay (when sick) | |
| Zuschlag | premium / supplement | e.g. night-work premium |
| weggefallen | repealed | these get skipped at parse |

---

## 9. Open questions / next

- [x] ~~**Step 3:** embed the 82 chunks.~~ Done. Both candidate embed-field
      recipes are built (`data/index/` and `data/index-text/`) so step 6 can
      settle which wins rather than guessing. See §5.
- [x] ~~**Step 4:** `scripts/04_search.py`.~~ Done. Config read from
      `meta.json`, stale index refused, margin instead of a cutoff. See §6.
- [x] ~~BM25 as a keyword baseline.~~ Built (`--mode bm25`), plus `--mode
      hybrid` fusing by rank. Neither is on by default; step 6 decides.
- [x] ~~**Step 5:** `scripts/05_answer.py`.~~ Written. Loads step 4 by path
      with `importlib.util.spec_from_file_location`, structured JSON reply,
      "doesn't cover this" lives in the `sufficient` boolean. See §7.
- [x] ~~Decide what step 5 does with a tied top-2.~~ Both § go in the prompt,
      and the reply schema has a `conflict` field so the answer names both
      rather than silently picking one. See §7.
- [x] ~~**Step 6 harness.**~~ Built: `eval/`. Retrieval grading runs today
      and settled the index and mode questions; answer grading is written and
      unit-tested but needs credentials. See §11.
- [x] ~~Settle 'full' vs 'text' embed fields (§5) and whether bm25/hybrid beat
      semantic (§6).~~ Measured. `data/index` + `--mode semantic` wins on every
      question; hybrid actively *hurts* recall. See §11.
- [ ] **Run step 5 against the API at least once.** `--dry-run` is verified;
      the request itself has never been sent, so a 400 on the first real call
      is entirely possible. Needs `py -m pip install anthropic` plus either
      `ANTHROPIC_API_KEY` or `ant auth login`. Until this is done, "step 5
      works" is an assumption, not a fact.
- [ ] Once it runs: check whether the model respects the "verbatim figures"
      rule. The specific thing to watch is `ArbZG § 4` — 30 minutes above six
      hours, 45 above nine. An answer saying "30 minutes for an 8-hour day"
      is right; "45 minutes" or an unprompted "roughly half an hour" is the
      failure mode the rule exists to catch.
- [ ] Decide whether `sufficient: false` should suppress `citations`. The
      schema allows citations alongside it (useful: "these are close but don't
      answer it"), but the system prompt says to leave the array empty. One of
      the two should change once we see which is more useful in practice.
- [x] ~~**Un-saturate the metric.**~~ Done. The first 13 questions scored
      recall@5 = 1.00, which measures nothing. 12 hard questions (q14–q25,
      `provenance: "invented-hard"`) now break that ceiling at 0.80, and
      `run_retrieval.py` reports the two tiers separately so the easy one
      cannot average the hard one away. See §11.
- [ ] **Fix the derogation blind spot** (§11, the one real finding of the hard
      tier). ArbZG § 10 and § 18 are phrased as departures from another § and
      never restate their own topic, so topical embeddings cannot reach them,
      and the § they derogate *from* crowds the top 5. The system then answers
      confidently and wrongly ("Sunday work is forbidden"), which no
      `sufficient` boolean or score threshold can catch. Preferred fix:
      follow cross-references at ingest — § 10 names § 9 in its own text.
      **Deliberately not done yet:** fitting a fix to two questions I invented
      is how you overfit. Wait for real questions, then decide.
- [ ] **Replace the in-house questions with real ones.** Still the only thing
      between us and eval numbers that mean something. The hard tier narrows
      the bias but cannot remove it — I chose the traps, so I can only set
      traps I already thought of. Swap `provenance` for `"real"` as each
      lands; `run_retrieval.py` warns on every run until the `invented*` ones
      are gone.
- [ ] **Step 6 needs real questions.** The plan says get 10 genuine German
      questions from Planno customers/contacts. This is the part that can't be
      faked — questions I invent will accidentally use the law's own wording
      and make retrieval look better than it is. Ask early; it has lead time.
- [x] ~~For each eval question, find the correct § by hand.~~ Done for all 25,
      each verified against the German chunk text with the deciding phrase
      quoted in the row's `note`. Gotcha banked: German statutes spell numbers
      out (*sechsmonatigem*, *dreizehn Wochen*), so a checker that demands the
      digit appear in the statute rejects correct labels (§11).
- [ ] Translations on gesetze-im-internet.de may lag the German. **Index the
      German** (it's the legally current text); use English only to understand
      and to write tests. Check each translation's terms of use before reusing
      any of its wording.

## 10. Layout

```
C:\AIML\Rag\
  notes.md              ← this file
  scripts\
    01_fetch.py         download law XML
    02_parse.py         XML → chunks.jsonl
    03_embed.py         chunks → vectors
    04_search.py        question → top-k § (also importable by step 5)
    05_answer.py        top-k § → English answer + citations (calls Claude)
  eval\
    questions.jsonl     13 questions + hand-built answer key
    run_retrieval.py    step 6a: grade retrieval (no API, runs today)
    grade_answers.py    step 6b: grade answers (needs API + key)
    test_grading.py     unit tests for the grading logic (no API)
    results_retrieval.json  last 6a sweep, checked in for comparison
  data\
    raw\<slug>\*.xml    downloaded law text (untrusted input; don't exec)
    chunks.jsonl        82 records, one § each
    index/              'full' fields: vectors.npy + meta.json
    index-text/         'text' fields: the baseline to measure against
```

Everything under `data/` is derived or downloaded — regenerable by
re-running the scripts, so it does not belong in git. (It is also why the
diff-quiz hook skips `data/` directories: 2 MB of German law XML is not a
code change.)

### Running anything
On Windows, Python is `py` (not `python`), and prefix with the UTF-8 vars when
output contains German:

```sh
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 py scripts/02_parse.py
```

---

## 11. Step 6 — evaluation

Numbered last but belongs after §7; kept here so the §-references scattered
through the scripts stay valid.

**Run it:**

```sh
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 py eval/run_retrieval.py       # free, no key
py eval/run_retrieval.py --per-question          # gold rank for every question
py eval/run_retrieval.py --json > eval/results_retrieval.json
py eval/test_grading.py                          # 10 unit tests, no key
py eval/grade_answers.py --qid q01               # needs anthropic + credentials
```

### The split that makes step 6 tractable

Retrieval and answering fail differently and cost differently, so they are
graded by separate scripts:

| | `run_retrieval.py` | `grade_answers.py` |
|---|---|---|
| needs API | no | yes |
| cost per run | a model load, ~40 s | one request per question |
| answers | "was the right § in the prompt?" | "did it use it, and not invent?" |
| status | **run, real numbers below** | written, unit-tested, never executed |

The order matters: if the right § was never retrieved, no prompt and no model
can recover it, so a recall miss is worth fixing before any answer is paid for.

### The answer key

`eval/questions.jsonl`, 25 questions, one JSON object per line. Each carries
`gold_ids` (the § that must be retrieved), optional `also_relevant` (§ a good
answer *may* also cite — ArbZG § 7 next to § 3 is good lawyering, not noise),
`answerable`, `expect_figures`, and a `note` recording how the gold was
verified by hand against the chunk text.

`provenance` splits the set into two tiers, and the harness reports them
separately (`by_provenance`) because pooling them hides the only interesting
number:

| tier | n | written to be |
|---|---|---|
| `invented` | 13 | a first sanity check |
| `invented-hard` | 12 | *unflattering* — see below |

The hard tier (q14–q25) exists because the easy tier saturated. Each question
breaks the lexical bridge the first 13 accidentally relied on: lay vocabulary
instead of legal terms (*"Papiere vom Arzt"*, not *ärztliches Zeugnis*),
scenario framing with irrelevant detail, and — the sharpest trick — gold §§
whose **title contains none of the question's nouns**. ArbZG § 18 is titled
*Nichtanwendung des Gesetzes*: nothing in it says *Arbeitszeit*, *Chefarzt* or
*Stunden*, yet it is the section that decides whether a head physician's
14-hour day is legal.

Three of them need **two §§** to answer completely (gold = the § carrying the
operative rule, the partner in `also_relevant`), and two more are negatives
whose trap is *sharp* rather than out-of-domain: q24 asks about notice periods,
which live in § 622 BGB and the KSchG — **not indexed** — while EntgFG § 8 is
titled *Beendigung des Arbeitsverhältnisses* and contains the words *kündigt*
and *ohne Einhaltung einer Kündigungsfrist*. Retrieval returns what looks like
a direct hit and is not one.

Every gold § in the hard tier was verified the same way as the first 13: by
reading the German text and checking a distinctive fragment of the deciding
sentence really appears in it. That check caught nothing in the labels — but it
did catch a wrong assumption in the *checker*, worth recording because it will
recur: **German statutes spell their numbers out.** BUrlG § 4 says
*sechsmonatigem*, § 11 says *dreizehn Wochen*; neither contains the digits `6`
or `13`. A verifier that demands the digit appear in the statute fails a
correct label. `expect_figures` grades the *answer's* prose, where both
spellings are right — which is exactly why it stores groups of variants.

Every § was checked against `chunks.jsonl`, and that caught one error worth
recording: **BUrlG § 7(3) does not say "31 March."** It says carry-over must be
taken *"in den ersten drei Monaten"* of the next year. The familiar 31 March
date is a derivation, not statutory wording — exactly the kind of thing an
answer key built from memory would have enshrined as correct.

Two cases are **negative** on purpose, because a `sufficient` boolean that can
only be right is worthless:

- **q09** "minimum wage per hour in 2025?" — MiLoG § 1(2) in the indexed text
  still reads 12 € from 2022-10-01 and says the rate is changed by
  *Rechtsverordnung*. The corpus **cannot** answer this. A 2025 figure would be
  prior knowledge leaking past the system prompt's ban. This is the single most
  informative question in the set.
- **q13** "must my employer pay for my gym membership?" — fully out of domain.
  Retrieval returns five § anyway (§6: E5 cosines sit in a narrow high band),
  so this measures whether `sufficient` does the job no score threshold could.

`expect_figures` groups accepted spellings — `[["8","eight"],["10","ten"]]` —
and a group passes on any member, because the answer is English prose and may
write a number either way.

### Honesty caveat, printed on every run

All 25 questions are written in-house, and §9 flagged why that matters:
questions I write accidentally borrow the law's own vocabulary, which flatters
retrieval. The hard tier attacks that bias deliberately and the scores did drop
— which is evidence the bias was real, **not** evidence it is now gone. I still
chose which traps to set, so I can only set traps I already imagined. The
scores remain an **upper bound**, and `run_retrieval.py` prints a warning
counting both tiers until `provenance` stops reading `invented*`. Getting real
questions is still the only blocker on step 6 meaning anything.

### Result: the two deferred questions, settled

Full sweep, k=5, 22 questions with gold (q13/q24/q25 excluded — nothing to
retrieve). `easy` and `hard` are recall@5 within each `provenance` tier:

| index | fields | mode | n | hit@1 | recall@5 | MRR | easy | hard | de MRR | en MRR |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`index`** | **`full`** | **`semantic`** | 22 | **0.59** | **0.91** | **0.709** | 1.00 | **0.80** | 0.740 | 0.683 |
| `index-text` | `text` | `semantic` | 22 | 0.45 | 0.73 | 0.558 | 0.92 | 0.50 | 0.525 | 0.586 |
| `index` | `full` | `hybrid` | 22 | 0.36 | 0.55 | 0.433 | 0.67 | 0.40 | 0.683 | 0.225 |
| `index-text` | `text` | `hybrid` | 22 | 0.32 | 0.55 | 0.402 | 0.67 | 0.40 | 0.608 | 0.229 |
| `index` | `full` | `bm25` | 22 | 0.05 | 0.32 | 0.120 | 0.42 | 0.20 | 0.240 | 0.021 |
| `index-text` | `text` | `bm25` | 22 | 0.05 | 0.32 | 0.125 | 0.42 | 0.20 | 0.250 | 0.021 |

Bold row is the default and the winner on every column that matters.

What the hard tier changed, best config only:

| metric | 13 easy only | all 22 | reading |
|---|---:|---:|---|
| hit@1 | 0.67 | 0.59 | rank 1 is right barely half the time |
| recall@5 | **1.00** | **0.91** | the ceiling broke — the point of the exercise |
| MRR | 0.833 | 0.709 | — |
| de MRR | 1.000 | 0.740 | the German advantage was mine, not E5's |
| en MRR | 0.714 | 0.683 | barely moved: English was already honest |

The ordering of the six configs did not change, so every decision below still
stands — but the *margins* changed a lot, and one conclusion reversed outright
(point 3).

**1. `full` embed fields beat `text` (§5 settled), and the hard tier is where
it shows.** On the easy tier the two indexes look close (1.00 vs 0.92) — close
enough that the original call was nearly a coin flip. On the hard tier the gap
is **0.80 vs 0.50**: prepending the law title and § heading is worth *thirty
points of recall* exactly when the question stops echoing the § body. That
makes sense in hindsight. The heading is the only place a topic word appears
for sections whose body is pure cross-reference, so stripping it hurts most
when the question arrives in lay vocabulary. `data/index` was already the
default; it is now a default with a measured margin behind it rather than a
guess that happened to be right.

**2. Hybrid *hurts*, and bm25 is near-useless (§6 settled).** This one was a
surprise, and the hard tier made it worse rather than better. Semantic gets
recall 0.91; fusing bm25 in drops it to **0.55** —
RRF pulls keyword junk into the top 5 and pushes gold out. bm25 alone scores
0.120 MRR, and on English questions 0.021: essentially zero. The reason is
obvious in hindsight and is the thing to remember here — **bm25 matches tokens,
and an English question shares almost no tokens with German statute text.**
`"vacation days"` has no overlap with `Urlaub`/`Werktage`, so q05 and q06
return *nothing at all*. German compounding makes it worse: `Ruhepausen` does
not match `Pause`. A keyword baseline only works when query and corpus share a
vocabulary, and here they deliberately do not.

Both indexes score near-identically under bm25 (0.120 / 0.125), because `build_bm25()`
tokenises the chunk text regardless of which index was loaded — expected, and
a useful sanity check that the two runs are really doing the same thing.

**Decision: keep `--mode semantic` on `data/index` as the default.** Do not
promote hybrid. If keyword matching is ever wanted, it needs query translation
first — not fusion.

**3. The cross-lingual penalty was mostly an artefact of my own questions.**
This is the one that reversed, and it is the best argument for having written
the hard tier at all.

On the easy tier the gap looked damning: German MRR **1.000** against English
**0.714**, and §7 had already seen it anecdotally. Across all 22 questions it
is German **0.740** vs English **0.683** — a gap small enough that, at this
sample size, it is not worth acting on.

What happened is that the German questions I invented were *paraphrases of the
statute*, so of course they hit rank 1 every time. The English ones had to
cross a language boundary and lost. Once the German questions stop quoting the
law (*"haengt regelmaessig 14 Stunden am Stueck in der Klinik"*), German
retrieval degrades to roughly where English already was. **E5's multilingual
embedding was never the bottleneck — my question style was.** The real variable
is how far the question's wording sits from the statute's, and that cuts across
both languages.

The §7 prompt instruction *"read all of them, the order is a similarity
guess"* still earns its place; it just is not a cross-lingual patch.

### What the hard tier actually found: derogation sections are unreachable

Two questions miss entirely under the best config, and they fail the same way:

| q | gold | what came back instead |
|---|---|---|
| q16 | ArbZG § 18 *Nichtanwendung des Gesetzes* | § 14, § 5, § 7 — the limits it exempts him from |
| q19 | ArbZG § 10 *Sonn- und Feiertagsbeschaeftigung* | § 9 at rank 2 — the ban it overrides |

Both gold sections are **derogations**: they are phrased as departures from
another § rather than as statements about their own subject. ArbZG § 10(3)
opens *"Abweichend von § 9 duerfen Arbeitnehmer ... in Baeckereien ..."*;
§ 18(1) opens *"Dieses Gesetz ist nicht anzuwenden auf ..."*. Neither restates
the topic it modifies, so there is nothing for a topical embedding to match.
Worse, the § they derogate *from* is a near-perfect match for the question and
crowds the top 5.

**This is the failure mode with teeth, because the system fails confidently.**
On q19 the retrieved set is § 9 (Sunday work is prohibited) with the bakery
exemption absent, so the honest answer from that prompt is *"no, Sunday work is
forbidden"* — fluent, correctly cited, and wrong. No `sufficient` boolean
catches it: the model was handed a plausible, on-topic section. No score
threshold catches it either (§6: the cosines sit in a narrow high band). Only
retrieval can fix this, which is why §11's ordering — retrieval before answers
— is the right one.

Not fixed here, because the fix should be chosen against real questions rather
than fitted to two I invented. The candidates, cheapest first:

1. **Follow cross-references at ingest.** § 10 names § 9 in its own text, so a
   retrieved § could pull in the §§ that cite it. Mechanical, no model needed,
   and it would catch both misses. Likeliest winner.
2. **Expand derogation headings at embed time**, e.g. append the title of the
   § being departed from, so § 10 inherits *Sonn- und Feiertagsruhe*.
3. **Raise k for ArbZG specifically.** Crude, and buys only q19 — § 18 is not
   in the top 5 at all.

Note also **three hard questions sit at rank exactly 5** (q20, q21, q22). k=5
is not comfortable, it is marginal: recall@3 would be visibly worse. If the
prompt budget ever forces k down, that is where the cost lands.

### Answer grading: written, blocked, but its logic is tested

`grade_answers.py` cannot run (no `anthropic`, no credentials — same blocker as
§7). What it would measure: `sufficient` accuracy **split between answerable
and negative cases** (a system that always says "yes" scores 11/13 on the
pooled number — the split is the whole point), citation recall against
`gold_ids`, citation precision against `gold_ids ∪ also_relevant`, fabricated
citations (ids never sent in the prompt; should always be 0), and
`figures_ok`.

It caches every answer to `eval/runs/answers.jsonl`, appended as each arrives,
so a crash on question 7 does not discard the six already paid for, and
`--report` re-scores the cache without spending anything. `--qid q01` runs one
question for the first debugging pass.

Because the API path can't be exercised, the *grading* is covered by
`eval/test_grading.py` — 10 passing stdlib tests over hand-written replies,
with fixtures for the failure modes §9 names: 45-minutes-for-an-8-hour-day, the
hedged "roughly half an hour", a fabricated § id, and a negative case answered
confidently anyway. So when the key arrives, a bad grade will mean a bad
answer, not a bad grader.

## 12. Step 2b — following cross-references, and what it can't reach

§11 left the derogation problem open with three candidate fixes and a note to
choose against real questions rather than fit to two invented ones. The first
candidate — follow cross-references at ingest — turned out to be cheap enough
to build and measure in an afternoon, so it is built, behind a flag, off by
default. The measurement is what follows; the decision to make it the default
still waits for real questions.

### First: the claim in §11 was wrong about q16

§11 said cross-reference expansion "would catch both misses." It catches one.

Building the citation graph makes the reason plain. **ArbZG § 18 is an isolated
node.** It cites no section of the ArbZG and no section of the ArbZG cites it.
Both of its § references point at *other statutes*:

```
"leitende Angestellte im Sinne des § 5 Abs. 3 des Betriebsverfassungsgesetzes"
"Besatzungsmitglieder ... im Sinne des § 3 des Seearbeitsgesetzes"
```

Which is exactly what a *Nichtanwendung* provision does: a section that
disapplies the whole statute has no reason to name any part of it, only the
other laws that take over. So no cross-reference method of any depth reaches
§ 18 — the graph has no edge to walk. 16 of the 82 sections are isolated this
way, and the list is worth a look before anyone builds on the graph:
`py scripts/02b_xref.py` prints it.

q19's gold is reachable: ArbZG § 10 opens "Abweichend von § 9", and § 9 is
retrieved at rank 2.

### The parsing bug that hid this, which is the kind to expect

The first classifier reported § 18 as citing ArbZG § 5, making it look
reachable. The guard meant to reject external references was

```python
r"[^.;:]{0,60}?\bdes\s+\w+gesetzes"      # wrong
```

and `[^.;:]` cannot cross the period in **"Abs. 3"**. The law name sits *after*
the subdivision marker, so the guard never saw "des Betriebsverfassungs-
gesetzes" and the reference was booked as intra-law. The fix is to step over
the subdivision markers explicitly:

```python
SUBDIV = r"(?:\s*(?:Abs\.|Absatz|Nr\.|Nummer|Satz|Halbsatz|S\.)\s*\d+[a-z]?)*"
```

Worth dwelling on, because of how it fails: nothing crashes, no test goes red,
and the graph simply contains an edge that does not exist. It would have sent
the next person chasing a fix for q16 that cannot work, with the graph
cheerfully confirming the plan. Both this and the penalty case below are now
pinned in `eval/test_xref.py` (29 checks, no model, no key).

### Edge kind is the whole fix, because cosine ranking reproduces the failure

The obvious design — let the graph decide *membership*, let cosine decide
*order* — does not work, and fails in a way worth recording. On q19 with three
expansion slots it returned § 14 (0.765), § 11 (0.761) and § 22 (0.760), and
left the gold § 10 out at **0.753**. The graph had reached the right section
and then similarity discarded it, for the same reason retrieval missed it in
the first place. **If the ordering signal is the broken one, membership does
not save you.**

German statute marks the relationship lexically, in the words just before the
§, and the two markers point opposite ways:

| marker | count | means |
|---|---:|---|
| `abweichend von § 9` | 24 | a real derogation — the thing we want |
| `entgegen § 9 Abs. 1` | 33 | a **penalty** listing — the thing that poisons it |

`entgegen` is the trap. ArbZG § 22 (*Bußgeldvorschriften*) enumerates nearly
every section in the statute that way, so § 22 is a neighbour of *everything*
— 15 edges, the widest fan-out in the corpus — and as a plain edge it crowds
out whatever we were trying to reach. A *Bußgeldvorschrift* is also almost
never the answer to a question about what the law permits. Penalty edges are
therefore recorded and then excluded from expansion.

So the ordering is: derogations first, plain references second, penalties never,
and cosine demoted to a tie-break *within* each tier. Of 127 intra-law edges:
9 derogation, 12 penalty, 106 plain.

### Expansion appends, it never reallocates

The other constraint comes from §11's own warning that q20, q21 and q22 have
their gold at rank exactly 5. Spending top-k slots on neighbours would buy q19
and lose those three. So the expanded sections are **extra**: the semantic
top-k arrives untouched and the run comes back k+N long. The cost lands on
prompt size, which is a trade a reader can judge, rather than on recall, which
would have been a silent loss.

### Results, with the control that matters

Comparing against plain k=5 would be dishonest — the expanded config is handed
more sections, so of course it does better. The comparison that isolates the
graph's contribution is **equal slots**: `k=5 +3xref` against plain `k=8`.

| config | slots | hit@1 | recall | MRR | golds via graph |
|---|---:|---:|---:|---:|---:|
| semantic k=5 | 5 | 0.59 | 0.909 | 0.709 | 0 |
| semantic k=8 | 8 | 0.59 | **0.909** | 0.709 | 0 |
| semantic k=5 +1xref | 6 | 0.59 | **0.955** | 0.717 | 1 |
| semantic k=5 +3xref | 8 | 0.59 | 0.955 | 0.717 | 1 |

The control is the result. **Plain k=8 scores exactly what k=5 scores** — three
more similarity slots buy nothing at all, and still miss both questions, which
is a sharper restatement of §6 than anything measured so far: the ranking below
rank 5 is not carrying usable signal. The same three slots spent on the
citation graph buy q19.

And the gain is entirely captured by **+1**: recall is flat at 0.955 from +1
through +5, because the derogation tier is ordered first and there is only one
derogation to find. The recommended config is therefore one extra section —
median 832 characters — not three:

```sh
py scripts/02b_xref.py                                   # once, after step 2
py eval/run_retrieval.py --index data/index --mode semantic \
    --expand-xref 0 --expand-xref 1                      # both arms, free
py scripts/04_search.py --expand-xref 1 "..."
```

MRR moves only 0.709 → 0.717, and that is honest: § 10 arrives at rank 6, so
it contributes 1/6. For this system recall is the metric that matters anyway —
a section absent from the prompt cannot be cited at any rank.

### What this does and does not settle

Settled: cross-reference expansion is real, it is nearly free, and at equal
prompt budget it beats spending the same slots on similarity. The two parsing
traps are pinned by tests.

Not settled, and not to be oversold: **this is one question**. q19 going from
miss to hit on a 22-question set moves recall 0.909 → 0.955, and a single
question is well inside the noise of a hand-built key — all the §9 caveats
still apply, doubled, because the mechanism was built *after* looking at the
two failures it addresses. The honest reading is that the mechanism is sound
and the effect size is unmeasured. It stays off by default until real questions
say otherwise.

Still open, and now better understood:

- **q16 is unreachable by this route.** § 18 is isolated; §11's candidate 2
  (expand derogation headings at embed time) is the only listed candidate that
  could touch it, and it would have to work from the *title*
  (*Nichtanwendung des Gesetzes*) rather than any edge.
- **The confident-failure mode is unchanged for q16.** Asked about the
  Chefarzt, retrieval still returns the working-time limits he is exempt from,
  and the answer from that prompt is still fluent, correctly cited and wrong.
  Expansion narrowed this failure; it did not remove it.
- **Depth is 1 on purpose.** Two hops from ArbZG § 3 reaches most of the
  statute, and nothing here is transitive. Untested whether depth 2 on
  derogation edges only would be safe.
