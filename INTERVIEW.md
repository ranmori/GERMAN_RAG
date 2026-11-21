# Interview notes — German labour law RAG

Prep material for this project. Written to be read out loud, roughly: pitch
first, then the decisions, then the things that went wrong — because the things
that went wrong are what actually distinguish you.

**The one rule for using this:** lead with findings, not features. "I built a
RAG pipeline" is forgettable. "I built one, and measured that the hybrid
retrieval everyone recommends made it 40% worse on my corpus — here's why" is
a conversation. Every section below is ordered that way on purpose.

> `notes.md` is the real engineering document (~1,100 lines on why each
> decision went the way it did). This file is the spoken version.
>
> The micrograd project has its own notes, in the `micrograd-` repo at
> `INTERVIEW-micrograd.md`.

---

## Contents

- [The project](#the-project)
- [The five findings worth telling](#the-five-findings-worth-telling)
- [Diagrams to draw](#diagrams-to-draw)
- [Concepts you must be able to explain cold](#concepts-you-must-be-able-to-explain-cold)
- [Numbers to know without looking](#numbers-to-know-without-looking)
- [Weak spots — own them before they're found](#weak-spots--own-them-before-theyre-found)
- [Questions to ask them](#questions-to-ask-them)

---

## The project

**Directory:** `Rag/`. The substantial project — and the real document is
`Rag/notes.md` (~1,100 lines on why each decision went the way it did).
`Rag/README.md` is the map.

### The 60-second pitch

> Question answering over five German labour-law statutes — 82 sections. You ask
> in German or English, it answers in English and cites the paragraph it used.
> The German text is what gets indexed, because that's the legally current
> wording; English is only for reading and testing. Embeddings run locally with
> `multilingual-e5-base`, so ingest, retrieval and retrieval evaluation are
> entirely free and offline. The part I'd actually want to talk about is the
> evaluation: I hand-built a 25-question answer key, and most of what I learned
> came from the harness contradicting things I believed.

### Why RAG rather than just prompting a model

Three reasons, and have them ready as a list:

1. **Citations** — it can point at the `§` it actually retrieved.
2. **Currency** — the corpus is re-downloadable; model weights are frozen.
3. **Refusal** — it can say "the indexed law doesn't cover this," and it's
   *graded* on whether it does.

### Architecture

```text
INGEST (offline, once per law change)
  gesetze-im-internet.de --[01]--> raw XML
                         --[02]--> chunks.jsonl   (one record per §)
                        --[02b]--> xrefs.json     (citation graph)
                         --[03]--> vector index

QUERY (per question)
  question --[04]--> top-5 §§ (+1 via xrefs) --[05]--> answer + "ArbZG § 3"
```

The corpus: ArbZG (working time, 26 §§), MiLoG (minimum wage, 23), BUrlG
(annual leave, 17), EntgFG (sick pay, 15), EStG § 3b only (night/Sunday premium
tax exemption, 1). Total 82.

### Design decisions, each with its reason

Interviewers probe *why*. These are the ones with real answers:

**One chunk per `§`, not fixed-size windows.** A statutory section is already the
unit a lawyer cites and the unit that's semantically self-contained. Splitting it
at 512 tokens would cut mid-sentence and produce a citation you can't name.
Median section is 832 characters, p90 is 2,940 — they fit.

**Index the German, not a translation.** The German is the legally current
wording. Translating before indexing introduces an error you can never audit
downstream, and the embedding model is multilingual anyway, so English questions
still work.

**Embed `law + § + title + text`, not bare text.** The title is usually the most
topical sentence in the record — "Arbeitszeit der Arbeitnehmer" summarises ArbZG
§ 3 better than its own first clause does. **I measured this rather than assuming
it:** `data/index-text` embeds bare text and is kept as the honest baseline.
Bare text scores recall 0.73 / MRR 0.558 against 0.91 / 0.709. The hunch was
right, and now it's evidence.

**E5 needs `"passage: "` / `"query: "` prefixes.** The model was trained with
them and loses real accuracy without them. This is the kind of mistake that is
*invisible* — you don't crash, you just get slightly worse results forever with
nothing to debug. So the prefixes live in the index metadata and step 4 reads
them from there rather than hardcoding its own.

**No FAISS.** 82 chunks × 768 dims is a 250 KB matrix; brute-force cosine is
well under a millisecond. Vectors are normalised at encode time, so cosine *is*
the dot product and search is one `vectors @ query`. An ANN index would add a
dependency and an approximation to save nothing measurable. Good answer to "when
would you add it?" — when the corpus outgrows RAM, not before.

**Structured JSON output over the API's citations feature.** The reply is pinned
to a schema (`sufficient`, `answer`, `citations[]`, `conflict`), so the eval can
score "did it cite ArbZG § 4" by reading a field instead of regexing English.
The tradeoff is real and worth naming: structured outputs can't be combined with
span-level citations, which would be the stronger grounding guarantee. I took
machine-gradability because the eval didn't exist yet.

**"I don't know" is a field, not a tone.** `sufficient` is a boolean the model
sets after reading the sections. Hedging words in prose can't be graded; a
boolean can.

---

---

## The five findings worth telling

This is the section to actually rehearse. Each one is a case of the measurement
contradicting a belief.

### 1. Hybrid retrieval *hurt* — badly

Fusing BM25 into semantic search with RRF dropped recall@5 from **0.91 to 0.55**.
BM25 alone scores **0.021 MRR** on English questions.

The why is the interesting part, and it's two compounding causes: an English
question shares almost no tokens with German statute text (`"vacation days"` vs
`Urlaub`/`Werktage`), and German compounding finishes the job — `Ruhepausen`
doesn't match `Pause`. Keyword matching has nothing to match on.

**The transferable lesson:** "hybrid search is better" is advice from
monolingual English benchmarks. It inverted on a cross-lingual corpus. Measure
the baseline on *your* data.

### 2. The cross-lingual penalty was mostly self-inflicted

On the first 13 questions, German MRR was **1.000** against English **0.714** —
which looks like a damning indictment of the embedding model. Across all 22:
**0.740 vs 0.683**, a gap not worth acting on at that sample size.

What happened: the German questions I'd invented were *paraphrases of the
statute*, so of course they hit rank 1. Once the German questions stopped
quoting the law, German retrieval degraded to roughly where English already was.
**The embedding model was never the bottleneck — my question style was.** The
real variable is how far the question's wording sits from the statute's, and
that cuts across both languages.

**The lesson:** a saturated metric measures nothing. Recall@5 of 1.00 on the
easy tier wasn't a good score, it was a broken test. Twelve deliberately harder
questions broke the ceiling and found two real bugs.

### 3. Derogation sections are unreachable, and the system fails *confidently*

This is the strongest thing in the project. Two questions miss entirely, and
both gold sections are **derogations** — phrased as departures from another `§`
rather than as statements about their own subject:

- ArbZG § 10: *"Abweichend von § 9 dürfen Arbeitnehmer ... in Bäckereien ..."*
- ArbZG § 18: *"Dieses Gesetz ist nicht anzuwenden auf ..."*

Neither restates the topic it modifies, so there's nothing topical for an
embedding to match — and the `§` it derogates *from* is a near-perfect match for
the question, so it crowds the top 5.

**Why this is the failure mode with teeth:** asked whether a bakery may work
Sunday morning, retrieval returns § 9 (*Sunday work is prohibited*) and the
exemption is absent. The honest answer from that prompt is "no, Sunday work is
forbidden" — fluent, correctly cited, and **wrong**. No `sufficient` boolean
catches it, because the model was handed a plausible, on-topic section. No score
threshold catches it either (see finding 5). Only retrieval can fix it.

### 4. Fixing it: the graph helps, and cosine ranking destroys the help

I built the fix — a citation graph over the corpus (`scripts/02b_xref.py`), so a
retrieved `§` pulls in the `§§` that cite it. Two things went wrong, both
instructive.

**(a) A parsing bug that fails silently.** My first classifier reported ArbZG
§ 18 as citing ArbZG § 5. The guard rejecting references to *other* statutes was
`[^.;:]{0,60}?\bdes\s+\w+gesetzes` — and `[^.;:]` can't cross the period in
**"Abs. 3"**. So in `"§ 5 Abs. 3 des Betriebsverfassungsgesetzes"` it never saw
the law name and booked an external reference as internal. Nothing crashed, no
test went red; the graph just contained an edge that doesn't exist. It would have
sent me chasing a fix that cannot work, with the graph confirming the plan.

That bug was hiding a real result: **ArbZG § 18 is an isolated node.** Both its
`§` references point at other statutes, and nothing in the ArbZG cites it — which
is exactly what a *Nichtanwendung* provision does, since a section disapplying
the whole statute has no reason to name any part of it. No cross-reference
method at any depth reaches it. 16 of 82 sections are isolated this way.

**(b) Letting cosine order the graph's candidates reproduced the original
failure.** The obvious design is: graph decides membership, similarity decides
order. On the bakery question that returned § 14, § 11 and § 22 — and dropped
the gold § 10 at 0.753. The graph had found the right section and similarity
threw it away, for the same reason retrieval missed it in the first place.
**If the ordering signal is the broken one, membership doesn't save you.**

The fix: German statute marks the relationship lexically, and the two markers
point opposite ways — `abweichend von` (24 occurrences) is a real derogation,
`entgegen` (33) is a **penalty** listing. ArbZG § 22 (*Bußgeldvorschriften*)
enumerates nearly every section under `entgegen`, making it a neighbour of
everything — 15 edges, the widest fan-out in the corpus. So edge *kind* became
the ordering signal: derogations first, plain references second, penalties
excluded, cosine demoted to a tie-break within each tier.

**And the control is the result.** Expansion took recall from 0.909 to 0.955.
But the fair comparison isn't against k=5 — the expanded config is handed more
sections. At *equal slots*:

| config | slots | recall | MRR |
|---|---:|---:|---:|
| semantic k=5 | 5 | 0.909 | 0.709 |
| semantic k=8 | 8 | **0.909** | 0.709 |
| semantic k=5 +1xref | 6 | **0.955** | 0.717 |

Plain k=8 scores *exactly* what k=5 scores. Three more similarity slots buy
nothing; one slot on the citation graph buys a question. Expansion also
*appends* rather than reallocating, because three questions have their gold at
rank exactly 5 — spending top-k slots on neighbours would have bought one
question and lost three.

**The maturity move, and say this part:** it's still off by default. The gain is
one question out of 22, and I built the mechanism *after* looking at the two
failures it addresses, so it's fitted to them. The mechanism is sound; the
effect size is unmeasured.

### 5. Confidence scores don't work here

E5 cosines sit in a narrow high band — an unrelated law still scores ~0.90. Hard
numbers from the two misses: the gold section for one sits at **rank 14 with
0.8023** against a top hit of **0.817**. That's a 0.015 spread across 14 ranks.

So there is no threshold that separates relevant from irrelevant, which is why
the "do these sections answer the question" judgement is made by a model that
has read them and reported in a boolean field, rather than by a score cutoff.
This is also *why* raising `k` was useless in finding 4 — the ranking below
rank 5 carries no usable signal.

---

---

## Diagrams to draw

Five pictures, in the order you'd reach for them. The Mermaid ones render on
GitHub natively and in VS Code with the *Markdown Preview Mermaid Support*
extension; the two ASCII ones render anywhere, including a terminal.

The point of each is the **mechanism**, not the boxes. If you're at a
whiteboard, diagrams 2 and 4 are the two worth the marker — one shows the
failure, the other shows that the obvious fix doesn't work.

### 1. The pipeline, and where the money boundary sits

Worth drawing early because it answers "what's actually running locally?"
before anyone asks.

```mermaid
flowchart TD
    subgraph ingest["INGEST - offline, once per law change, free"]
        W["gesetze-im-internet.de<br/>XML"] -->|"01_fetch"| RAW["raw XML"]
        RAW -->|"02_parse"| CH["chunks.jsonl<br/>82 records, one per section"]
        CH -->|"02b_xref"| XR["xrefs.json<br/>citation graph, no model"]
        CH -->|"03_embed"| IDX["vector index<br/>82 x 768, 250 KB"]
    end

    subgraph query["QUERY - per question"]
        Q["question, DE or EN"] -->|"04_search"| TOP["top-5 sections"]
        XR -.->|"--expand-xref 1"| TOP
        IDX --> TOP
        TOP -->|"05_answer"| ANS["English answer<br/>+ 'ArbZG section 3'"]
    end

    E5["multilingual-e5-base<br/>runs locally"] --> IDX
    E5 --> TOP
    KEY["needs an API key"] -.-> ANS
```

**The line to say out loud:** everything above the answer step is free and
offline. Embeddings run locally through `sentence-transformers`. Only step 5
and the answer grading need a key — which is why retrieval is evaluated
separately, and why retrieval evaluation is graded *first*.

### 2. The confident-wrong failure (the one to draw)

This is the diagram that earns the conversation. The question is the bakery
one: *may one of my staff come in Sunday morning?*

```mermaid
flowchart TD
    Q["Q: may my bakery staff<br/>work Sunday morning?"] --> R{"semantic retrieval<br/>cosine over 82 sections"}

    R -->|"rank 2, cos 0.769"| S9["ArbZG section 9<br/>Sunday work is PROHIBITED"]
    R -->|"ranks 1,3,4,5"| OTH["EntgFG 12, EStG 3b,<br/>ArbZG 13, EntgFG 2"]
    R -.->|"rank 32, cos 0.753<br/>NEVER RETRIEVED"| S10["ArbZG section 10<br/>bakery EXEMPTION"]

    S9 --> PR["prompt: 5 sections<br/>exemption absent"]
    OTH --> PR
    PR --> AN["'No, Sunday work is forbidden'<br/>cites ArbZG section 9"]
    AN --> BAD["fluent + correctly cited + WRONG"]

    S10 -.->|"citation graph:<br/>'Abweichend von section 9'"| FIX["--expand-xref 1<br/>appends it at slot 6"]
    FIX --> PR
```

**Why it matters, in one sentence:** the model was handed a plausible, on-topic
section, so the honest answer from that prompt is wrong — and nothing
downstream can catch it. Not the `sufficient` boolean, because the sections
genuinely look relevant. Not a score threshold, because of diagram 5. **Only
retrieval can fix a retrieval failure**, which is the whole argument for
grading retrieval before answers.

### 3. Why the citation graph works, and why cosine must not order it

The neighbourhood of ArbZG § 9. Note that the section you need has the
**lowest cosine of every candidate** — which is exactly why ranking the graph's
candidates by similarity reproduced the original failure.

```mermaid
flowchart LR
    S10["ArbZG 10 - exemptions<br/>cos 0.753 - THE GOLD"] ==>|"DEROGATION"| S9
    S13["ArbZG 13 - authority<br/>cos 0.766 - already in top-5"] ==>|"derogation"| S9
    S14["ArbZG 14<br/>cos 0.765"] -->|"plain"| S9
    S11["ArbZG 11<br/>cos 0.761"] -->|"plain"| S9
    S15["ArbZG 15"] -->|"plain"| S9
    S22["ArbZG 22 - penalties<br/>cos 0.760"] -.->|"PENALTY - excluded"| S9
    S9(("ArbZG 9<br/>Sunday rest<br/>RETRIEVED at rank 2"))
```

Read it in three beats:

1. **Membership from the graph.** § 9 is retrieved, so everything touching § 9
   becomes a candidate.
2. **Order from the edge *kind*, not from cosine.** Derogations first, plain
   references second, penalties never. Sort by cosine instead and the single
   slot goes to § 14 at 0.765 — the gold § 10 is cut at 0.753.
3. **Penalties are poison.** ArbZG § 22 (*Bußgeldvorschriften*) lists nearly
   every section in the statute under `entgegen`, so it is a neighbour of
   *everything* — 15 edges, the widest fan-out in the corpus — and a penalty
   provision is almost never the answer to a question about what the law
   permits.

German marks this lexically, which is the lucky break that makes the whole
thing cheap: `abweichend von` = derogation (24 occurrences), `entgegen` =
penalty listing (33). No model needed to tell them apart.

### 4. The equal-slots control (the result that isn't the headline)

What actually reaches the prompt under three configs. Comparing against k=5
would be dishonest — the expanded config is handed more sections — so the
comparison that isolates the graph's contribution is **equal slots**.

```text
                 1          2         3         4         5      | 6         7          8
                 ---------- --------- --------- --------- --------+---------- ---------- ----------
k=5              EntgFG 12  ArbZG 9   EStG 3b   ArbZG 13  EntgFG 2|                                  recall 0.909
k=8              EntgFG 12  ArbZG 9   EStG 3b   ArbZG 13  EntgFG 2| ArbZG 14  ArbZG 21a  ArbZG 5     recall 0.909
k=5 +1xref       EntgFG 12  ArbZG 9   EStG 3b   ArbZG 13  EntgFG 2| ArbZG 10                         recall 0.955
                 \______________ identical in all three ________/  \__ ^ GOLD, via the graph
```

**The punchline:** plain k=8 scores *exactly* what k=5 scores. Three more
similarity slots buy nothing at all — and still miss both questions. One slot
spent on the citation graph buys a question. Flat at 0.955 from +1 through +5,
because the derogation tier is ordered first and there is only one derogation
to find.

Two things to add if they're engaged:

- Expansion **appends**, never reallocates. Three questions have their gold at
  rank exactly 5, so spending top-k slots on neighbours would have bought one
  question and lost three. The cost lands on prompt size — a trade a reader can
  judge — rather than on recall, which would have been a silent loss.
- It is still **off by default**: one question out of 22, and the mechanism was
  built after looking at the two failures it addresses.

### 5. Why no confidence threshold can work

The scores for the Chefarzt question (q16), sorted. The correct section is
rank 14.

```text
rank   cosine    section
----   ------    -------------------------------------------
  1    0.8170    ArbZG 14    -+
  2    0.8130    ArbZG 5      |
  3    0.8110    EntgFG 3     |   all eight of these score
  4    0.8100    ArbZG 7      |   as "clearly relevant"
  5    0.8090    EntgFG 9     |
  6    0.8080    ArbZG 3      |
  7    0.8080    ArbZG 19     |
  8    0.8070    ArbZG 6     -+
 ...
 14    0.8023    ArbZG 18    <== THE CORRECT ANSWER
                             0.0147 below rank 1

        |<------- entire usable range: 0.015 -------->|
```

An unrelated law still scores ~0.90 against an arbitrary question. There is no
cut point that separates relevant from irrelevant, so:

- **Confidence cannot come from the score.** It has to come from a model that
  has actually read the sections, reporting in a gradable boolean field
  (`sufficient`) rather than in hedging prose.
- **This is also why raising `k` was useless** in diagram 4. The ranking below
  rank 5 is not carrying usable signal — the scores are noise at this
  resolution.

---

---

## Concepts you must be able to explain cold

Short, correct answers. If you can't say these without hedging, review them.

| Concept | The answer in one breath |
|---|---|
| **Embedding** | Positioning text in a space where distance means semantic similarity, so "wie lange Pause" lands near a § about `Ruhepausen` despite sharing no word. |
| **Cosine similarity** | Angle between two vectors, ignoring magnitude. Normalise at encode time and it's just a dot product. |
| **Why normalise** | Makes cosine == dot product, so search is one matmul, and removes document length from the score. |
| **hit@1** | Fraction of questions where rank 1 is a gold section. Strictest. |
| **recall@k** | Fraction where a gold section appears anywhere in the top k. **The metric that matters here** — a section absent from the prompt cannot be cited at any rank. |
| **MRR** | Mean of 1/(rank of first gold hit), 0 for a miss. Rewards ranking gold near the top without being all-or-nothing like hit@1. |
| **BM25** | Keyword relevance: term frequency, damped, weighted by inverse document frequency, normalised for document length. |
| **RRF** | Reciprocal Rank Fusion — combine rankings by summing 1/(k + rank) per list. Rank-based, so it doesn't need scores on comparable scales. |
| **Why fuse deeper than you return** | A chunk ranked 8th by one method and 2nd by the other should be able to surface; truncating each run to k first makes that impossible. |
| **Chunking tradeoff** | Bigger chunks = more context per hit, less precise retrieval, more prompt budget. Smaller = sharper retrieval, more risk of cutting the answer in half. |
| **Why RAG at all** | Citations, currency, and the ability to refuse. |

---

---

## Numbers to know without looking

**RAG corpus:** 5 statutes · 82 sections · 768-dim vectors · 250 KB index ·
median section 832 chars, p90 2,940 · 25 eval questions, 22 with gold, 3
deliberately out-of-domain.

**RAG retrieval** (`data/index`, semantic, k=5, all 22):

| config | hit@1 | recall | MRR |
|---|---:|---:|---:|
| semantic, full fields | 0.59 | 0.91 | 0.709 |
| semantic, **+1 xref** | 0.59 | **0.955** | 0.717 |
| semantic, k=8 (control) | 0.59 | 0.909 | 0.709 |
| semantic, bare text | 0.45 | 0.73 | 0.558 |
| hybrid (BM25 + semantic) | 0.36 | 0.55 | 0.433 |
| BM25 alone | 0.05 | 0.32 | 0.120 |

Easy tier alone: recall **1.00** — the saturation that motivated the hard tier.
German vs English MRR: 0.740 vs 0.683 across all 22 (was 1.000 vs 0.714 on the
easy tier). BM25 on English questions: **0.021 MRR**.

**Graph:** 127 intra-law edges — 9 derogation, 12 penalty, 106 plain · 16
isolated sections · widest fan-out 15 edges (ArbZG § 22).

**Tests:** 10 grading tests + 29 graph checks, all passing, none needing an API
key or a model.

---

## Weak spots — own them before they're found

Volunteering these reads as judgement, not weakness. Being caught not knowing
them reads as the opposite.

- **The questions are written in-house.** This is the big one. The hard tier
  narrows the bias but can't remove it — the traps were chosen by the same
  person who built the system, so only *imagined* failure modes get tested.
  Real user questions are the one input that can't be faked, and until they
  land every number is an **upper bound**. Say this before they ask.
- **Step 5 has never run against the API.** Prompt assembly is verified with
  `--dry-run`; the request itself is unexercised, because it needs a key.
- **Answer grading is written but blocked.** Mitigation worth describing:
  `grade_answers.py` can't run, so its *logic* is covered by 10 tests over
  hand-written replies, with fixtures for the specific failure modes — a wrong
  figure, a hedged figure, a fabricated `§` id, a negative case answered
  confidently. So when the key arrives, a bad grade means a bad answer, not a
  bad grader.
- **22 questions is small.** A single question moving is ~4.5% of recall. Don't
  oversell any single-question delta — including the xref result.
- **Five statutes only.** Notice periods (§ 622 BGB), dismissal protection
  (KSchG), parental leave (BEEG), maternity protection (MuSchG) are not indexed.
  The eval includes negative cases checking the system admits this rather than
  improvising.
- **Graph depth is 1 on purpose.** Two hops from ArbZG § 3 reaches most of the
  statute. Depth 2 on derogation edges only is untested.

---

## Questions to ask them

Pick the ones that fit the role. These come out of the work, which is what makes
them land.

- How do you evaluate retrieval quality in production — do you have real user
  queries with labelled relevance, or is it still hand-built keys?
- Have you hit the confident-wrong failure mode? What catches it — reranking,
  a verification pass, human review?
- Where do you draw the line on hosted frontier models versus open weights?
  I've been weighing that for the generation step specifically.
- How do you handle corpus currency — re-embedding on source changes, or
  incremental updates?
- For cross-lingual or multilingual corpora, do you index source language or
  translate at ingest?

---

## If you only remember one thing

**RAG:** the eval harness was worth more than the pipeline. It proved hybrid
search hurt, proved the cross-lingual gap was my own question style, and proved
that three extra similarity slots buy nothing while one graph slot buys a
question. Every number I'd have guessed, I'd have guessed wrong.
