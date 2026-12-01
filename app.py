"""Gradio demo for the German labour-law RAG — the portfolio front end.

This is a thin layer. Every decision that matters already lives in steps 1-6;
nothing here re-implements retrieval, prompting, or grading, and the one place
where a second renderer was unavoidable says so in a comment.

Three decisions worth knowing about:

1. THE EVAL IS THE DEMO, NOT THE ANSWER BOX. The honest selling point of this
   project is not that it answers German labour-law questions -- a frontier
   model does that unaided. It is that the answers were *graded*, against a
   hand-built key, and that the grading found reproducible failures. So the
   first tab is all 25 questions with their marks, failures included and
   labelled, and the free-text box comes second.

2. NOTHING HERE SPENDS A STRANGER'S MONEY, OR MINE. Retrieval is free and
   offline, so it always runs. Generation costs a request, so the 25 graded
   answers ship pre-computed (they were already paid for once, and shipping
   them makes the gallery instant and unabusable), and a *novel* question
   generates only if the visitor brings their own key. No key is stored, and
   it is passed as an argument rather than through os.environ -- see
   05_answer.py's _resolve_backend for why that matters with several visitors
   in one process.

3. THE RETRIEVED GERMAN TEXT IS ALWAYS ON SCREEN. This is the safety design,
   not a nicety. README's q16 is a fluent, correctly cited, confidently WRONG
   answer, and no confidence score catches it (notes.md 6: E5 cosines sit in a
   0.05-wide band). The only defence available to a reader is seeing which
   sections were actually in the prompt -- that ArbZG 5 was quoted and 18 was
   never retrieved. An answer shown without its sources would hide exactly the
   failure this project exists to document.

Run it:
    py app.py                       # http://127.0.0.1:7860
    py app.py --share               # temporary public link

Needs `pip install -r requirements.txt`. The corpus and index must already be
built (steps 01-03) -- see deploy/DEPLOY.md, which ships them rather than
rebuilding at boot.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
ANSWER_PY = ROOT / "scripts" / "05_answer.py"
GRADE_PY = ROOT / "eval" / "grade_answers.py"
RUN_FILE = ROOT / "eval" / "runs" / "answers.jsonl"

# The model that produced the shipped gallery answers. Stated, not inferred:
# a visitor should be able to see which model's work they are reading.
GALLERY_MODEL = "gemini-2.5-flash"
LIVE_MODEL = "gemini-2.5-flash"      # default for the bring-your-own-key box


def load_by_path(path: Path, name: str):
    """Import a scripts/NN_*.py module by path.

    The leading digit makes a plain import a syntax error, and loading under a
    different name keeps the module's own main() from firing. Same approach as
    05_answer.py uses for step 4, and grade_answers.py / run_retrieval.py for
    the same reason.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# startup: load everything once, loudly
# --------------------------------------------------------------------------
answer = load_by_path(ANSWER_PY, "answer05")
grade = load_by_path(GRADE_PY, "grade06")
search = answer.load_search()            # step 4, via step 5's loader

# strict=True on purpose: if chunks.jsonl no longer matches the index that was
# built from it, the retrieved sections would not be the ones the vectors
# describe. Failing at boot is far better than serving quietly wrong law.
INDEX = search.load_index(search.INDEX_DIR, strict=True)
GRAPH = search.load_xrefs()
CHUNKS_BY_ID = {c["id"]: c for c in INDEX["chunks"]}


def warm_model() -> None:
    """Force the ~500 MB embedding model to load now, not on first question.

    get_model() caches in a module-level dict and is called lazily from
    embed_query, so without this the first visitor pays ~10s of model load on
    top of their query. On a Space that reads as a broken app.
    """
    try:
        search.embed_query(INDEX, "warmup")
        print("[warm] embedding model ready", file=sys.stderr)
    except SystemExit as exc:            # missing sentence-transformers
        print(f"[warm] embedding model unavailable: {exc}", file=sys.stderr)


def build_gallery() -> tuple[list[dict], dict | None, str | None]:
    """Grade the shipped answers at startup. Returns (entries, summary, error).

    Grades are computed here rather than shipped as a precomputed file, so
    there is exactly one definition of what each metric means -- grade_answer()
    is a pure function with no API, which is what makes that cheap. A second
    baked copy is the kind of silent drift this project keeps warning about.
    """
    if not RUN_FILE.exists():
        return [], None, (f"No shipped answers at `{RUN_FILE.relative_to(ROOT)}`. "
                          f"The gallery needs them; see deploy/DEPLOY.md.")

    questions = grade.load_questions()
    cached = grade.load_run(RUN_FILE)
    # Index the run by qid: the cache key also encodes index/mode/k/model, and
    # the gallery wants "whatever answer we shipped for this question".
    by_qid = {rec["qid"]: rec for rec in cached.values()
              if rec.get("answer") and (rec.get("answer") or {}).get("_usage", {})
              .get("model", rec.get("model")) is not None}

    entries, rows = [], []
    for q in questions:
        rec = by_qid.get(q["qid"])
        if rec is None or not rec.get("answer"):
            continue
        g = grade.grade_answer(q, rec["answer"], [h["id"] for h in rec["retrieved"]])
        entries.append({"q": q, "rec": rec, "grade": g})
        rows.append(g)

    summary = grade.summarise(rows) if rows else None
    return entries, summary, None


GALLERY, SUMMARY, GALLERY_ERROR = build_gallery()
GALLERY_BY_QID = {e["q"]["qid"]: e for e in GALLERY}


# --------------------------------------------------------------------------
# the three failures, explained
# --------------------------------------------------------------------------
# Hand-written because the interesting part is the *mechanism*, which no metric
# in the harness records. These are the questions the project was built to find
# and they deserve prose, not a red cell in a table.
CALLOUTS = {
    "q16": (
        "**This is the project's worst failure, and it looks like a success.** "
        "ArbZG § 18 (*Nichtanwendung des Gesetzes*) exempts *Chefärzte* from the "
        "Act entirely, so the 8/10-hour cap never bound him and there is nothing "
        "to intervene in. § 18 was **never retrieved** — its title contains "
        "neither *Arbeitszeit* nor *Chefarzt* nor *Stunden*, so every key noun in "
        "the question points away from it. What retrieval returned instead (§§ 5, "
        "7 on rest periods) *looks like it applies*, and the model reasoned "
        "correctly from it to a confidently wrong conclusion: fluent, five "
        "citations, `sufficient: true`. No confidence score catches this — and "
        "cross-reference expansion cannot either, because § 18 is an isolated "
        "node (both its references point at other statutes). A *Nichtanwendung* "
        "provision never names the statute it disapplies."
    ),
    "q19": (
        "**Predicted to fail confidently; it refused instead — and that is the "
        "more interesting result.** ArbZG § 10(3) is the only place the bakery "
        "carve-out exists (*abweichend von § 9 … in Bäckereien … bis zu drei "
        "Stunden*) and it was never retrieved. But what retrieval *did* return "
        "was § 9, the Sunday **prohibition** — and a prohibition, in answer to a "
        "question about an exception, reads as incomplete. So the model balked. "
        "Compare q16, where the retrieved rule merely *appeared to apply* and "
        "gave it nothing to balk at. Confident failure needs an absence the "
        "context cannot reveal — a sharper claim than 'derogations fail', and one "
        "only the live run could have produced."
    ),
    "q17": (
        "**Marked wrong; arguably right.** The key says answerable, the model "
        "said no — but its reasoning is sound: it was given BUrlG § 4 (full "
        "entitlement after six months) and not the § 5 that actually answers the "
        "question (a twelfth per full month during the *Wartezeit*), and it "
        "**named § 5 as the gap**. Refusing on an incomplete prompt is exactly "
        "what the system prompt asks for. So this is a retrieval failure being "
        "charged to the generator, and it exposes an ambiguity the harness never "
        "had to face: is `sufficient` graded against the corpus, or against the "
        "five sections retrieved? notes.md §11 assumed the corpus without "
        "noticing there was a choice."
    ),
}


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
def sec_heading(chunk: dict) -> str:
    """'ArbZG § 3 — Arbeitszeit der Arbeitnehmer', from the chunk record."""
    law = chunk.get("law", "?")
    section = chunk.get("section", "")
    title = chunk.get("title", "")
    return f"{law} {section} — {title}".strip(" —")


def render_hits(hits: list[dict]) -> str:
    """The retrieved sections, in full German, with rank, score and source.

    Full text rather than a snippet: this is the panel that lets a reader catch
    a q16, and a truncated quote is exactly where the decisive Absatz hides.
    """
    if not hits:
        return "_No sections retrieved._"

    out = [f"**{len(hits)} sections in the prompt**, best first. "
           f"The German is the legally current wording and is what was indexed; "
           f"the English answer is a translation (notes.md §8).\n"]
    for h in hits:
        # expand_xref appends beyond the primary run, tagging each with the §
        # that reached it and the edge kind. Worth surfacing: edge *kind* is
        # what made expansion work at all -- ranking the graph's suggestions by
        # cosine reproduced the original failure exactly (notes.md §12).
        via = (f" · _{h.get('via_kind', 'xref')} from {h['via']}_"
               if h.get("via") else "")
        out.append(f"#### {h['rank']}. {sec_heading(h)}  \n"
                   f"`{h['id']}` · cosine **{h['score']:.3f}**{via} · "
                   f"[gesetze-im-internet.de]({h.get('source_url', '')})\n")
        out.append("> " + (h.get("text") or "").replace("\n", "\n> ") + "\n")
    return "\n".join(out)


def render_answer(data: dict, hits: list[dict]) -> str:
    """Markdown twin of 05_answer.py's format_answer().

    A second renderer, which this project usually refuses -- but that one
    writes for a terminal and this one for a browser, and the duplication is
    presentation only. Its *precedence decisions* are the load-bearing part and
    are mirrored exactly: the not-covered caveat leads so it cannot be skimmed
    past, conflict is surfaced when non-null, and a citation naming a section
    that was never retrieved is flagged loudly instead of printed as a dead
    link. Change one, change the other.
    """
    out = []
    if not data.get("sufficient"):
        out.append("> ### ⚠ Not covered by the retrieved sections\n>\n"
                   "> The model was asked to refuse rather than guess when the "
                   "sections it was given do not answer the question. This is a "
                   "correct outcome, not an error.\n")
    out.append(data.get("answer") or "_(no answer text)_")

    if data.get("conflict"):
        out.append(f"\n**Conflict between sections.** {data['conflict']}")

    by_id = {h["id"]: h for h in hits}
    cites = data.get("citations") or []
    if cites:
        out.append("\n**Cited**\n")
        for c in cites:
            h = by_id.get(c["id"])
            if h is None:
                # Never observed in 25 answers (0 fabricated citations), but if
                # it ever happens it must be impossible to miss.
                out.append(f"- 🚨 **`{c['id']}` was never retrieved** — "
                           f"fabricated citation. {c.get('why', '')}")
                continue
            out.append(f"- **{c.get('cite', c['id'])}** "
                       f"(hit {h['rank']}) — {c.get('why', '')}  \n"
                       f"  [{h['id']}]({h.get('source_url', '')})")

    u = data.get("_usage")
    if u:
        out.append(f"\n<sub>{u.get('model', '?')} · "
                   f"{u.get('input_tokens', 0):,} in / "
                   f"{u.get('output_tokens', 0):,} out tokens</sub>")
    return "\n".join(out)


def render_grade(g: dict, q: dict) -> str:
    """The mark for one gallery answer, and what the key expected."""
    def pct(v):
        return "n/a" if v is None else f"{v:.2f}"

    verdict = "✅ correct" if g["sufficient_correct"] else "❌ **wrong**"
    kind = "answerable" if q["answerable"] else "out of corpus (negative case)"
    rows = [
        f"| `sufficient` | said **{str(g['sufficient']).lower()}**, key says "
        f"**{str(q['answerable']).lower()}** | {verdict} |",
        f"| citation recall | {pct(g['citation_recall'])} | "
        f"gold: {', '.join(f'`{x}`' for x in g['gold']) or '—'} |",
        f"| citation precision | {pct(g['citation_precision'])} | "
        f"cited: {', '.join(f'`{x}`' for x in g['cited']) or '—'} |",
        f"| verbatim figures | {'✅ ok' if g['figures_ok'] else '❌ missing'} | "
        f"{g['missing_figures'] or '—'} |",
        f"| fabricated citations | {len(g['fabricated'])} | "
        f"{g['fabricated'] or '—'} |",
    ]
    head = (f"**{q['qid']}** · {q['lang']} · {q.get('provenance', '?')} · {kind}\n\n"
            f"| metric | value | |\n|---|---|---|\n")
    return head + "\n".join(rows)


def gallery_table() -> list[list]:
    """All 25 at a glance. Deliberately shows the failures in the same table."""
    rows = []
    for e in GALLERY:
        g, q = e["grade"], e["q"]
        rows.append([
            q["qid"],
            q["lang"],
            "hard" if q.get("provenance") == "invented-hard" else "easy",
            "yes" if q["answerable"] else "no",
            "OK" if g["sufficient_correct"] else "XX",
            "n/a" if g["citation_recall"] is None else f"{g['citation_recall']:.2f}",
            "n/a" if g["citation_precision"] is None else f"{g['citation_precision']:.2f}",
            q["question"][:70] + ("…" if len(q["question"]) > 70 else ""),
        ])
    return rows


def summary_markdown() -> str:
    if GALLERY_ERROR:
        return f"⚠ {GALLERY_ERROR}"
    if not SUMMARY:
        return "_No graded answers._"

    def pct(v):
        return "n/a" if v is None else f"{v:.2f}"

    s = SUMMARY
    return (
        f"### {s['n']} questions, graded · `{GALLERY_MODEL}` · semantic, k=5\n\n"
        f"| metric | value |\n|---|---:|\n"
        f"| sufficient accuracy | **{pct(s['sufficient_acc'])}** |\n"
        f"| &nbsp;&nbsp;↳ answerable | {pct(s['sufficient_acc_answerable'])} |\n"
        f"| &nbsp;&nbsp;↳ negative (out of corpus) | "
        f"**{pct(s['sufficient_acc_negative'])}** |\n"
        f"| citation recall | {pct(s['citation_recall'])} |\n"
        f"| citation precision | {pct(s['citation_precision'])} |\n"
        f"| verbatim figures ok | {pct(s['figures_ok'])} |\n"
        f"| fabricated citations | **{s['fabricated_total']}** |\n\n"
        f"**All three failures are retrieval failures.** The generator cited "
        f"nothing it was not given and misquoted no figure across "
        f"{s['n']} answers; every lost mark traces to a section that never "
        f"reached the prompt. That is the most useful thing this eval "
        f"established, and it says the next work is retrieval, not prompting."
    )


def show_gallery_entry(label: str):
    """Detail view for one shipped answer: question, mark, answer, sources."""
    qid = (label or "").split(" ", 1)[0]
    e = GALLERY_BY_QID.get(qid)
    if e is None:
        return "_Pick a question._", "", ""

    q, rec, g = e["q"], e["rec"], e["grade"]
    # The shipped record stores retrieved ids + rank + score, not the chunk
    # text; rehydrate from the index so the sources panel can show the German.
    hits = [dict(CHUNKS_BY_ID[h["id"]], rank=h["rank"], score=h["score"])
            for h in rec["retrieved"] if h["id"] in CHUNKS_BY_ID]

    header = f"### {q['question']}\n\n" + render_grade(g, q)
    if qid in CALLOUTS:
        header += f"\n\n---\n\n{CALLOUTS[qid]}"
    if q.get("note"):
        header += (f"\n\n<details><summary>What the answer key says</summary>\n\n"
                   f"{q['note']}\n\n</details>")
    return header, render_answer(rec["answer"], hits), render_hits(hits)


def ask_live(question: str, k: int, mode: str, expand: bool,
             api_key: str, model: str):
    """Retrieve (always, free) and generate (only with a visitor's own key)."""
    question = (question or "").strip()
    if not question:
        return "_Type a question above._", ""

    try:
        hits = search.search(INDEX, question, k=int(k), mode=mode,
                             expand_xref=1 if expand else 0, graph=GRAPH)
    except SystemExit as exc:                 # missing dependency, bad mode
        return f"**Retrieval failed.** {exc}", ""
    if not hits:
        # Not an error, and worth explaining rather than shrugging at: BM25
        # returning nothing for an English question IS the finding (an English
        # question shares almost no tokens with German statute text, and
        # compounding finishes the job -- "Ruhepausen" does not match "Pause").
        extra = ("\n\nThis is the documented result, not a glitch: BM25 scores "
                 "**0.021 MRR** on English questions here. Lexical search cannot "
                 "cross languages, and German compounding means it often cannot "
                 "match within one either. Switch back to `semantic`."
                 if mode in ("bm25", "hybrid") else "")
        return f"**No sections retrieved.**{extra}", ""

    sources = render_hits(hits)

    if not (api_key or "").strip():
        return ("### Retrieval only\n\n"
                "The sections on the right are what a generated answer would be "
                "built from — that step is the only one that costs a request, so "
                "it needs your own key. Paste a free "
                "[Google AI Studio](https://aistudio.google.com/apikey) key above "
                "and ask again.\n\n"
                "Or open the **25-question eval** tab, where 25 real answers ship "
                "with the demo, already graded.", sources)

    prompt = answer.build_prompt(question, hits)
    try:
        data = answer.ask_openai_compatible(
            prompt, model=(model or LIVE_MODEL).strip(),
            backend="gemini", api_key=api_key.strip())
    except SystemExit as exc:
        # SystemExit carries the provider's own message (401, 429, schema
        # refusal). Show it: "it broke" is useless, "rate limited" is not.
        return f"**Generation failed.** {exc}", sources
    return render_answer(data, hits), sources


# --------------------------------------------------------------------------
# prose
# --------------------------------------------------------------------------
BANNER = """
# German Labour Law RAG

Question answering over five German labour-law statutes — **82 sections** of
ArbZG, MiLoG, BUrlG, EntgFG and EStG § 3b. Ask in German or English; it answers
in English and cites the § it used.

A **learning project, written to be read.** The repository's `notes.md` is the
real document: ~1,000 lines on why each decision went the way it did. This demo
exists to show the *evaluation*, including the failures.

> **Not legal advice.** The German text is the legally current wording and is
> what was indexed; the English is a translation produced for the reader. One
> of the 25 graded answers below is **confidently and fluently wrong** — that is
> the point of showing you the grades.
"""

BROKEN = """
## What's broken, and why that's the interesting part

Four findings that cost real debugging. All of them are in `notes.md` in full.

### Derogation sections are unreachable
ArbZG § 10 (*"Abweichend von § 9 dürfen Arbeitnehmer … in Bäckereien …"*) and
§ 18 (*"Dieses Gesetz ist nicht anzuwenden auf …"*) never restate their own
subject, so there is nothing topical to match — and the § they override is a
near-perfect match that crowds them out. Worse, **16 of 82 sections are
isolated nodes** in the citation graph: a *Nichtanwendung* provision never
names the statute it disapplies, so there is no edge to walk and cross-reference
expansion cannot rescue them. This is the cause of two of the three failures.

### Hybrid retrieval *hurts*
Fusing BM25 into semantic search drops recall@5 from **0.91 to 0.55**. BM25
alone scores 0.021 MRR on English questions: an English question shares almost
no tokens with German statute text (*"vacation days"* vs *Urlaub*/*Werktage*),
and German compounding finishes the job (*Ruhepausen* does not match *Pause*).
Try `bm25` in the mode selector and watch it fail.

### The cross-lingual penalty was mostly self-inflicted
On the easy tier, German MRR 1.000 vs English 0.714 looked damning. Across all
22 with gold: **0.740 vs 0.683**. The German questions were paraphrases of the
statute. The embedding model was never the bottleneck — question style was.

### A saturated metric measures nothing
The first 13 questions scored **recall@5 = 1.00**, because questions written
in-house accidentally reuse the statute's own vocabulary. 12 harder questions
deliberately avoid it, broke the ceiling, and found the two retrieval bugs
above. But `invented-hard` turned out not to be a difficulty *ordering* either:
it mixes vocabulary-hard, out-of-corpus (easy, if refusal works) and
structurally hard questions, and only the last kind is hard for the reason the
tier was built.

### Known limits
The questions are **written in-house**, so every number is an upper bound — the
traps were chosen by the same person who built the system, and only imagined
failure modes get tested. The answer-side numbers are **one model, one run**:
nothing yet separates "this system answers well" from "this model answers
well". Five statutes only — notice periods (§ 622 BGB), dismissal protection
(KSchG), parental leave (BEEG) and maternity protection (MuSchG) are **not**
indexed, and the eval includes negative cases checking that the system admits
this rather than improvising. It gets those right 4 times out of 4.
"""


def build_ui() -> "gr.Blocks":
    choices = [f"{e['q']['qid']}  {'❌' if not e['grade']['sufficient_correct'] else '  '}"
               f"  {e['q']['question'][:60]}" for e in GALLERY]

    # Gradio 6 moved `theme` from the Blocks constructor to launch().
    with gr.Blocks(title="German Labour Law RAG") as demo:
        gr.Markdown(BANNER)

        with gr.Tab("The 25-question eval"):
            gr.Markdown(summary_markdown())
            gr.Markdown(
                "Every answer below was produced by a real model and graded "
                "against a hand-built key. **Rows marked `XX` are failures, and "
                "they are the ones worth reading.**"
            )
            gr.Dataframe(
                value=gallery_table(),
                headers=["qid", "lang", "tier", "answerable",
                         "suff", "cit.rec", "cit.prec", "question"],
                interactive=False,
                wrap=True,
            )
            picker = gr.Dropdown(choices=choices, label="Read one in full",
                                 value=choices[0] if choices else None)
            g_head = gr.Markdown()
            with gr.Row():
                g_answer = gr.Markdown(label="Answer")
                g_sources = gr.Markdown(label="Sections in the prompt")
            picker.change(show_gallery_entry, picker, [g_head, g_answer, g_sources])
            if choices:
                demo.load(show_gallery_entry, picker, [g_head, g_answer, g_sources])

        with gr.Tab("Ask it yourself"):
            gr.Markdown(
                "**Retrieval is free and runs offline**, so it always works: ask "
                "anything and see which German sections the system would put in "
                "the prompt. Generating an English answer costs a request, so it "
                "uses *your* key — nothing is stored, and it is passed per-call "
                "rather than through the environment."
            )
            with gr.Row():
                q_box = gr.Textbox(label="Question (German or English)", scale=4,
                                   placeholder="Wie lange Pause bei acht Stunden?")
                ask_btn = gr.Button("Ask", variant="primary", scale=1)
            with gr.Accordion("Retrieval settings and key", open=False):
                with gr.Row():
                    k_slider = gr.Slider(1, 10, value=5, step=1,
                                         label="sections in the prompt (k)")
                    mode_radio = gr.Radio(["semantic", "bm25", "hybrid"],
                                          value="semantic", label="mode")
                xref_box = gr.Checkbox(
                    False, label="expand via citation graph (step 2b) — "
                                 "recall 0.91 → 0.955, off by default")
                with gr.Row():
                    key_box = gr.Textbox(label="Gemini API key (optional)",
                                         type="password", scale=3,
                                         placeholder="free, no card: aistudio.google.com/apikey")
                    model_box = gr.Textbox(value=LIVE_MODEL, label="model", scale=2)
            with gr.Row():
                l_answer = gr.Markdown()
                l_sources = gr.Markdown()

            inputs = [q_box, k_slider, mode_radio, xref_box, key_box, model_box]
            ask_btn.click(ask_live, inputs, [l_answer, l_sources])
            q_box.submit(ask_live, inputs, [l_answer, l_sources])

            gr.Examples(
                examples=[
                    ["How long a break do I get on an eight hour day?"],
                    ["Sind Zuschlaege fuer Nachtarbeit steuerfrei?"],
                    ["Unser Chefarzt haengt regelmaessig 14 Stunden am Stueck in "
                     "der Klinik. Muessen wir als Verwaltung da eingreifen?"],
                    ["My wife is due in April. How much leave can I take once the "
                     "baby arrives, and is my job safe while I am away?"],
                ],
                inputs=q_box,
                label="Try: a plain one, a German one, the q16 trap, "
                      "and one the corpus cannot answer",
            )

        with gr.Tab("What's broken"):
            gr.Markdown(BROKEN)

    return demo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--share", action="store_true",
                    help="create a temporary public gradio link")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-warm", action="store_true",
                    help="skip the startup model load (faster boot, slow first query)")
    args = ap.parse_args()

    print(f"[boot] {len(INDEX['chunks'])} sections, "
          f"{len(GALLERY)} graded answers", file=sys.stderr)
    if GALLERY_ERROR:
        print(f"[boot] {GALLERY_ERROR}", file=sys.stderr)
    if not args.no_warm:
        warm_model()

    build_ui().queue().launch(share=args.share, server_port=args.port,
                              theme=gr.themes.Soft())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
