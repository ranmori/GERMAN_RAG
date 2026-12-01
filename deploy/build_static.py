"""Bake the graded eval into one self-contained HTML page.

Why this exists: new Gradio Spaces require an HF PRO subscription, but *static*
Spaces are free. The Gradio app's centrepiece -- the 25-question eval -- is pure
precomputed data, so it loses nothing by going static. Only the free-text box
genuinely needs a Python process, because an arbitrary question needs the
500 MB embedding model.

What is deliberately NOT faked: there is no client-side search. A lexical
JS index would be easy and would contradict the project's own finding (BM25
scores 0.021 MRR on English questions here -- notes.md 6). The page says live
retrieval needs the local app, and links to it.

Grades are recomputed here from questions.jsonl + answers.jsonl via
grade_answer(), the same pure function the eval and app.py use, so the page
cannot drift from the committed numbers.

    py deploy/build_static.py                 # -> deploy/static/index.html
    py deploy/build_static.py --open          # and open it in a browser
"""
import argparse
import importlib.util
import json
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "deploy" / "static" / "index.html"


def load_by_path(path: Path, name: str):
    """Import a NN_*.py module by path; see app.py for why."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def collect() -> dict:
    """Everything the page needs, graded, as one JSON-able dict."""
    answer = load_by_path(ROOT / "scripts" / "05_answer.py", "answer05")
    grade = load_by_path(ROOT / "eval" / "grade_answers.py", "grade06")
    search = answer.load_search()

    index = search.load_index(search.INDEX_DIR, strict=True)
    chunks = {c["id"]: c for c in index["chunks"]}

    run_file = ROOT / "eval" / "runs" / "answers.jsonl"
    if not run_file.exists():
        raise SystemExit(f"no graded run at {run_file}\n"
                         f"  run the eval first (see README)")

    questions = grade.load_questions()
    by_qid = {r["qid"]: r for r in grade.load_run(run_file).values()
              if r.get("answer")}

    entries, rows, needed = [], [], set()
    for q in questions:
        rec = by_qid.get(q["qid"])
        if rec is None:
            continue
        g = grade.grade_answer(q, rec["answer"], [h["id"] for h in rec["retrieved"]])
        rows.append(g)
        needed.update(h["id"] for h in rec["retrieved"])

        # `sufficient_correct` alone is the WRONG verdict for this page. q16 is
        # the project's worst failure and it passes that check: it said
        # "sufficient" about an answerable question, so the boolean agrees with
        # the key -- while citing none of the controlling law and getting the
        # answer backwards. Badging it OK would contradict the whole point.
        #
        # So a row fails if the sufficiency call was wrong, OR if an *answerable*
        # question with a gold section cited none of it. The answerable guard
        # matters: q09 is a correct refusal with recall 0.00, because it rightly
        # cited nothing at all, and that is a pass.
        recall = g["citation_recall"] or 0.0
        missed_gold = bool(q["answerable"] and g["gold"] and recall == 0.0)
        failed = (not g["sufficient_correct"]) or missed_gold
        why = ("wrong sufficiency call" if not g["sufficient_correct"]
               else "gold section never cited" if missed_gold else "")

        entries.append({
            "qid": q["qid"],
            "lang": q["lang"],
            "tier": "hard" if q.get("provenance") == "invented-hard" else "easy",
            "answerable": q["answerable"],
            "question": q["question"],
            "note": q.get("note", ""),
            "grade": {
                "ok": not failed,
                "why": why,
                "suff_ok": g["sufficient_correct"],
                "sufficient": g["sufficient"],
                "recall": g["citation_recall"],
                "precision": g["citation_precision"],
                "figures_ok": g["figures_ok"],
                "missing_figures": g["missing_figures"],
                "fabricated": g["fabricated"],
                "gold": g["gold"],
                "cited": g["cited"],
            },
            "answer": {
                "sufficient": rec["answer"].get("sufficient"),
                "text": rec["answer"].get("answer") or "",
                "citations": rec["answer"].get("citations") or [],
                "conflict": rec["answer"].get("conflict"),
                "usage": rec["answer"].get("_usage") or {},
            },
            "retrieved": [{"id": h["id"], "rank": h["rank"],
                           "score": round(h["score"], 4)}
                          for h in rec["retrieved"]],
        })

    # Only the sections that were actually retrieved somewhere, to keep the
    # page small -- in practice most of the 82, but no reason to ship the rest.
    sections = {cid: {"id": cid,
                      "law": chunks[cid].get("law", ""),
                      "section": chunks[cid].get("section", ""),
                      "title": chunks[cid].get("title", ""),
                      "text": chunks[cid].get("text", ""),
                      "url": chunks[cid].get("source_url", "")}
                for cid in sorted(needed) if cid in chunks}

    return {
        "model": "gemini-2.5-flash",
        "summary": grade.summarise(rows),
        "entries": entries,
        "sections": sections,
        "corpus": {"sections": len(index["chunks"])},
        # For the live box. SYSTEM and SCHEMA are taken from 05_answer.py
        # rather than restated, so the browser sends the same prompt and
        # enforces the same reply shape as the eval did -- the page quotes
        # measured numbers, so it has to BE the measured system. query_prefix
        # comes from the index metadata for the same reason step 4 reads it
        # there: a second definition is how it silently drifts.
        "live": {
            "system": answer.SYSTEM,
            "schema": answer.SCHEMA,
            "query_prefix": index["meta"].get("query_prefix", ""),
            "model": "gemini-2.5-flash",
            "max_tokens": answer.MAX_TOKENS_OPENAI,
            "k_default": 5,
        },
    }


def emit_corpus(out_dir: Path) -> tuple[int, int]:
    """Write corpus.json + vectors.bin for the live box.

    Separate files, not inlined: a visitor who only reads the eval should not
    download the whole corpus and index, and the browser caches these two
    independently of the page.

    vectors.bin is the raw float32 matrix in row order, exactly as
    vectors.npy holds it -- already L2-normalised by step 03, so the browser's
    dot product is cosine with no further work.
    """
    answer = load_by_path(ROOT / "scripts" / "05_answer.py", "answer05b")
    search = answer.load_search()
    index = search.load_index(search.INDEX_DIR, strict=True)
    vectors = search.load_vectors(index)

    import numpy as np
    vec = np.ascontiguousarray(vectors, dtype="<f4")    # little-endian f32
    (out_dir / "vectors.bin").write_bytes(vec.tobytes())

    # Full records: build_prompt needs law_title and source_url, which the
    # gallery's trimmed section dict does not carry.
    corpus = {
        "dim": int(vec.shape[1]),
        "ids": [c["id"] for c in index["chunks"]],
        "sections": {c["id"]: {"id": c["id"], "law": c.get("law", ""),
                               "law_title": c.get("law_title", ""),
                               "section": c.get("section", ""),
                               "title": c.get("title", ""),
                               "text": c.get("text", ""),
                               "source_url": c.get("source_url", "")}
                     for c in index["chunks"]},
    }
    (out_dir / "corpus.json").write_text(
        json.dumps(corpus, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return len(corpus["ids"]), vec.nbytes


# The three failures, in prose. The mechanism is the interesting part and no
# metric records it. Kept in sync with app.py's CALLOUTS by hand -- if you
# change one, change the other.
CALLOUTS = {
    "q16": (
        "<strong>The project's worst failure, and it looks like a success.</strong> "
        "ArbZG § 18 (<em>Nichtanwendung des Gesetzes</em>) exempts <em>Chefärzte</em> "
        "from the Act entirely, so the 8/10-hour cap never bound him and there was "
        "nothing to intervene in. § 18 was <strong>never retrieved</strong> — its "
        "title contains neither <em>Arbeitszeit</em> nor <em>Chefarzt</em> nor "
        "<em>Stunden</em>, so every key noun in the question points away from it. "
        "What retrieval returned instead (§§ 5, 7, on rest periods) <em>looks like "
        "it applies</em>, and the model reasoned correctly from it to a confidently "
        "wrong conclusion: fluent, five citations, <code>sufficient: true</code>. "
        "No confidence score catches this, and cross-reference expansion cannot "
        "either — § 18 is an isolated node, because a <em>Nichtanwendung</em> "
        "provision never names the statute it disapplies."
    ),
    "q19": (
        "<strong>Predicted to fail confidently; it refused instead — the more "
        "interesting result.</strong> ArbZG § 10(3) is the only place the bakery "
        "carve-out exists (<em>abweichend von § 9 … in Bäckereien … bis zu drei "
        "Stunden</em>) and it was never retrieved. But what retrieval "
        "<em>did</em> return was § 9, the Sunday <strong>prohibition</strong> — and "
        "a prohibition, in answer to a question about an exception, reads as "
        "incomplete. So the model balked. Compare q16, where the retrieved rule "
        "merely <em>appeared to apply</em> and gave it nothing to balk at. "
        "Confident failure needs an absence the context cannot reveal."
    ),
    "q17": (
        "<strong>Marked wrong; arguably right.</strong> The key says answerable, the "
        "model said no — but its reasoning is sound. It was given BUrlG § 4 (full "
        "entitlement after six months) and not the § 5 that actually answers the "
        "question (a twelfth per full month during the <em>Wartezeit</em>), and it "
        "<strong>named § 5 as the gap</strong>. Refusing on an incomplete prompt is "
        "exactly what the system prompt asks for. So a retrieval failure is being "
        "charged to the generator, and it exposes an ambiguity the harness never "
        "had to face: is <code>sufficient</code> graded against the corpus, or "
        "against the five sections retrieved?"
    ),
}

def write_prompt_fixture() -> int:
    """Python's exact build_prompt() output for every eval question.

    search.js reimplements build_prompt in JS because the browser must build
    prompts for arbitrary queries, and a second implementation is exactly the
    drift this project keeps warning about. The guard is this fixture:
    deploy/test_search.mjs loads the real search.js and asserts byte equality
    against these, so changing the Python breaks the test rather than silently
    making the live box a different system from the graded one.

    Written to deploy/, NOT deploy/static/ -- everything in static/ is uploaded
    to the Space, and this is a dev artefact.
    """
    answer = load_by_path(ROOT / "scripts" / "05_answer.py", "answer05c")
    grade = load_by_path(ROOT / "eval" / "grade_answers.py", "grade06c")
    search = answer.load_search()
    index = search.load_index(search.INDEX_DIR, strict=True)
    by_id = {c["id"]: c for c in index["chunks"]}

    run_file = ROOT / "eval" / "runs" / "answers.jsonl"
    run = {r["qid"]: r for r in grade.load_run(run_file).values() if r.get("answer")}

    cases = []
    for q in grade.load_questions():
        rec = run.get(q["qid"])
        if rec is None:
            continue
        hits = [dict(by_id[h["id"]], rank=h["rank"], score=h["score"])
                for h in rec["retrieved"] if h["id"] in by_id]
        cases.append({"qid": q["qid"], "question": q["question"], "hits": hits,
                      "expected": answer.build_prompt(q["question"], hits)})

    # Reference query vectors + Python's top-5, so the test can also exercise
    # the parts of search.js that the prompt check does not touch: reading
    # vectors.bin as float32, and the topK arithmetic. The embedding model
    # itself is verified separately (fp16 vs Python: cosine 1.00000).
    probes = []
    for q in ["How long a break do I get on an eight hour day?",
              "Sind Zuschlaege fuer Nachtarbeit steuerfrei?",
              "Unser Chefarzt haengt regelmaessig 14 Stunden am Stueck in der Klinik."]:
        vec = search.embed_query(index, q)
        hits = search.search(index, q, k=5, mode="semantic")
        probes.append({"q": q,
                       "vec": [float(x) for x in vec],
                       "top5": [{"id": h["id"], "score": float(h["score"])} for h in hits]})

    out = ROOT / "deploy" / "_prompts.json"
    out.write_text(json.dumps({"cases": cases, "probes": probes}, ensure_ascii=False),
                   encoding="utf-8")
    return len(cases)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>German Labour Law RAG — the eval</title>
<meta name="description" content="RAG over five German labour-law statutes, with its own 25-question evaluation: grades, failures and why they happen.">
<style>
  :root {
    --bg: #fbfbfa; --panel: #ffffff; --ink: #1a1a19; --muted: #5f5f5c;
    --line: #e3e3e0; --accent: #3b4a9e; --accent-soft: #eef0fa;
    --ok: #1f6f43; --ok-soft: #e8f4ec; --bad: #a32020; --bad-soft: #fbecec;
    --warn: #8a5a00; --warn-soft: #fdf3e2; --quote: #f6f6f4;
    --radius: 10px;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #16171a; --panel: #1e2024; --ink: #e9e9e6; --muted: #a0a09c;
      --line: #32343a; --accent: #9aa8ef; --accent-soft: #22263a;
      --ok: #6ed49b; --ok-soft: #16281e; --bad: #f4918e; --bad-soft: #2c1a1a;
      --warn: #e5b765; --warn-soft: #2a2117; --quote: #191b1f;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--ink);
    font: 16px/1.65 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
          "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 0 20px; }
  a { color: var(--accent); }
  code, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.88em; }
  header { border-bottom: 1px solid var(--line); padding: 48px 0 32px; }
  h1 { font-size: clamp(1.7rem, 4vw, 2.4rem); line-height: 1.2; margin: 0 0 12px; }
  .lede { font-size: 1.08rem; color: var(--muted); max-width: 70ch; margin: 0 0 18px; }
  .note {
    border-left: 3px solid var(--warn); background: var(--warn-soft);
    padding: 12px 16px; border-radius: 0 var(--radius) var(--radius) 0;
    max-width: 78ch; font-size: 0.95rem;
  }
  .cards { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    margin: 28px 0 8px; }
  .card { background: var(--panel); border: 1px solid var(--line);
    border-radius: var(--radius); padding: 14px 16px; }
  .card .v { font-size: 1.6rem; font-weight: 650; letter-spacing: -0.01em; }
  .card .k { font-size: 0.8rem; color: var(--muted); text-transform: uppercase;
    letter-spacing: 0.04em; margin-top: 2px; }
  .card.good .v { color: var(--ok); }
  h2 { font-size: 1.35rem; margin: 48px 0 6px; }
  h3 { font-size: 1.05rem; margin: 28px 0 6px; }
  .sub { color: var(--muted); margin: 0 0 18px; max-width: 76ch; }
  .layout { display: grid; gap: 20px; grid-template-columns: 320px 1fr; align-items: start; }
  @media (max-width: 860px) { .layout { grid-template-columns: 1fr; } }
  .qlist { border: 1px solid var(--line); border-radius: var(--radius);
    background: var(--panel); overflow: hidden; max-height: 70vh; overflow-y: auto; }
  .qbtn { display: block; width: 100%; text-align: left; background: none;
    border: 0; border-bottom: 1px solid var(--line); padding: 10px 12px;
    cursor: pointer; color: var(--ink); font: inherit; font-size: 0.9rem; }
  .qbtn:last-child { border-bottom: 0; }
  .qbtn:hover, .qbtn:focus-visible { background: var(--accent-soft); outline: none; }
  .qbtn[aria-current="true"] { background: var(--accent-soft);
    box-shadow: inset 3px 0 0 var(--accent); }
  .qbtn .row1 { display: flex; gap: 8px; align-items: center; margin-bottom: 2px; }
  .qbtn .txt { color: var(--muted); font-size: 0.85rem; display: block;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .pill { font-size: 0.7rem; font-weight: 650; padding: 1px 7px; border-radius: 99px;
    border: 1px solid transparent; letter-spacing: 0.02em; }
  .pill.ok { background: var(--ok-soft); color: var(--ok); }
  .pill.bad { background: var(--bad-soft); color: var(--bad); }
  .pill.n { background: var(--quote); color: var(--muted); border-color: var(--line); }
  .detail { background: var(--panel); border: 1px solid var(--line);
    border-radius: var(--radius); padding: 22px 24px; }
  .detail h3:first-child { margin-top: 0; }
  .qtext { font-size: 1.12rem; font-weight: 600; line-height: 1.45; margin: 0 0 16px; }
  table.grade { width: 100%; border-collapse: collapse; font-size: 0.9rem; margin: 0 0 8px; }
  table.grade td { padding: 6px 8px; border-top: 1px solid var(--line); vertical-align: top; }
  table.grade td:first-child { color: var(--muted); width: 36%; }
  .callout { border-left: 3px solid var(--bad); background: var(--bad-soft);
    padding: 14px 16px; border-radius: 0 var(--radius) var(--radius) 0; margin: 18px 0; }
  .callout.soft { border-left-color: var(--warn); background: var(--warn-soft); }
  .answer { border-left: 3px solid var(--line); padding-left: 16px; margin: 6px 0 18px;
    white-space: pre-wrap; }
  .refused { border-left: 3px solid var(--warn); background: var(--warn-soft);
    padding: 12px 16px; border-radius: 0 var(--radius) var(--radius) 0; margin: 0 0 12px;
    font-size: 0.95rem; }
  ul.cites { list-style: none; padding: 0; margin: 0 0 18px; }
  ul.cites li { border-top: 1px solid var(--line); padding: 8px 0; font-size: 0.93rem; }
  .sec { border: 1px solid var(--line); border-radius: var(--radius);
    margin: 10px 0; overflow: hidden; }
  .sec > summary { cursor: pointer; padding: 10px 14px; background: var(--quote);
    font-size: 0.92rem; display: flex; gap: 10px; align-items: baseline;
    flex-wrap: wrap; }
  .sec > summary::marker { color: var(--muted); }
  .sec .body { padding: 12px 14px; }
  .sec .de { white-space: pre-wrap; font-size: 0.92rem; line-height: 1.6; margin: 0; }
  .sec .meta { color: var(--muted); font-size: 0.82rem; }
  .gold { color: var(--ok); font-weight: 650; }
  .miss { color: var(--bad); font-weight: 650; }
  details.key { margin: 14px 0 0; font-size: 0.9rem; }
  details.key summary { cursor: pointer; color: var(--muted); }
  details.key .k { margin-top: 8px; color: var(--muted); white-space: pre-wrap; }
  .finding { border: 1px solid var(--line); background: var(--panel);
    border-radius: var(--radius); padding: 16px 18px; margin: 12px 0; }
  .finding h3 { margin: 0 0 6px; }
  .finding p { margin: 0 0 8px; }
  .finding p:last-child { margin-bottom: 0; }
  pre.sh { background: var(--quote); border: 1px solid var(--line);
    border-radius: var(--radius); padding: 12px 14px; overflow-x: auto;
    font-size: 0.86rem; }
  footer { border-top: 1px solid var(--line); margin-top: 56px; padding: 26px 0 48px;
    color: var(--muted); font-size: 0.9rem; }
  .vh { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
</style>
</head>
<body>
<header><div class="wrap">
  <h1>German Labour Law RAG</h1>
  <p class="lede">
    Question answering over <strong>__NSEC__ sections</strong> of five German
    labour-law statutes — ArbZG, MiLoG, BUrlG, EntgFG and EStG&nbsp;§&nbsp;3b.
    Ask in German or English; it answers in English and cites the § it used.
  </p>
  <p class="lede">
    A learning project, written to be read. This page is the <strong>evaluation</strong>:
    25 hand-keyed questions, graded, <em>failures included</em>. That is the part
    worth showing — a frontier model answers labour-law questions unaided; what it
    does not do is tell you where it is wrong.
  </p>
  <p class="note">
    <strong>Not legal advice.</strong> The German text is the legally current
    wording and is what was indexed; the English is a translation produced for the
    reader. One of the graded answers below is <strong>fluent, correctly cited and
    confidently wrong</strong> — which is the reason the grades are on screen.
  </p>
</div></header>

<main class="wrap">
  <div class="cards" id="cards"></div>
  <p class="sub" id="headline"></p>

  <h2>The 25 questions</h2>
  <p class="sub">
    Every answer was produced by a real model (<code class="mono" id="modelname"></code>,
    semantic retrieval, k=5) and graded against a hand-built key.
    <strong>Rows marked <span class="pill bad">XX</span> are failures, and they are
    the ones worth reading.</strong>
  </p>
  <div class="layout">
    <div class="qlist" id="qlist" role="tablist" aria-label="Evaluation questions"></div>
    <div class="detail" id="detail" role="tabpanel" aria-live="polite"></div>
  </div>

  <h2>What's broken, and why that's the interesting part</h2>
  <p class="sub">Four findings that cost real debugging. All are in
    <code class="mono">notes.md</code> in full.</p>

  <div class="finding">
    <h3>Derogation sections are unreachable</h3>
    <p>ArbZG § 10 (<em>"Abweichend von § 9 dürfen Arbeitnehmer … in Bäckereien …"</em>)
    and § 18 (<em>"Dieses Gesetz ist nicht anzuwenden auf …"</em>) never restate their
    own subject, so there is nothing topical to match — and the § they override is a
    near-perfect match that crowds them out.</p>
    <p>Worse, <strong>16 of __NSEC__ sections are isolated nodes</strong> in the
    citation graph: a <em>Nichtanwendung</em> provision never names the statute it
    disapplies, so there is no edge to walk and cross-reference expansion cannot
    rescue them. This causes two of the three failures above.</p>
  </div>
  <div class="finding">
    <h3>Hybrid retrieval <em>hurts</em></h3>
    <p>Fusing BM25 into semantic search drops recall@5 from <strong>0.91 to
    0.55</strong>. BM25 alone scores 0.021 MRR on English questions: an English
    question shares almost no tokens with German statute text
    (<em>"vacation days"</em> vs <em>Urlaub</em>/<em>Werktage</em>), and German
    compounding finishes the job — <em>Ruhepausen</em> does not match
    <em>Pause</em>.</p>
  </div>
  <div class="finding">
    <h3>The cross-lingual penalty was mostly self-inflicted</h3>
    <p>On the easy tier, German MRR 1.000 vs English 0.714 looked damning. Across all
    22 with gold: <strong>0.740 vs 0.683</strong>. The German questions were
    paraphrases of the statute. The embedding model was never the bottleneck —
    question style was.</p>
  </div>
  <div class="finding">
    <h3>A saturated metric measures nothing</h3>
    <p>The first 13 questions scored <strong>recall@5 = 1.00</strong>, because
    questions written in-house accidentally reuse the statute's own vocabulary. 12
    harder questions deliberately avoid it, broke the ceiling, and found the two
    retrieval bugs above.</p>
    <p>But <code class="mono">invented-hard</code> turned out not to be a difficulty
    <em>ordering</em> either: it mixes vocabulary-hard, out-of-corpus (easy, if
    refusal works) and structurally hard questions, and only the last kind is hard
    for the reason the tier was built. So the aggregate can move either way as
    questions are added, with nothing about the system having changed.</p>
  </div>

  <h2>Ask it yourself</h2>
  <p class="sub">
    This page is static — there is no server anywhere. Retrieval runs
    <strong>in your browser</strong>: the same
    <code class="mono">intfloat/multilingual-e5-base</code> that built the index,
    via transformers.js, scoring all __NSEC__ sections locally.
  </p>
  <p class="note">
    <strong>It is fp16, not int8, and that was measured.</strong> Against Python on
    7 questions, fp16 reproduces the embeddings at cosine <strong>1.00000</strong>
    with identical top-5 ordering 7/7. int8 — half the download — gives 0.979–0.991
    and matches the ordering only <strong>1/7</strong>, sometimes changing which
    sections appear at all. That is this corpus biting: E5 cosines sit in a
    ~0.05-wide band, so sections are near-tied and a 0.02 perturbation reshuffles
    them. A cheaper model would make this box stop being the system whose numbers
    are at the top of the page. Hence 572 MB, and hence a button rather than an
    automatic download.
  </p>
  <p>
    <button id="live-load" class="qbtn" style="border:1px solid var(--line);
      border-radius:var(--radius); max-width:360px; font-weight:600">
      Enable live search (downloads 572 MB, cached)
    </button>
  </p>
  <p id="live-status" class="meta">The graded eval above needs none of this — it is
    already on the page.</p>
  <div class="layout" style="grid-template-columns:1fr">
    <div>
      <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center">
        <input id="live-q" disabled placeholder="Wie lange Pause bei acht Stunden?"
          style="flex:1 1 320px; padding:9px 11px; border:1px solid var(--line);
            border-radius:var(--radius); background:var(--panel); color:var(--ink);
            font:inherit">
        <button id="live-ask" disabled class="qbtn"
          style="border:1px solid var(--line); border-radius:var(--radius);
            max-width:110px; font-weight:600">Ask</button>
      </div>
      <p class="meta" style="margin:10px 0 0">
        sections in the prompt (k)
        <input id="live-k" type="number" min="1" max="10" value="5"
          style="width:60px; padding:3px 6px; border:1px solid var(--line);
            border-radius:6px; background:var(--panel); color:var(--ink)">
        &nbsp;·&nbsp; optional Gemini key, for an English answer
        <input id="live-key" type="password" placeholder="sent only to Google"
          style="width:220px; padding:3px 6px; border:1px solid var(--line);
            border-radius:6px; background:var(--panel); color:var(--ink)">
      </p>
      <p class="meta">
        Try:
        <button class="mono" data-example="How long a break do I get on an eight hour day?">a plain one</button>
        <button class="mono" data-example="Sind Zuschlaege fuer Nachtarbeit steuerfrei?">German</button>
        <button class="mono" data-example="Unser Chefarzt haengt regelmaessig 14 Stunden am Stueck in der Klinik. Muessen wir als Verwaltung da eingreifen?">the q16 trap</button>
        <button class="mono" data-example="My wife is due in April. How much leave can I take once the baby arrives?">out of corpus</button>
      </p>
    </div>
  </div>
  <div class="layout" style="margin-top:14px">
    <div id="live-answer"></div>
    <div id="live-sources"></div>
  </div>
  <p class="sub" style="margin-top:22px">
    Your key is sent directly from your browser to Google and nowhere else — there is
    no backend here to proxy it. The prompt is byte-identical to the one the eval
    used (a test asserts that against all 25 questions), so a question you ask here
    is handled exactly as a graded one was. The full app also runs locally:
  </p>
  <pre class="sh">git clone https://github.com/ranmori/german_RAG
cd german_RAG/Rag
py -m pip install -r requirements.txt
py app.py                    # http://127.0.0.1:7860</pre>

  <h2>Known limits</h2>
  <p class="sub">
    The questions are <strong>written in-house</strong>, so every number here is an
    upper bound — the traps were chosen by the same person who built the system, and
    only imagined failure modes get tested. The answer-side numbers are <strong>one
    model, one run</strong>: nothing yet separates "this system answers well" from
    "this model answers well". Five statutes only — notice periods (§ 622 BGB),
    dismissal protection (KSchG), parental leave (BEEG) and maternity protection
    (MuSchG) are <strong>not</strong> indexed, and the eval includes negative cases
    checking that the system admits this rather than improvising. It gets those right
    4 times out of 4.
  </p>
</main>

<footer><div class="wrap">
  Static build of the project's own evaluation · the German text is authoritative ·
  not legal advice.
</div></footer>

<script id="data" type="application/json">__DATA__</script>
<script>
(function () {
  "use strict";
  var D = JSON.parse(document.getElementById("data").textContent);
  var CALL = __CALLOUTS__;
  var esc = function (s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c];
    });
  };
  var num = function (v) { return v == null ? "n/a" : v.toFixed(2); };

  document.getElementById("modelname").textContent = D.model;

  // --- summary cards
  var s = D.summary;
  var cards = [
    { k: "questions", v: String(s.n) },
    { k: "sufficient acc.", v: num(s.sufficient_acc) },
    { k: "negative cases", v: num(s.sufficient_acc_negative), good: true },
    { k: "citation recall", v: num(s.citation_recall) },
    { k: "citation prec.", v: num(s.citation_precision) },
    { k: "figures verbatim", v: num(s.figures_ok), good: true },
    { k: "fabricated cites", v: String(s.fabricated_total), good: true }
  ];
  document.getElementById("cards").innerHTML = cards.map(function (c) {
    return '<div class="card' + (c.good ? " good" : "") + '">' +
      '<div class="v">' + esc(c.v) + '</div><div class="k">' + esc(c.k) + "</div></div>";
  }).join("");

  document.getElementById("headline").innerHTML =
    "<strong>All three failures are retrieval failures.</strong> The generator cited " +
    "nothing it was not given and misquoted no figure across " + s.n + " answers; " +
    "every lost mark traces to a section that never reached the prompt. That is the " +
    "most useful thing this eval established, and it says the next work is " +
    "retrieval, not prompting.";

  // --- question list
  var list = document.getElementById("qlist");
  list.innerHTML = D.entries.map(function (e, i) {
    var p = e.grade.ok ? '<span class="pill ok">OK</span>'
                       : '<span class="pill bad">XX</span>';
    return '<button class="qbtn" role="tab" data-i="' + i + '" id="tab' + i + '"' +
      ' aria-current="' + (i === 0) + '">' +
      '<span class="row1">' + p +
      '<span class="mono">' + esc(e.qid) + "</span>" +
      '<span class="pill n">' + esc(e.lang) + "</span>" +
      '<span class="pill n">' + esc(e.tier) + "</span>" +
      (e.answerable ? "" : '<span class="pill n">negative</span>') +
      '</span><span class="txt">' + esc(e.question) + "</span></button>";
  }).join("");

  function sectionBlock(h, goldSet) {
    var sec = D.sections[h.id];
    if (!sec) return "";
    var isGold = goldSet.indexOf(h.id) >= 0;
    return '<details class="sec"' + (isGold ? " open" : "") + ">" +
      "<summary><strong>" + h.rank + ". " + esc(sec.law + " " + sec.section) +
      "</strong> " + esc(sec.title) +
      '<span class="meta mono">cos ' + h.score.toFixed(3) + "</span>" +
      (isGold ? '<span class="pill ok">gold</span>' : "") +
      '</summary><div class="body">' +
      '<p class="de">' + esc(sec.text) + "</p>" +
      '<p class="meta"><a href="' + esc(sec.url) + '" rel="noopener">' +
      esc(sec.id) + " on gesetze-im-internet.de</a></p>" +
      "</div></details>";
  }

  function render(i) {
    var e = D.entries[i], g = e.grade, a = e.answer;
    var out = [];
    out.push('<p class="qtext">' + esc(e.question) + "</p>");

    // This badge is about the sufficiency CALL only. The row's overall verdict
    // (g.ok) is stricter -- see the generator: q16 gets this one right and
    // still fails, which is the single most important thing on this page.
    var verdict = g.suff_ok ? '<span class="pill ok">correct</span>'
                            : '<span class="pill bad">wrong</span>';
    if (!g.ok) {
      out.push('<p><span class="pill bad">graded a failure</span> ' +
        '<span class="meta">' + esc(g.why) + "</span></p>");
    }
    var goldTxt = g.gold.length
      ? g.gold.map(function (x) {
          var hit = e.retrieved.some(function (h) { return h.id === x; });
          return '<span class="' + (hit ? "gold" : "miss") + ' mono">' + esc(x) +
            (hit ? "" : " (never retrieved)") + "</span>";
        }).join(", ")
      : "— none; out of corpus";

    out.push('<table class="grade"><tbody>' +
      "<tr><td>sufficient</td><td>said <strong>" + a.sufficient + "</strong>, key says <strong>" +
        e.answerable + "</strong> &nbsp;" + verdict + "</td></tr>" +
      "<tr><td>gold section</td><td>" + goldTxt + "</td></tr>" +
      "<tr><td>citation recall</td><td>" + num(g.recall) + "</td></tr>" +
      "<tr><td>citation precision</td><td>" + num(g.precision) +
        (g.cited.length ? ' <span class="meta mono">cited ' +
          esc(g.cited.join(", ")) + "</span>" : "") + "</td></tr>" +
      "<tr><td>figures verbatim</td><td>" + (g.figures_ok ? "ok" : "MISSING " +
        esc(JSON.stringify(g.missing_figures))) + "</td></tr>" +
      "<tr><td>fabricated citations</td><td>" + g.fabricated.length + "</td></tr>" +
      "</tbody></table>");

    if (CALL[e.qid]) {
      out.push('<div class="callout' + (e.qid === "q16" ? "" : " soft") + '">' +
        CALL[e.qid] + "</div>");
    }

    out.push("<h3>The answer</h3>");
    if (!a.sufficient) {
      out.push('<div class="refused"><strong>Not covered by the retrieved sections.</strong> ' +
        "The model was asked to refuse rather than guess when the sections it was " +
        "given do not answer the question. This is a correct outcome, not an error.</div>");
    }
    out.push('<div class="answer">' + esc(a.text) + "</div>");

    if (a.conflict) {
      out.push('<div class="callout soft"><strong>Conflict between sections.</strong> ' +
        esc(a.conflict) + "</div>");
    }

    if (a.citations.length) {
      out.push('<h3>Cited</h3><ul class="cites">' + a.citations.map(function (c) {
        var sec = D.sections[c.id];
        var hit = e.retrieved.filter(function (h) { return h.id === c.id; })[0];
        if (!sec || !hit) {
          return '<li><span class="miss">&#9888; ' + esc(c.id) +
            " was never retrieved — fabricated citation.</span> " + esc(c.why) + "</li>";
        }
        return "<li><strong>" + esc(c.cite || c.id) + "</strong> " +
          '<span class="meta">(hit ' + hit.rank + ")</span> — " + esc(c.why) +
          ' <a class="mono" href="' + esc(sec.url) + '" rel="noopener">source</a></li>';
      }).join("") + "</ul>");
    }

    out.push("<h3>The " + e.retrieved.length +
      " sections that were in the prompt</h3>" +
      '<p class="meta">Gold sections are expanded. This is the panel that lets you ' +
      "catch a wrong answer: an answer shown without its sources hides exactly the " +
      "failure this page exists to document.</p>");
    out.push(e.retrieved.map(function (h) { return sectionBlock(h, g.gold); }).join(""));

    if (e.note) {
      out.push('<details class="key"><summary>What the answer key says</summary>' +
        '<div class="k">' + esc(e.note) + "</div></details>");
    }

    if (a.usage && a.usage.model) {
      out.push('<p class="meta mono" style="margin-top:18px">' + esc(a.usage.model) +
        " · " + (a.usage.input_tokens || 0) + " in / " +
        (a.usage.output_tokens || 0) + " out tokens</p>");
    }

    document.getElementById("detail").innerHTML = out.join("");
  }

  list.addEventListener("click", function (ev) {
    var b = ev.target.closest(".qbtn");
    if (!b) return;
    list.querySelectorAll(".qbtn").forEach(function (x) {
      x.setAttribute("aria-current", "false");
    });
    b.setAttribute("aria-current", "true");
    render(Number(b.dataset.i));
  });

  // Keyboard: up/down moves through the list like a real tablist.
  list.addEventListener("keydown", function (ev) {
    if (ev.key !== "ArrowDown" && ev.key !== "ArrowUp") return;
    var btns = Array.prototype.slice.call(list.querySelectorAll(".qbtn"));
    var cur = btns.indexOf(document.activeElement);
    if (cur < 0) return;
    ev.preventDefault();
    var next = btns[cur + (ev.key === "ArrowDown" ? 1 : -1)];
    if (next) { next.focus(); next.click(); }
  });

  render(0);
})();
</script>
<!-- Live search. Real .js files, not strings in the generator: an earlier
     Python-level escape collapsed inside this template and emitted broken JS,
     so new code stays in files node can also import and test. -->
<script src="search.js"></script>
<script src="search-ui.js"></script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--open", action="store_true", help="open the result in a browser")
    ap.add_argument("--fixture", action="store_true",
                    help="also write deploy/_prompts.json for deploy/test_search.mjs")
    args = ap.parse_args()

    data = collect()
    # json.dumps then neutralise "</" so a statute text containing it could
    # never close the script element early.
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (PAGE
            .replace("__DATA__", blob)
            .replace("__CALLOUTS__", json.dumps(CALLOUTS, ensure_ascii=False))
            .replace("__NSEC__", str(data["corpus"]["sections"])))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8", newline="\n")

    # The live box's three extra files: two hand-written scripts copied as-is,
    # and the corpus + index it fetches on demand.
    import shutil
    for name in ("search.js", "search-ui.js"):
        shutil.copyfile(ROOT / "deploy" / "assets" / name, OUT.parent / name)
    n_sec, n_bytes = emit_corpus(OUT.parent)
    print(f"  live: corpus.json ({n_sec} sections) + vectors.bin "
          f"({n_bytes / 1e3:.0f} kB) + search.js + search-ui.js")

    if args.fixture:
        n = write_prompt_fixture()
        print(f"  fixture: deploy/_prompts.json ({n} questions) "
              f"-> node deploy/test_search.mjs")

    s = data["summary"]
    print(f"{OUT.relative_to(ROOT).as_posix()}  {OUT.stat().st_size / 1e3:.1f} kB")
    print(f"  {len(data['entries'])} questions, {len(data['sections'])} sections embedded")
    print(f"  sufficient {s['sufficient_acc']:.2f} · recall {s['citation_recall']:.2f} "
          f"· precision {s['citation_precision']:.2f} "
          f"· fabricated {s['fabricated_total']}")
    if args.open:
        webbrowser.open(OUT.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
