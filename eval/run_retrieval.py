"""Step 6a -- grade RETRIEVAL against the hand-built answer key. Calls no API.

Retrieval is the half of the pipeline we can grade for free, and it is the half
that fails first: if the right section was never retrieved, no prompt and no
model can recover it. So this runs before any answer grading, and it exists to
settle two questions the earlier steps deliberately deferred:

  * notes.md 5 -- 'full' embed fields (data/index) vs 'text' only
    (data/index-text). Both indexes were built so this could be measured
    instead of argued about.
  * notes.md 6 -- is bm25 or hybrid actually better than plain semantic?
    Neither is on by default, pending this number.

Metrics, all computed only over questions that HAVE a gold section:

  hit@1     fraction where rank 1 is a gold section. Strictest, and the one
            that matters if we ever cut k down to save tokens.
  recall@k  fraction where at least one gold section appears anywhere in the
            top k. This is the one that gates the answer step: gold in the
            prompt at all is what the model needs.
  MRR       mean of 1/(rank of the first gold hit), 0 if absent. Rewards
            putting gold near the top without being all-or-nothing like hit@1.

Note what is NOT here: nothing thresholds on the score. notes.md 6 found E5
cosines put an unrelated law at ~0.90, so a cutoff cannot separate signal from
noise. Judging "does this answer the question" is the answer step's job, graded
by eval/grade_answers.py via the sufficient boolean.

Run it:
    PYTHONUTF8=1 PYTHONIOENCODING=utf-8 py eval/run_retrieval.py
    py eval/run_retrieval.py -k 5 --per-question      # show every question
    py eval/run_retrieval.py --json > eval/results_retrieval.json
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QUESTIONS = HERE / "questions.jsonl"
SEARCH_PY = ROOT / "scripts" / "04_search.py"


def load_search():
    """Import 04_search.py by path.

    Same trick, and the same reason, as scripts/05_answer.py: a module name
    cannot begin with a digit, so a plain import of it is a syntax error rather
    than a missing-module error. Loading it under the name "search04" also
    means its __name__ is not "__main__", so its main() does not fire.
    """
    spec = importlib.util.spec_from_file_location("search04", SEARCH_PY)
    if spec is None or spec.loader is None:              # path typo, or file moved
        raise SystemExit(f"cannot load {SEARCH_PY}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["search04"] = mod                        # register before exec, so its own imports resolve
    spec.loader.exec_module(mod)
    return mod


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    """Read the answer key. One JSON object per line, same shape as chunks.jsonl."""
    with io.open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def grade_one(hits: list[dict], gold: set[str], k: int) -> dict:
    """Score a single question's hit list against its gold section ids."""
    # Only the ids matter here; the text is the answer step's concern.
    got = [h["id"] for h in hits[:k]]
    # 1-based rank of the first gold id, or None when gold never shows up.
    first = next((i for i, hid in enumerate(got, start=1) if hid in gold), None)
    return {
        "retrieved": got,
        "first_gold_rank": first,
        "hit1": bool(got and got[0] in gold),
        "recall": first is not None,
        "rr": (1.0 / first) if first else 0.0,           # reciprocal rank; 0 is the honest score for a miss
    }


def run_config(search, index_dir: Path, mode: str, questions: list[dict],
               k: int, allow_stale: bool, expand: int = 0) -> dict:
    """Evaluate one (index, mode) pair over every question that has gold ids.

    `expand` is step 4's --expand-xref: it APPENDS that many cross-referenced
    §§ after the primary k, so a config returns k+expand sections. Grading
    therefore cuts at k+expand, not k -- otherwise the appended §§ would be
    retrieved and then thrown away before scoring, and expansion would measure
    as a flat no-op.

    Reading the comparison: `k=5 +3xref` and plain `k=8` hand the answer step
    the same number of sections, so they are the pair worth comparing. Against
    plain k=5 the expanded config is spending prompt budget, and the table
    cannot tell you whether that budget was better spent on xrefs or on two
    more similarity hits. Run both.
    """
    index = search.load_index(index_dir, strict=not allow_stale)
    # Keyword statistics are expensive to build and mode-dependent, so build
    # them once per config rather than once per question.
    bm = search.build_bm25(index) if mode in ("bm25", "hybrid") else None
    # One graph load per config, not one per question.
    graph = search.load_xrefs() if expand else None

    rows = []
    for q in questions:
        gold = set(q["gold_ids"])
        if not gold:
            # q13 is out of domain on purpose: there is no right section to
            # retrieve, so retrieval cannot be right or wrong about it. It is
            # still graded, by grade_answers.py, on the sufficient boolean.
            continue
        hits = search.search(index, q["question"], k=k, mode=mode, bm=bm,
                             expand_xref=expand, graph=graph)
        row = grade_one(hits, gold, k + expand)
        # Which gold hits arrived via the graph rather than similarity: the
        # one number that says whether expansion did any work here.
        row["gold_via_xref"] = sorted(
            h["id"] for h in hits if h["id"] in gold and h.get("via"))
        row.update(qid=q["qid"], lang=q["lang"], gold=sorted(gold),
                   question=q["question"], answerable=q["answerable"],
                   provenance=q.get("provenance", "unknown"))
        rows.append(row)

    return {
        "index": index_dir.name,
        "embed_fields": index["meta"].get("fields"),     # what this index actually embedded, from meta.json
        "mode": mode,
        "k": k,
        "expand_xref": expand,
        "slots": k + expand,
        "n": len(rows),
        "gold_via_xref": sum(1 for r in rows if r["gold_via_xref"]),
        "hit1": _mean(r["hit1"] for r in rows),
        "recall": _mean(r["recall"] for r in rows),
        "mrr": _mean(r["rr"] for r in rows),
        "by_lang": {lang: _slice_summary([r for r in rows if r["lang"] == lang])
                    for lang in sorted({r["lang"] for r in rows})},
        # The easy/hard split. The original 13 questions (provenance
        # "invented") borrow the statute's own words and score ~1.00 recall;
        # "invented-hard" deliberately does not. Averaging the two together
        # would hide exactly the weakness the hard set was written to expose.
        "by_provenance": {prov: _slice_summary([r for r in rows if r["provenance"] == prov])
                          for prov in sorted({r["provenance"] for r in rows})},
        "rows": rows,
    }


def _mean(values) -> float:
    vals = [float(v) for v in values]
    return sum(vals) / len(vals) if vals else 0.0        # empty set scores 0, never a ZeroDivisionError


def _slice_summary(rows: list[dict]) -> dict:
    """Metrics over an arbitrary subset of rows, used for the per-language and
    per-provenance breakdowns. notes.md 7 saw the de/en ranking differ on the
    same question, and the hard question set exists precisely because the easy
    one saturates -- both are reported rather than averaged away."""
    return {"n": len(rows),
            "hit1": _mean(r["hit1"] for r in rows),
            "recall": _mean(r["recall"] for r in rows),
            "mrr": _mean(r["rr"] for r in rows)}


def format_table(results: list[dict]) -> str:
    """One row per config, best MRR first."""
    head = (f"{'index':<12} {'fields':<6} {'mode':<9} {'slots':>5} {'n':>3} "
            f"{'hit@1':>7} {'recall':>7} {'MRR':>7}   {'de MRR':>7} {'en MRR':>7}"
            f"  {'xref':>4}")
    lines = [head, "-" * len(head)]
    for r in sorted(results, key=lambda r: -r["mrr"]):
        de = r["by_lang"].get("de", {}).get("mrr", 0.0)
        en = r["by_lang"].get("en", {}).get("mrr", 0.0)
        # slots is k+expand: what step 5 actually receives. Two configs are
        # only comparable at equal slots -- see run_config's docstring.
        slots = (f"{r['k']}+{r['expand_xref']}" if r.get("expand_xref")
                 else str(r["k"]))
        lines.append(f"{r['index']:<12} {str(r['embed_fields']):<6} {r['mode']:<9} "
                     f"{slots:>5} {r['n']:>3} "
                     f"{r['hit1']:>7.2f} {r['recall']:>7.2f} {r['mrr']:>7.3f}   "
                     f"{de:>7.3f} {en:>7.3f}  {r.get('gold_via_xref', 0):>4}")
    return "\n".join(lines)


def format_misses(results: list[dict], k: int) -> str:
    """Every question where gold never made the top k, per config.

    Printed in full rather than summarised: a recall miss is the one failure
    that no amount of prompt work at step 5 can fix, so each one deserves to
    be looked at individually.
    """
    out = []
    for r in sorted(results, key=lambda r: -r["mrr"]):
        misses = [row for row in r["rows"] if not row["recall"]]
        if not misses:
            continue
        # Report the cutoff that was actually graded: with expansion on, the
        # run is k+expand long, and saying "top 5" there would be a lie.
        tag = f" +{r['expand_xref']}xref" if r.get("expand_xref") else ""
        out.append(f"\n{r['index']} / {r['mode']}{tag}: {len(misses)} "
                   f"question(s) with no gold in top {r.get('slots', k)}")
        for row in misses:
            out.append(f"  {row['qid']} [{row['lang']}] {row['question']}")
            out.append(f"      wanted {row['gold']}  got {row['retrieved']}")
    return "\n".join(out) if out else "\nno recall misses in any config"


def format_per_question(results: list[dict]) -> str:
    """Rank of the first gold hit, per question, per config. '-' means a miss."""
    out = []
    for r in sorted(results, key=lambda r: -r["mrr"]):
        out.append(f"\n{r['index']} / {r['mode']}  (rank of first gold section)")
        for row in r["rows"]:
            rank = row["first_gold_rank"] or "-"
            flag = "" if row["answerable"] else "   [negative case]"
            out.append(f"  {row['qid']} [{row['lang']}] rank {str(rank):>2}  "
                       f"{row['question'][:52]}{flag}")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-k", type=int, default=5,
                    help="top-k to grade (default 5, matching step 5's default)")
    ap.add_argument("--index", type=Path, action="append", default=None,
                    help="index dir to evaluate; repeatable (default: both)")
    ap.add_argument("--mode", action="append", default=None,
                    choices=["semantic", "bm25", "hybrid"],
                    help="retrieval mode; repeatable (default: all three)")
    ap.add_argument("--per-question", action="store_true",
                    help="also print the gold rank for every question")
    ap.add_argument("--json", action="store_true", help="dump full results as JSON")
    ap.add_argument("--allow-stale", action="store_true",
                    help="evaluate even if chunks.jsonl no longer matches the index")
    ap.add_argument("--expand-xref", type=int, action="append", default=None,
                    metavar="N",
                    help="also evaluate with N cross-referenced § appended "
                         "(repeatable: --expand-xref 0 --expand-xref 3 compares "
                         "both in one run)")
    args = ap.parse_args()

    search = load_search()
    # Default to the full sweep: the whole point is comparing configs, and a
    # single config's numbers in isolation say very little.
    index_dirs = args.index or [ROOT / "data" / "index", ROOT / "data" / "index-text"]
    modes = args.mode or ["semantic", "bm25", "hybrid"]
    # Default off: expansion changes how many sections step 5 is handed, so it
    # is opt-in rather than something the default sweep quietly turns on.
    expands = args.expand_xref if args.expand_xref is not None else [0]

    questions = load_questions()
    graded = [q for q in questions if q["gold_ids"]]
    print(f"{len(graded)} of {len(questions)} questions have gold sections "
          f"({len(questions) - len(graded)} out-of-domain, graded by grade_answers.py)",
          file=sys.stderr)
    # Honesty check, kept loud: notes.md 9 warns that questions we invent
    # accidentally borrow the law's own wording and flatter retrieval. Until
    # real questions land, every number below is an upper bound.
    invented = [q for q in graded if str(q.get("provenance", "")).startswith("invented")]
    if invented:
        hard = sum(1 for q in invented if q["provenance"] == "invented-hard")
        print(f"WARNING: {len(invented)}/{len(graded)} graded questions are invented, not real "
              f"({hard} of them paraphrased to avoid the statute's wording). "
              f"Treat these scores as an optimistic upper bound (notes.md 9).", file=sys.stderr)

    results = []
    for index_dir in index_dirs:
        if not (index_dir / "meta.json").exists():
            print(f"skipping {index_dir}: no meta.json", file=sys.stderr)
            continue
        for mode in modes:
            for expand in expands:
                results.append(run_config(search, index_dir, mode, questions,
                                          args.k, args.allow_stale,
                                          expand=expand))

    if args.json:
        print(json.dumps({"k": args.k, "configs": results}, ensure_ascii=False, indent=2))
        return 0

    print(format_table(results))
    print(format_misses(results, args.k))
    if args.per_question:
        print(format_per_question(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
