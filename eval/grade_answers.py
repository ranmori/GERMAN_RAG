"""Step 6b -- grade ANSWERS against the hand-built answer key. Calls the API.

This is the half that costs money, so it runs second and it is built to be run
in small bites: start with --qid q01 for one question, then widen. Every run
appends to a JSONL file so a graded answer never has to be paid for twice.

What it grades, and why each one is here:

  sufficient_correct   Did the sufficient boolean match the key's `answerable`?
                       notes.md 6 ruled out getting confidence from retrieval
                       scores, so this boolean IS the system's "I don't know".
                       The two negative cases (q09, q13) exist to make it
                       possible to fail: a system that always says true scores
                       11/13 here, which is why the per-case breakdown below
                       reports answerable and negative separately.

  citation_recall      Fraction of the key's gold sections that the answer
                       actually cited. Low recall with good retrieval means
                       the model read the right section and did not lean on it.

  citation_precision   Fraction of cited sections that are gold or marked
                       `also_relevant`. Measured against the union because
                       citing ArbZG 7 alongside ArbZG 3 on q03 is good
                       lawyering, not noise -- the key says which extras count.

  fabricated           Cited ids that were never in the retrieved set. Should
                       always be zero; format_answer() in step 5 already flags
                       them as NOT IN RETRIEVED SET. Any non-zero value here
                       is the most serious failure the eval can report.

  figures_ok           Every `expect_figures` group matched verbatim in the
                       answer text. notes.md 9: the thing to watch is ArbZG 4
                       -- "30 minutes" for an 8-hour day is right, "45" is the
                       failure the verbatim-figures prompt rule exists to stop.
                       Each group is a list of accepted spellings ("6"/"six"),
                       because the answer is English prose and may write a
                       number either way.

Not graded here: whether the English prose is *good*. That needs a human or a
judge model, and neither is worth building before the cheap signals above are
clean.

Run it:
    py -m pip install anthropic                    # one-off, see notes.md 7
    py eval/grade_answers.py --qid q01             # one question, cheap
    py eval/grade_answers.py                       # all 13
    py eval/grade_answers.py --mode hybrid -k 8    # a different retrieval config
    py eval/grade_answers.py --report              # re-score the saved run, no API calls

Status: written, NOT yet executed. Step 5's live call has never run either
(notes.md 7), so the first invocation of this script is also the first real API
call in the project -- expect to debug the request before the grades mean
anything. --report is runnable today against an empty run file and will simply
report zero graded questions.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QUESTIONS = HERE / "questions.jsonl"
ANSWER_PY = ROOT / "scripts" / "05_answer.py"
DEFAULT_RUN = HERE / "runs" / "answers.jsonl"


def load_by_path(path: Path, name: str):
    """Import a scripts/NN_*.py module by path.

    The leading digit makes a plain import a syntax error, and loading under a
    different name keeps the module's own main() from firing. Same approach as
    scripts/05_answer.py uses for step 4, and eval/run_retrieval.py for the same.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    with io.open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_run(path: Path) -> dict[str, dict]:
    """Read previously graded answers, keyed by the cache key.

    Missing file is not an error: the first run has nothing to resume from.
    """
    if not path.exists():
        return {}
    out = {}
    with io.open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                # Later lines win, so a re-run of one question supersedes it.
                out[rec["key"]] = rec
    return out


def cache_key(qid: str, mode: str, k: int, index: str, model: str) -> str:
    """What makes two answers comparable. Changing any of these changes the
    answer, so each gets its own cached entry rather than silently reusing one."""
    return f"{qid}|{index}|{mode}|k{k}|{model}"


def grade_answer(q: dict, data: dict, retrieved_ids: list[str]) -> dict:
    """Score one answer against one key entry. Pure function, no API."""
    gold = set(q["gold_ids"])
    # Precision is forgiving by design: the key names the extra sections that a
    # careful answer may legitimately cite (q03's ArbZG 7, q11's ArbZG 9/10).
    allowed = gold | set(q.get("also_relevant", []))
    cited = [c["id"] for c in data.get("citations", [])]
    cited_set = set(cited)

    # Anything cited that was never sent in the prompt. Should be empty.
    fabricated = sorted(cited_set - set(retrieved_ids))

    answer_text = (data.get("answer") or "")
    answer_lc = answer_text.lower()
    # Each group is a set of accepted spellings; the group passes if ANY of them
    # appears. All groups must pass for figures_ok.
    figure_groups = q.get("expect_figures") or []
    missing_figures = [grp for grp in figure_groups
                       if not any(str(v).lower() in answer_lc for v in grp)]

    return {
        "qid": q["qid"],
        "lang": q["lang"],
        "answerable": q["answerable"],
        "sufficient": data.get("sufficient"),
        "sufficient_correct": data.get("sufficient") == q["answerable"],
        "cited": cited,
        "gold": sorted(gold),
        # No gold section means citation recall is undefined, not zero: q13 is
        # out of domain, so there is nothing it SHOULD have cited.
        "citation_recall": (len(gold & cited_set) / len(gold)) if gold else None,
        "citation_precision": (len(cited_set & allowed) / len(cited_set)) if cited_set else None,
        "fabricated": fabricated,
        "figures_ok": not missing_figures,
        "missing_figures": missing_figures,
        "conflict": data.get("conflict"),
        "answer": answer_text,
    }


def answer_one(answer_mod, search, index, bm, q: dict, *, mode: str, k: int,
               model: str, effort: str) -> dict:
    """Retrieve, call the API once, return the raw record to be cached.

    Deliberately stores the retrieved ids alongside the answer: notes.md 7 --
    "the answer was wrong" and "the right section was never retrieved" are
    different failures with different fixes, and only the pair distinguishes
    them after the fact.
    """
    hits = search.search(index, q["question"], k=k, mode=mode, bm=bm)
    if not hits:                                   # bm25 can return nothing at all
        return {"error": "no sections retrieved", "retrieved": [], "answer": None}
    prompt = answer_mod.build_prompt(q["question"], hits)
    data = answer_mod.ask_claude(prompt, model=model, effort=effort, show_thinking=False)
    return {
        "retrieved": [{"id": h["id"], "rank": h["rank"], "score": h["score"]} for h in hits],
        "answer": data,
    }


def summarise(rows: list[dict]) -> dict:
    """Aggregate, splitting answerable from negative cases.

    The split is the point: a system that always answers scores well on the
    answerable questions and fails every negative one, and a single average
    would hide that.
    """
    def _mean(vals):
        vals = [v for v in vals if v is not None]
        return (sum(float(v) for v in vals) / len(vals)) if vals else None

    pos = [r for r in rows if r["answerable"]]
    neg = [r for r in rows if not r["answerable"]]
    return {
        "n": len(rows),
        "sufficient_acc": _mean(r["sufficient_correct"] for r in rows),
        "sufficient_acc_answerable": _mean(r["sufficient_correct"] for r in pos),
        "sufficient_acc_negative": _mean(r["sufficient_correct"] for r in neg),
        "citation_recall": _mean(r["citation_recall"] for r in rows),
        "citation_precision": _mean(r["citation_precision"] for r in rows),
        "figures_ok": _mean(r["figures_ok"] for r in pos),      # only meaningful where figures are expected
        "fabricated_total": sum(len(r["fabricated"]) for r in rows),
    }


def format_report(rows: list[dict], summary: dict) -> str:
    def pct(v):
        return "  n/a" if v is None else f"{v:6.2f}"

    out = [f"{'qid':<5} {'lang':<5} {'suff':<6} {'ok':<3} {'cit.rec':>8} {'cit.prec':>9} "
           f"{'figs':>5}  cited"]
    out.append("-" * 78)
    for r in sorted(rows, key=lambda r: r["qid"]):
        suff = "true" if r["sufficient"] else "false"
        ok = "OK" if r["sufficient_correct"] else "XX"
        rec = "  n/a" if r["citation_recall"] is None else f"{r['citation_recall']:5.2f}"
        prec = "  n/a" if r["citation_precision"] is None else f"{r['citation_precision']:5.2f}"
        figs = "ok" if r["figures_ok"] else "MISS"
        out.append(f"{r['qid']:<5} {r['lang']:<5} {suff:<6} {ok:<3} {rec:>8} {prec:>9} "
                   f"{figs:>5}  {','.join(r['cited']) or '-'}")
        if r["fabricated"]:
            out.append(f"      !! FABRICATED CITATION: {r['fabricated']} -- not in the retrieved set")
        if r["missing_figures"]:
            out.append(f"      !! missing figure(s): {r['missing_figures']}")

    out.append("")
    out.append(f"n                          {summary['n']}")
    out.append(f"sufficient accuracy        {pct(summary['sufficient_acc'])}"
               f"   (answerable {pct(summary['sufficient_acc_answerable'])}, "
               f"negative {pct(summary['sufficient_acc_negative'])})")
    out.append(f"citation recall            {pct(summary['citation_recall'])}")
    out.append(f"citation precision         {pct(summary['citation_precision'])}")
    out.append(f"verbatim figures ok        {pct(summary['figures_ok'])}")
    out.append(f"fabricated citations       {summary['fabricated_total']}"
               f"{'  <- investigate, this should be 0' if summary['fabricated_total'] else ''}")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--qid", action="append", default=None,
                    help="grade only this question id; repeatable")
    ap.add_argument("-k", type=int, default=5, help="sections per prompt")
    ap.add_argument("--mode", default="semantic", choices=["semantic", "bm25", "hybrid"],
                    help="retrieval mode (step 6a says semantic; see notes.md 11)")
    ap.add_argument("--index", type=Path, default=None,
                    help="index dir (default: step 4's default, data/index)")
    ap.add_argument("--out", type=Path, default=DEFAULT_RUN,
                    help="JSONL file of raw answers, appended to and reused")
    ap.add_argument("--report", action="store_true",
                    help="re-score whatever is already saved; makes no API calls")
    ap.add_argument("--refresh", action="store_true",
                    help="ignore cached answers and call the API again")
    ap.add_argument("--allow-stale", action="store_true",
                    help="run even if chunks.jsonl no longer matches the index")
    args = ap.parse_args()

    answer_mod = load_by_path(ANSWER_PY, "answer05")
    search = answer_mod.load_search()               # reuse step 5's loader rather than a second copy
    index_dir = args.index or search.INDEX_DIR
    model = answer_mod.MODEL

    questions = load_questions()
    if args.qid:
        wanted = set(args.qid)
        questions = [q for q in questions if q["qid"] in wanted]
        unknown = wanted - {q["qid"] for q in questions}
        if unknown:                                 # a typo should fail, not silently grade nothing
            raise SystemExit(f"unknown qid(s): {sorted(unknown)}")

    cached = load_run(args.out)
    index = None
    bm = None
    rows = []

    for q in questions:
        key = cache_key(q["qid"], args.mode, args.k, index_dir.name, model)
        rec = None if args.refresh else cached.get(key)

        if rec is None:
            if args.report:
                print(f"{q['qid']}: no saved answer, skipping (--report makes no calls)",
                      file=sys.stderr)
                continue
            # Load the index lazily: --report on a full cache should not pay
            # the cost of loading the embedding model at all.
            if index is None:
                index = search.load_index(index_dir, strict=not args.allow_stale)
                bm = search.build_bm25(index) if args.mode in ("bm25", "hybrid") else None
            print(f"{q['qid']}: calling the API ...", file=sys.stderr)
            got = answer_one(answer_mod, search, index, bm, q,
                             mode=args.mode, k=args.k, model=model,
                             effort=answer_mod.EFFORT)
            rec = {"key": key, "qid": q["qid"], "mode": args.mode, "k": args.k,
                   "index": index_dir.name, "model": model,
                   "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **got}
            # Append as soon as it arrives: a crash on question 7 must not throw
            # away the six answers already paid for.
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with io.open(args.out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if rec.get("error") or rec.get("answer") is None:
            print(f"{q['qid']}: {rec.get('error', 'no answer recorded')}", file=sys.stderr)
            continue
        rows.append(grade_answer(q, rec["answer"],
                                 [h["id"] for h in rec["retrieved"]]))

    if not rows:
        print("no graded answers. Run without --report to call the API "
              "(needs `py -m pip install anthropic` and credentials -- notes.md 7).",
              file=sys.stderr)
        return 1

    print(format_report(rows, summarise(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
