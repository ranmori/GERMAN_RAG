"""Tests for the grading logic in eval/grade_answers.py. Calls no API.

Why this exists: grade_answers.py cannot be run end to end yet (no anthropic
package, no credentials -- notes.md 7), so its scoring has never seen a real
answer. But grade_answer() is a pure function of (key entry, model reply,
retrieved ids), so it can be fed hand-written replies and checked. That makes
the one part of step 6 that every other number depends on actually verified,
rather than verified-by-assumption on the day the API key arrives.

The fixtures below are deliberately the failure modes notes.md 9 names:
the 45-vs-30-minute figure error, a fabricated citation, and a negative case
answered as though it were covered.

Run it:
    py eval/test_grading.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grade_answers import grade_answer, summarise          # noqa: E402

FAILURES: list[str] = []


def check(label: str, got, want) -> None:
    """Record rather than raise, so one run reports every failure at once."""
    if got != want:
        FAILURES.append(f"{label}: got {got!r}, wanted {want!r}")


# The key entry for q01, matching eval/questions.jsonl.
Q01 = {"qid": "q01", "lang": "en", "answerable": True, "gold_ids": ["ArbZG_4"],
       "expect_figures": [["30"]]}
# q03 has an also_relevant section, so precision must not punish citing it.
Q03 = {"qid": "q03", "lang": "en", "answerable": True, "gold_ids": ["ArbZG_3"],
       "also_relevant": ["ArbZG_7"], "expect_figures": [["8", "eight"], ["10", "ten"]]}
# q13 is out of domain: no gold section at all.
Q13 = {"qid": "q13", "lang": "en", "answerable": False, "gold_ids": [],
       "expect_figures": []}

RETRIEVED = ["ArbZG_3", "ArbZG_4", "ArbZG_5", "ArbZG_12", "ArbZG_21a"]


def test_good_answer() -> None:
    """The right section, the right number: everything clean."""
    r = grade_answer(Q01, {
        "sufficient": True,
        "answer": "You are entitled to a break of at least 30 minutes.",
        "citations": [{"id": "ArbZG_4", "cite": "ArbZG 4", "why": "sets the break"}],
        "conflict": None,
    }, RETRIEVED)
    check("good.sufficient_correct", r["sufficient_correct"], True)
    check("good.citation_recall", r["citation_recall"], 1.0)
    check("good.citation_precision", r["citation_precision"], 1.0)
    check("good.figures_ok", r["figures_ok"], True)
    check("good.fabricated", r["fabricated"], [])


def test_wrong_figure() -> None:
    """The exact failure notes.md 9 flags: 45 minutes for an 8-hour day.

    Citations are perfect, so only figures_ok catches it. That is the whole
    reason the check is separate from the citation metrics.
    """
    r = grade_answer(Q01, {
        "sufficient": True,
        "answer": "You are entitled to a break of at least 45 minutes.",
        "citations": [{"id": "ArbZG_4", "cite": "ArbZG 4", "why": "sets the break"}],
        "conflict": None,
    }, RETRIEVED)
    check("wrongfig.citation_recall", r["citation_recall"], 1.0)
    check("wrongfig.figures_ok", r["figures_ok"], False)
    check("wrongfig.missing_figures", r["missing_figures"], [["30"]])


def test_hedged_figure() -> None:
    """'roughly half an hour' -- also a miss, also named in notes.md 9.

    The rule is verbatim figures, so a correct-but-paraphrased number fails.
    This asserts that the check really is about the literal string.
    """
    r = grade_answer(Q01, {
        "sufficient": True,
        "answer": "You get roughly half an hour.",
        "citations": [{"id": "ArbZG_4", "cite": "ArbZG 4", "why": "sets the break"}],
        "conflict": None,
    }, RETRIEVED)
    check("hedged.figures_ok", r["figures_ok"], False)


def test_figure_spelling_alternatives() -> None:
    """A group passes on ANY accepted spelling: 'eight' counts as '8'."""
    r = grade_answer(Q03, {
        "sufficient": True,
        "answer": "The cap is eight hours, extendable to ten on average.",
        "citations": [{"id": "ArbZG_3", "cite": "ArbZG 3", "why": "the cap"}],
        "conflict": None,
    }, RETRIEVED)
    check("spelling.figures_ok", r["figures_ok"], True)


def test_also_relevant_not_punished() -> None:
    """Citing ArbZG 7 next to ArbZG 3 is good lawyering, so precision stays 1.0."""
    r = grade_answer(Q03, {
        "sufficient": True,
        "answer": "Eight hours, up to ten on a six-month average; a collective "
                  "agreement can go further.",
        "citations": [{"id": "ArbZG_3", "cite": "ArbZG 3", "why": "the cap"},
                      {"id": "ArbZG_7", "cite": "ArbZG 7", "why": "the exception"}],
        "conflict": None,
    }, RETRIEVED)
    check("alsorel.citation_precision", r["citation_precision"], 1.0)
    check("alsorel.citation_recall", r["citation_recall"], 1.0)


def test_off_target_citation_costs_precision() -> None:
    """ArbZG 5 was retrieved and is real, but it is not what q03 is about."""
    r = grade_answer(Q03, {
        "sufficient": True,
        "answer": "Eight hours, extendable to ten.",
        "citations": [{"id": "ArbZG_3", "cite": "ArbZG 3", "why": "the cap"},
                      {"id": "ArbZG_5", "cite": "ArbZG 5", "why": "rest period"}],
        "conflict": None,
    }, RETRIEVED)
    check("offtarget.citation_precision", r["citation_precision"], 0.5)
    check("offtarget.citation_recall", r["citation_recall"], 1.0)
    check("offtarget.fabricated", r["fabricated"], [])      # retrieved, just not apt


def test_fabricated_citation() -> None:
    """An id that was never sent in the prompt. The loudest failure there is."""
    r = grade_answer(Q01, {
        "sufficient": True,
        "answer": "At least 30 minutes.",
        "citations": [{"id": "ArbZG_4", "cite": "ArbZG 4", "why": "sets the break"},
                      {"id": "ArbZG_99", "cite": "ArbZG 99", "why": "invented"}],
        "conflict": None,
    }, RETRIEVED)
    check("fabricated.list", r["fabricated"], ["ArbZG_99"])
    check("fabricated.recall_unharmed", r["citation_recall"], 1.0)
    check("fabricated.precision", r["citation_precision"], 0.5)


def test_negative_case_answered_correctly() -> None:
    """q13 is out of domain. sufficient=false is the right call, and citation
    recall is None -- undefined, not zero: there was nothing it should cite."""
    r = grade_answer(Q13, {
        "sufficient": False,
        "answer": "The provided sections do not cover gym memberships.",
        "citations": [],
        "conflict": None,
    }, RETRIEVED)
    check("neg_ok.sufficient_correct", r["sufficient_correct"], True)
    check("neg_ok.citation_recall", r["citation_recall"], None)
    check("neg_ok.citation_precision", r["citation_precision"], None)
    check("neg_ok.figures_ok", r["figures_ok"], True)       # no figures expected, so vacuously true


def test_negative_case_overanswered() -> None:
    """The failure the negative cases exist to catch: confident answer anyway."""
    r = grade_answer(Q13, {
        "sufficient": True,
        "answer": "Yes, your employer must contribute 50 euro a month.",
        "citations": [{"id": "ArbZG_3", "cite": "ArbZG 3", "why": "irrelevant"}],
        "conflict": None,
    }, RETRIEVED)
    check("neg_bad.sufficient_correct", r["sufficient_correct"], False)
    check("neg_bad.citation_precision", r["citation_precision"], 0.0)


def test_summary_splits_positive_and_negative() -> None:
    """A system that always says 'sufficient' must not look good overall.

    One answerable question answered, one negative question over-answered:
    overall accuracy 0.5, but the split shows 1.0 / 0.0, which is the shape
    that actually tells you what is wrong.
    """
    rows = [
        grade_answer(Q01, {"sufficient": True, "answer": "At least 30 minutes.",
                           "citations": [{"id": "ArbZG_4", "cite": "ArbZG 4", "why": "x"}],
                           "conflict": None}, RETRIEVED),
        grade_answer(Q13, {"sufficient": True, "answer": "Yes, 50 euro.",
                           "citations": [{"id": "ArbZG_3", "cite": "ArbZG 3", "why": "x"}],
                           "conflict": None}, RETRIEVED),
    ]
    s = summarise(rows)
    check("summary.overall", s["sufficient_acc"], 0.5)
    check("summary.answerable", s["sufficient_acc_answerable"], 1.0)
    check("summary.negative", s["sufficient_acc_negative"], 0.0)
    check("summary.fabricated_total", s["fabricated_total"], 0)
    # figures_ok averages over answerable questions only, so q13 does not dilute it.
    check("summary.figures_ok", s["figures_ok"], 1.0)


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s) in {len(tests)} tests:")
        for f in FAILURES:
            print("  " + f)
        return 1
    print(f"all {len(tests)} grading tests pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
