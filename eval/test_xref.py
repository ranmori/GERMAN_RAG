"""Tests for the cross-reference graph (02b) and the expansion (04). No API,
no model, no index needed.

Why this exists: the reference classifier is the kind of code that fails
SILENTLY. A mis-parsed reference does not crash -- it invents an edge that
does not exist, or drops one that does, and retrieval just gets quietly worse.
Two such bugs were already caught by hand while building it, and both are
pinned here as regression tests:

  1. "§ 5 Abs. 3 des Betriebsverfassungsgesetzes" is NOT a reference to
     ArbZG § 5. The first classifier read it as one, because its guard against
     an external law name could not step over the period in "Abs." That single
     bug made ArbZG § 18 look reachable by expansion when it is in fact an
     isolated node, which is the opposite of the truth and would have sent the
     next person chasing a fix that cannot work.

  2. "entgegen § 9" is a PENALTY listing, not a derogation. ArbZG § 22
     enumerates nearly every § in the statute that way, so treating those as
     ordinary edges makes § 22 a neighbour of everything, and it then crowds
     out the section expansion is trying to reach.

The expansion tests use a hand-built fake index and a stubbed score function,
so they assert the ORDERING POLICY -- derogations ahead of plain references,
cosine only as a tie-break -- without loading a 500 MB model.

Run it:
    py eval/test_xref.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARA = "§"

FAILURES: list[str] = []
SKIPPED: list[str] = []


CHECKS = 0


def check(label: str, got, want) -> None:
    """Record rather than raise, so one run reports every failure at once."""
    global CHECKS
    CHECKS += 1
    if got != want:
        FAILURES.append(f"{label}: got {got!r}, wanted {want!r}")


def _load(path: Path, name: str):
    """Import a module whose filename starts with a digit."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


xref = _load(ROOT / "scripts" / "02b_xref.py", "xref02b")
s04 = _load(ROOT / "scripts" / "04_search.py", "search04")


def rec(cid: str, section: str, text: str, law: str = "ArbZG") -> dict:
    """A minimal chunk record: only the fields the classifier reads."""
    return {"id": cid, "law": law, "section": section, "text": text,
            "title": "", "law_title": law, "source_url": ""}


# --------------------------------------------------------------------------
# 1. reference classification
# --------------------------------------------------------------------------

KNOWN = {f"ArbZG_{n}" for n in
         ["3", "4", "5", "6", "7", "9", "10", "13", "14", "18", "22"]}


def classify(text: str, *, section: str = "§ 99"):
    """Classify the refs in one body of text. Returns {target: kind}."""
    intra, ext = xref.classify_refs(rec("ArbZG_99", section, text), KNOWN)
    return intra, ext


# THE BUG THAT MATTERED. ArbZG § 18's real wording. The law name sits after
# "Abs. 3", so a guard that forbids periods never sees it.
intra, ext = classify(
    f"Dieses Gesetz ist nicht anzuwenden auf leitende Angestellte im Sinne "
    f"des {PARA} 5 Abs. 3 des Betriebsverfassungsgesetzes sowie Chefaerzte,")
check("external ref creates no intra-law edge", intra, {})
check("external ref is counted as external", ext, 1)

# The other external shape in the corpus: no subdivision in between.
intra, ext = classify(f"Besatzungsmitglieder im Sinne des {PARA} 3 des "
                      f"Seearbeitsgesetzes gilt anstelle dieses Gesetzes")
check("external ref without Abs. creates no edge", intra, {})

# A plain internal reference.
intra, _ = classify(f"Die Arbeitszeit nach {PARA} 3 Satz 1 darf verlaengert werden")
check("plain intra-law ref", intra, {"ArbZG_3": "plain"})

# Derogations, both the lower-case mid-clause form and the capitalised
# sentence-initial form that opens ArbZG § 10(2) and (3).
intra, _ = classify(f"duerfen Arbeitnehmer an Sonn- und Feiertagen abweichend "
                    f"von {PARA} 9 beschaeftigt werden")
check("derogation: 'abweichend von'", intra, {"ArbZG_9": "derogation"})

intra, _ = classify(f"(2) Abweichend von {PARA} 9 duerfen Arbeitnehmer in "
                    f"Baeckereien beschaeftigt werden")
check("derogation: sentence-initial 'Abweichend von'", intra,
      {"ArbZG_9": "derogation"})

# Penalties. ArbZG § 22's real shape.
intra, _ = classify(f"5. entgegen {PARA} 9 Abs. 1 Arbeitnehmer beschaeftigt,")
check("penalty: 'entgegen'", intra, {"ArbZG_9": "penalty"})

# Precedence: ArbZG § 13 really does both, and the derogation is the edge
# worth retrieving on.
intra, _ = classify(
    f"2. ueber die Ausnahmen nach {PARA} 10 hinaus weitere Ausnahmen "
    f"abweichend von {PARA} 9 zuzulassen")
check("derogation wins over plain for the same target",
      intra.get("ArbZG_9"), "derogation")
check("the plain ref in the same sentence is still an edge",
      intra.get("ArbZG_10"), "plain")

# A § list must yield every member, not just the first.
intra, _ = classify(f"Die {PARA}{PARA} 3, 4 und 5 bleiben unberuehrt")
check("list of sections yields all members", sorted(intra),
      ["ArbZG_3", "ArbZG_4", "ArbZG_5"])

# Self-references and unindexed targets are not edges.
intra, _ = classify(f"Absatz 1 gilt auch fuer {PARA} 7 Satz 2", section=f"{PARA} 7")
check("self-reference is not an edge", intra, {})

intra, _ = classify(f"wie in {PARA} 77 bestimmt")
check("reference to an unindexed § is dropped", intra, {})


# --------------------------------------------------------------------------
# 2. graph assembly
# --------------------------------------------------------------------------

chunks = [
    rec("ArbZG_9", f"{PARA} 9", "Arbeitnehmer duerfen an Sonn- und Feiertagen "
                                "nicht beschaeftigt werden."),
    rec("ArbZG_10", f"{PARA} 10", f"Abweichend von {PARA} 9 duerfen "
                                  f"Arbeitnehmer in Baeckereien arbeiten."),
    rec("ArbZG_22", f"{PARA} 22", f"Ordnungswidrig handelt, wer entgegen "
                                  f"{PARA} 9 Abs. 1 Arbeitnehmer beschaeftigt."),
    rec("ArbZG_4", f"{PARA} 4", f"Die Ruhepausen nach {PARA} 9 bleiben "
                                f"unberuehrt."),
    rec("ArbZG_18", f"{PARA} 18", f"Dieses Gesetz ist nicht anzuwenden auf "
                                  f"Chefaerzte im Sinne des {PARA} 5 Abs. 3 "
                                  f"des Betriebsverfassungsgesetzes."),
]
g = xref.build(chunks)

check("derogated_by names only the derogating §",
      g["derogated_by"].get("ArbZG_9"), ["ArbZG_10"])
check("penalty edge is recorded, not discarded",
      g["edge_kind"]["ArbZG_22"]["ArbZG_9"], "penalty")
check("a § whose only refs are external is isolated",
      "ArbZG_18" in g["isolated"], True)
check("cited_by collects every inbound edge regardless of kind",
      g["cited_by"].get("ArbZG_9"), sorted(["ArbZG_10", "ArbZG_22", "ArbZG_4"]))
check("neighbours are symmetric", xref.neighbours(g, "ArbZG_10"), {"ArbZG_9"})


# --------------------------------------------------------------------------
# 3. expansion ordering policy
# --------------------------------------------------------------------------
# The fake index mirrors q19's real shape: the gold derogation (ArbZG_10) has
# the LOWEST cosine of all the candidates, exactly as in the corpus, where it
# sits at rank 32 with 0.753. If expansion ranked by similarity it would be
# cut; the test is that it is not.

FAKE_SIMS = {
    "ArbZG_9": 0.769,     # primary hit
    "ArbZG_14": 0.765,    # plain neighbour, higher cosine than gold
    "ArbZG_4": 0.760,     # plain neighbour, higher cosine than gold
    "ArbZG_22": 0.758,    # PENALTY neighbour -- must be excluded entirely
    "ArbZG_10": 0.753,    # the derogation we are trying to reach: lowest
}
fake_chunks = [rec(cid, f"{PARA} {cid.split('_')[1]}", "") for cid in FAKE_SIMS]
fake_index = {"chunks": fake_chunks, "meta": {"count": len(fake_chunks)}}

fake_graph = {
    "cites": {"ArbZG_10": ["ArbZG_9"], "ArbZG_22": ["ArbZG_9"],
              "ArbZG_14": ["ArbZG_9"], "ArbZG_4": ["ArbZG_9"]},
    "cited_by": {"ArbZG_9": ["ArbZG_10", "ArbZG_22", "ArbZG_14", "ArbZG_4"]},
    "edge_kind": {"ArbZG_10": {"ArbZG_9": "derogation"},
                  "ArbZG_22": {"ArbZG_9": "penalty"},
                  "ArbZG_14": {"ArbZG_9": "plain"},
                  "ArbZG_4": {"ArbZG_9": "plain"}},
    "derogated_by": {"ArbZG_9": ["ArbZG_10"]},
    "isolated": [],
}

# Stub the embedding call: these tests are about ordering, not vectors.
s04.score_all = lambda index, question: [
    FAKE_SIMS[c["id"]] for c in index["chunks"]]

primary = [dict(fake_chunks[0], score=0.769, rank=1, mode="semantic")]

out = s04.expand_xref_hits(fake_index, "q", primary, fake_graph, 1)
check("one slot goes to the derogation, not the higher-cosine plain ref",
      [h["id"] for h in out], ["ArbZG_9", "ArbZG_10"])
check("the appended hit records which § reached it", out[1]["via"], "ArbZG_9")
check("the appended hit records the edge kind", out[1]["via_kind"], "derogation")

out = s04.expand_xref_hits(fake_index, "q", primary, fake_graph, 3)
check("penalty-only neighbour is never appended",
      "ArbZG_22" in [h["id"] for h in out], False)
check("after the derogation, plain refs follow by descending cosine",
      [h["id"] for h in out], ["ArbZG_9", "ArbZG_10", "ArbZG_14", "ArbZG_4"])
check("ranks continue the primary numbering",
      [h["rank"] for h in out], [1, 2, 3, 4])

# The constraint that protects q20/q21/q22, whose gold sits at rank exactly 5.
many = [dict(c, score=FAKE_SIMS[c["id"]], rank=i + 1, mode="semantic")
        for i, c in enumerate(fake_chunks[:2])]
out = s04.expand_xref_hits(fake_index, "q", many, fake_graph, 2)
check("expansion appends and never displaces the primary run",
      [h["id"] for h in out][:2], [h["id"] for h in many])

check("limit 0 is a no-op",
      s04.expand_xref_hits(fake_index, "q", primary, fake_graph, 0), primary)
check("no candidates leaves the run untouched",
      s04.expand_xref_hits(fake_index, "q", primary,
                           {"cites": {}, "cited_by": {}, "edge_kind": {},
                            "derogated_by": {}}, 3),
      primary)


# --------------------------------------------------------------------------
# 4. the real corpus, when it has been built
# --------------------------------------------------------------------------
# data/ is derived and not in version control, so these skip on a fresh clone
# rather than fail. They are the ones that pin the findings in notes.md 12.

corpus = ROOT / "data" / "chunks.jsonl"
if corpus.exists():
    real = xref.build(xref.load_chunks(corpus))
    check("ArbZG 18 is isolated in the real corpus (notes.md 12)",
          "ArbZG_18" in real["isolated"], True)
    check("ArbZG 10 derogates from ArbZG 9 in the real corpus",
          "ArbZG_10" in real["derogated_by"].get("ArbZG_9", []), True)
    check("ArbZG 22's edge to ArbZG 9 is a penalty, so it is excluded",
          real["edge_kind"]["ArbZG_22"].get("ArbZG_9"), "penalty")
else:
    SKIPPED.append(f"real-corpus checks: {corpus} not built "
                   f"(run steps 1-2, then 02b)")


# --------------------------------------------------------------------------

def main() -> int:
    for s in SKIPPED:
        print(f"SKIP  {s}")
    if FAILURES:
        print(f"\n{len(FAILURES)} failure(s):")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print(f"all {CHECKS} xref checks pass"
          f"{f' ({len(SKIPPED)} group(s) skipped)' if SKIPPED else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
