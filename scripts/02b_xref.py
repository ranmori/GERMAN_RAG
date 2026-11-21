"""Step 2b: build the intra-law cross-reference graph from chunks.jsonl.

WHY THIS EXISTS. notes.md names *derogation sections* as the failure with
teeth: a § phrased as a departure from another § ("abweichend von § 9 dürfen
Arbeitnehmer ... in Bäckereien ...") never restates its own subject, so a
topical embedding has nothing to match, and the § it overrides is a
near-perfect match that crowds it out. The fix candidate ranked cheapest and
likeliest there was to follow cross-references: if § 9 is retrieved, the §§
that cite § 9 should come along.

This script extracts that graph once, offline, with no model. Step 4 consumes
it via `--expand-xref`.

WHAT COUNTS AS A REFERENCE is the only subtle part, and getting it wrong is
silent rather than loud:

    "§ 5 Abs. 3 des Betriebsverfassungsgesetzes"

is NOT a reference to ArbZG § 5 -- it points at a different statute entirely.
A naive `§ (\\d+)` scan reads it as an intra-law edge and invents a link that
does not exist. The law name sits *after* the subdivision markers, so the
pattern that rejects these has to be able to step over "Abs. 3" / "Nr. 1" /
"Satz 2" -- which contain periods, and so defeat the obvious `[^.]*` guard.
That exact bug made ArbZG § 18 look reachable when it is not: all of its § refs
are external (BetrVG, SeeArbG), so it is an ISOLATED NODE -- it cites no ArbZG
§ and no ArbZG § cites it. See notes.md §12. No cross-reference method can
reach it, which is worth knowing before building one.

The graph is written to data/xrefs.json as a derived artifact rather than
folded into chunks.jsonl on purpose: chunks.jsonl is hashed into the index
metadata (`chunks_digest`), so adding a field there would invalidate every
built index and force a re-embed for a change the vectors do not depend on.

Run it:  PYTHONUTF8=1 py scripts/02b_xref.py
         PYTHONUTF8=1 py scripts/02b_xref.py --verbose   # classify every ref
"""
import argparse
import collections
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "chunks.jsonl"
OUT = ROOT / "data" / "xrefs.json"

PARA = "§"          # the section sign, as an escape so this file stays ASCII

# "§ 9", "§ 3 Abs. 1", "§§ 3, 4 und 5" -- group 2 catches the run of further
# numbers in a list so "§§ 9 bis 11" yields all of them, not just the first.
SEC = re.compile(PARA + r"{1,2}\s*(\d+[a-z]?)((?:\s*(?:,|und|bis)\s*\d+[a-z]?)*)")

# Subdivision markers that may sit between the number and a following law name.
# These are why the external-reference guard cannot simply forbid periods.
SUBDIV = r"(?:\s*(?:Abs\.|Absatz|Nr\.|Nummer|Satz|Halbsatz|S\.)\s*\d+[a-z]?)*"

# "des Betriebsverfassungsgesetzes", "der Straßenverkehrsordnung", "des SGB V".
# [^\W\d_] is "any letter" under re.UNICODE, which covers the umlauts without
# putting a literal one in this file.
LAWNAME = (r"\s*(?:des|der)\s+[^\W\d_][\w\-]*"
           r"(?:gesetzes|gesetzbuches|gesetzbuchs|buches|buchs|ordnung"
           r"|verordnung|vertrages|vertrags|abkommens)\b")

EXT_TAIL = re.compile(SUBDIV + LAWNAME, re.UNICODE)

# NOT ALL EDGES ARE EQUAL, and this is what makes the expansion work at all.
#
# A first attempt ranked expansion candidates by cosine, and it failed exactly
# the way the original retrieval failed: for q19 the three slots went to § 14,
# § 11 and § 22, and the gold § 10 -- the one derogation in the set -- was
# crowded out again at 0.753. Membership from the graph is not enough when the
# ORDER still comes from the broken signal. The edge kind is the ordering
# signal that does not come from similarity.
#
# German statute marks these lexically, in the words just before the §:
#   "abweichend von § 9 duerfen ..."    -> a real derogation      (24x here)
#   "entgegen § 9 Abs. 1 ..."           -> a PENALTY listing      (33x here)
# The second is the trap. ArbZG § 22 (Bussgeldvorschriften) enumerates nearly
# every § in the statute under "entgegen", so it is a neighbour of everything
# and, left in, it outranks the section we are actually trying to reach. A
# penalty provision is also almost never the answer to a question about what
# the law permits, so these edges are recorded and then excluded by default.
DEROGATION = re.compile(
    r"(?:abweichend(?:e[rsmn]?)?\s+von|abweichend|anstelle|"
    r"nicht\s+anzuwenden|gilt\s+nicht|ausnahme[nrs]?)\s*$", re.IGNORECASE)
PENALTY = re.compile(r"entgegen\s*$", re.IGNORECASE)

# How far back to look for a marker. The marker sits immediately before the
# § in practice ("abweichend von § 9"), but "Abweichend von § 9 duerfen
# Arbeitnehmer ..." can carry an Absatz number in between, so allow a little
# slack without reaching into the previous clause.
MARKER_WINDOW = 28


def load_chunks(path: Path = CHUNKS) -> list[dict]:
    """Read chunks.jsonl. Explicit UTF-8: the corpus is full of umlauts."""
    if not path.exists():
        raise SystemExit(f"missing {path}\n  run: py scripts/02_parse.py")
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def edge_kind(text: str, start: int) -> str:
    """Classify one reference from the words immediately before it.

    Returns "derogation", "penalty" or "plain". The window is deliberately
    short: a marker from the previous sentence says nothing about this §.
    """
    before = text[max(0, start - MARKER_WINDOW): start]
    # Drop a trailing subdivision marker so "abweichend von § 9 Abs. 1" and
    # "Abweichend von § 9" are treated alike, then test what precedes it.
    probe = re.sub(r"[\s(]*$", "", before)
    if PENALTY.search(probe):
        return "penalty"
    if DEROGATION.search(probe):
        return "derogation"
    return "plain"


def classify_refs(rec: dict, known: set[str], *, verbose: bool = False):
    """Split one record's § references into typed intra-law edges + an
    external-reference count.

    `known` is the set of chunk ids that actually exist, so a reference to a §
    we chose not to index (EStG has only § 3b) is dropped rather than becoming
    a dangling edge.

    Returns ({target_id: kind}, external_count). When the same § is referenced
    twice with different markers, "derogation" wins over "plain": ArbZG § 13
    both derogates from § 9 and mentions it plainly, and the derogation is the
    relationship worth retrieving on.
    """
    text = rec["text"]
    own = rec["section"].replace(PARA, "").strip()      # don't link a § to itself
    intra: dict[str, str] = {}
    external = 0
    PRECEDENCE = {"plain": 0, "penalty": 1, "derogation": 2}
    for m in SEC.finditer(text):
        nums = [m.group(1)] + re.findall(r"\d+[a-z]?", m.group(2) or "")
        tail = text[m.end(): m.end() + 90]              # enough to reach a law name
        if EXT_TAIL.match(tail):
            external += len(nums)
            if verbose:
                print(f"  EXT        {rec['id']:12s} {PARA}{nums} -> {tail[:42]!r}")
            continue
        kind = edge_kind(text, m.start())
        if verbose:
            ctx = text[max(0, m.start() - MARKER_WINDOW): m.start() + 6]
            print(f"  {kind:10s} {rec['id']:12s} {PARA}{nums} <- "
                  f"{ctx.replace(chr(10), ' ')!r}")
        for n in nums:
            target = f"{rec['law']}_{n}"
            if n == own or target not in known:
                continue
            if PRECEDENCE[kind] > PRECEDENCE.get(intra.get(target, "plain"), 0) \
                    or target not in intra:
                intra[target] = kind
    return intra, external


def build(chunks: list[dict], *, verbose: bool = False) -> dict:
    """Return the serialisable graph: cites, cited_by, and provenance."""
    known = {r["id"] for r in chunks}
    typed: dict[str, dict[str, str]] = {}        # src -> {target: kind}
    external = collections.Counter()
    for rec in chunks:
        intra, ext = classify_refs(rec, known, verbose=verbose)
        typed[rec["id"]] = intra
        if ext:
            external[rec["id"]] = ext

    cited_by: dict[str, set[str]] = collections.defaultdict(set)
    for src, targets in typed.items():
        for t in targets:
            cited_by[t].add(src)

    # derogated_by[X] = the §§ that depart from X. This is the map the
    # expansion actually ranks on: asked about Sunday work, § 9 is retrieved
    # and § 10 is what departs from it.
    derogated_by: dict[str, set[str]] = collections.defaultdict(set)
    for src, targets in typed.items():
        for t, kind in targets.items():
            if kind == "derogation":
                derogated_by[t].add(src)

    kinds = collections.Counter(k for ts in typed.values() for k in ts.values())

    # Isolated nodes are the headline diagnostic: a § with no edge in either
    # direction cannot be reached by expansion, however deep.
    isolated = sorted(i for i in known if not typed[i] and not cited_by[i])

    return {
        # `cites` keeps the plain id lists, so anything reading the graph
        # structurally does not have to know about edge kinds.
        "cites": {k: sorted(v) for k, v in sorted(typed.items()) if v},
        "cited_by": {k: sorted(v) for k, v in sorted(cited_by.items())},
        "edge_kind": {k: dict(sorted(v.items()))
                      for k, v in sorted(typed.items()) if v},
        "derogated_by": {k: sorted(v) for k, v in sorted(derogated_by.items())},
        "isolated": isolated,
        "external_refs": dict(external.most_common()),
        "stats": {
            "sections": len(chunks),
            "with_outbound": sum(1 for v in typed.values() if v),
            "with_external": len(external),
            "isolated": len(isolated),
            "edges": sum(len(v) for v in typed.values()),
            "derogation_edges": kinds["derogation"],
            "penalty_edges": kinds["penalty"],
            "plain_edges": kinds["plain"],
        },
    }


def neighbours(graph: dict, chunk_id: str) -> set[str]:
    """Both directions at depth 1: the §§ this one cites, and those citing it.

    Both directions matter and for different reasons. `cited_by` is what
    reaches a derogation from the § it overrides (§ 9 -> § 10). `cites` is what
    reaches a definition from the § that leans on it.
    """
    return set(graph.get("cites", {}).get(chunk_id, ())) | \
        set(graph.get("cited_by", {}).get(chunk_id, ()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chunks", type=Path, default=CHUNKS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--verbose", action="store_true",
                    help="print how every single § reference was classified")
    ap.add_argument("--dry-run", action="store_true", help="print, write nothing")
    args = ap.parse_args()

    chunks = load_chunks(args.chunks)
    graph = build(chunks, verbose=args.verbose)
    s = graph["stats"]

    print(f"{s['sections']} sections, {s['edges']} intra-law edges")
    print(f"  {s['derogation_edges']} derogation, {s['penalty_edges']} penalty "
          f"(excluded from expansion), {s['plain_edges']} plain")
    print(f"  {s['with_outbound']} cite another section of the same law")
    print(f"  {s['with_external']} cite an external statute")
    print(f"  {s['isolated']} isolated (unreachable by any expansion)")

    if graph["derogated_by"]:
        print("\nderogated_by (what expansion reaches from a retrieved §):")
        for tgt, srcs in graph["derogated_by"].items():
            print(f"   {tgt:12s} <- {', '.join(srcs)}")

    by_id = {r["id"]: r for r in chunks}
    if graph["isolated"]:
        print("\nisolated sections:")
        for i in graph["isolated"]:
            print(f"   {i:12s} {by_id[i]['title'][:52]!r}")

    sizes = [len(neighbours(graph, r["id"])) for r in chunks]
    print(f"\nneighbours per section: mean {statistics.mean(sizes):.1f}  "
          f"median {statistics.median(sizes):.0f}  max {max(sizes)}")
    print("widest fan-out (what --expand-xref would pull in):")
    for rec in sorted(chunks, key=lambda r: -len(neighbours(graph, r["id"])))[:5]:
        print(f"   {rec['id']:12s} {len(neighbours(graph, rec['id'])):2d}  "
              f"{rec['title'][:40]!r}")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        json.dump(graph, fh, ensure_ascii=False, indent=1, sort_keys=True)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
