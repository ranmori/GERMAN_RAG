"""Step 4: given a question, return the § most likely to answer it.

This is the *retrieval* half of RAG. It does not answer anything -- it hands
step 5 a short list of sections and lets the model read them. Keeping the two
apart is what makes a wrong answer debuggable: if the right § is not in this
list, no prompt in step 5 can save it, and the fix belongs here.

How it works, in one line: embed the question the same way the chunks were
embedded, then `vectors @ q` and take the largest dot products. Because
03_embed.py normalised every vector, that dot product *is* cosine similarity,
and 82 x 768 floats make the whole search a sub-millisecond matrix multiply.

Four things this script is careful about, each of them a quiet-failure trap
rather than a crash:

1. THE QUERY PREFIX COMES FROM meta.json. E5 was trained with "query: " on
   questions and "passage: " on documents; omit it and retrieval degrades
   with no error to notice. 03_embed.py wrote the prefix it used into the
   index metadata, so this script reads it back rather than hardcoding a
   second copy that could drift. One definition, used by writer and reader.

2. THE MODEL COMES FROM meta.json TOO. Encoding a question with a different
   model than the chunks were encoded with produces perfectly well-formed
   numbers and meaningless rankings.

3. STALE INDEX DETECTION. meta.json stores a digest of chunks.jsonl. If the
   laws have been re-parsed since the index was built, row 7 of vectors.npy
   may no longer be the chunk we print as hit 7 -- i.e. a wrong citation that
   looks right. We check, and refuse rather than cite.

4. NO ABSOLUTE SCORE CUTOFF. E5 cosines sit in a narrow high band: ~0.94 for
   a close match and ~0.90 for an unrelated law (see notes.md §5). A
   `if score < 0.8: reject` filter would reject nothing, ever, while looking
   like a safety net. Only the *ranking* carries information. What we print
   instead is the MARGIN between hit 1 and hit 2, which does say something
   about confidence -- and the real "I don't know" has to come from step 5
   judging the retrieved text.

Modes (`--mode`): `semantic` (default) is the vector search above. `bm25` is
the classic keyword baseline, no embeddings, no torch -- notes.md wants it as
something to measure against, since § numbers and exact terms like
"Mindestlohn" are where keyword search wins. `hybrid` fuses the two by RANK,
not by score: see fuse_rrf() for why adding the scores would be wrong.

Run it:
    PYTHONUTF8=1 PYTHONIOENCODING=utf-8 py scripts/04_search.py "wie lange Pause bei 8 Stunden?"
    py scripts/04_search.py --mode bm25 "Mindestlohn 2025"       # no torch needed
    py scripts/04_search.py --index data/index-text "Urlaubsanspruch"
    py scripts/04_search.py                                      # REPL, loads the model once

Step 5 reuses the functions here (load_index / search / format_hits). The
filename starts with a digit, so it cannot be `import`ed by name; load it with
importlib.util.spec_from_file_location, or call this script with --json.
"""
import argparse                 # command-line flags
import hashlib                  # SHA-256, to recompute the stale-index digest
import json                     # read chunks.jsonl / meta.json, write --json output
import math                     # math.log, for the BM25 idf
import re                       # the tokeniser regex
import sys                      # stderr warnings and the process exit code
from collections import Counter # term-frequency and document-frequency counting
from pathlib import Path        # OS-independent paths

ROOT = Path(__file__).resolve().parent.parent   # project root, two levels up
CHUNKS = ROOT / "data" / "chunks.jsonl"         # step 2's output: the § records
INDEX_DIR = ROOT / "data" / "index"             # default index built by step 3
XREFS = ROOT / "data" / "xrefs.json"            # step 2b's citation graph

# Below this top1-top2 cosine gap, the top hit is not meaningfully ahead of
# the runner-up. This is NOT a relevance threshold (see point 4 above) -- it
# says "these two are tied", which is a reason to show both to step 5, never a
# reason to drop either.
TIE_MARGIN = 0.005


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def load_chunks(path: Path = CHUNKS) -> list[dict]:
    """Read chunks.jsonl into a list of dicts, in file order."""
    with path.open(encoding="utf-8") as fh:                        # explicit UTF-8 for the umlauts
        return [json.loads(line) for line in fh if line.strip()]   # one JSON object per non-blank line


def file_digest(path: Path) -> str:
    """Same digest 03_embed.py stored. Must stay byte-identical in behaviour."""
    # Any change to the algorithm or the truncation length here would make
    # every existing index look stale, so this mirrors step 3 exactly.
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_index(index_dir: Path = INDEX_DIR, *, strict: bool = True) -> dict:
    """Read vectors + metadata + the chunks they point at, and verify they agree.

    Returns a dict with keys: meta, vectors (or None for bm25-only use),
    chunks (in index row order), index_dir.

    The verification is the point of this function. An index whose rows no
    longer line up with chunks.jsonl does not look broken -- it produces
    confident citations of the wrong §.
    """
    meta_path = index_dir / "meta.json"          # the metadata step 3 wrote
    if not meta_path.exists():                   # no index at all: say what to run, don't traceback
        raise SystemExit(f"no index at {index_dir} -- run scripts/03_embed.py first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))   # model name, prefixes, digest, row ids

    if not CHUNKS.exists():                      # the vectors are useless without the text they point at
        raise SystemExit(f"no chunks at {CHUNKS} -- run scripts/02_parse.py first")
    records = load_chunks()                      # the current § records
    by_id = {r["id"]: r for r in records}        # id -> record, for the row-order rebuild below

    problems = []                                # collect every problem, so one run reports them all
    digest = file_digest(CHUNKS)                 # what chunks.jsonl hashes to right now
    if digest != meta.get("chunks_digest"):      # .get() tolerates an old index written without the field
        problems.append(
            f"chunks.jsonl has changed since the index was built "
            f"({digest} != {meta.get('chunks_digest')}); re-run scripts/03_embed.py"
        )
    missing = [i for i in meta["ids"] if i not in by_id]   # ids the index knows but the chunks no longer have
    if missing:
        problems.append(f"{len(missing)} indexed ids are gone from chunks.jsonl, "
                        f"e.g. {missing[:3]}")   # show a few examples rather than a wall of ids
    if problems:
        head = "stale index:\n  " + "\n  ".join(problems)   # one indented bullet per problem
        if strict:                               # the default: refuse to cite from a mismatched index
            raise SystemExit(head + "\n(pass --allow-stale to search anyway)")
        print(f"WARNING: {head}\n", file=sys.stderr)   # stderr, so --json output stays machine-parsable

    # Chunks in row order: index position i <-> vectors[i]. Anything the index
    # knows about but chunks.jsonl lost becomes a placeholder, so row
    # alignment survives a non-strict run instead of shifting every citation.
    chunks = [by_id.get(i, {"id": i, "law": "?", "law_title": "?", "section": "?",
                            "title": "(missing from chunks.jsonl)", "text": "",
                            "source_url": ""})
              for i in meta["ids"]]              # iterate the STORED id order, not the file order
    # vectors is None for now: bm25 mode never needs them, so loading numpy is
    # deferred to load_vectors().
    return {"meta": meta, "chunks": chunks, "vectors": None, "index_dir": index_dir}


def load_vectors(index: dict) -> "object":
    """Attach vectors.npy to a loaded index (lazy: bm25 mode never needs it)."""
    if index["vectors"] is None:                 # load once, then reuse on later calls
        import numpy as np                       # imported here so bm25 mode needs no numpy
        vectors = np.load(index["index_dir"] / "vectors.npy")   # the matrix, one row per chunk
        if vectors.shape[0] != len(index["chunks"]):            # rows must match the stored id list exactly
            raise SystemExit(
                f"index corrupt: {vectors.shape[0]} vectors but "
                f"{len(index['chunks'])} ids in meta.json")
        index["vectors"] = vectors               # cache on the index dict (mutating it on purpose)
    return index["vectors"]


# --------------------------------------------------------------------------
# semantic search
# --------------------------------------------------------------------------

_MODEL_CACHE: dict[str, object] = {}   # model name -> loaded model; module-level so the REPL loads once


def get_model(name: str):
    """Load (and cache) the SentenceTransformer named in the index metadata.

    Cached because loading it costs ~10s and the REPL would otherwise pay that
    per question.
    """
    if name not in _MODEL_CACHE:                 # first question only
        try:
            from sentence_transformers import SentenceTransformer   # deferred: a heavy, torch-backed import
        except ImportError as exc:               # explain the two ways out instead of tracebacking
            raise SystemExit(f"missing dependency: {exc}\n"
                             f"  py -m pip install sentence-transformers\n"
                             f"  (or use --mode bm25, which needs neither)")
        _MODEL_CACHE[name] = SentenceTransformer(name)   # keyed by name, so two indexes can coexist in one process
    return _MODEL_CACHE[name]


def embed_query(index: dict, question: str):
    """Encode one question into the same space as the chunks.

    The prefix and the model name both come from meta.json. Hardcoding either
    here is the bug this project keeps warning about: a second definition that
    silently drifts from the one that built the index.
    """
    model = get_model(index["meta"]["model"])              # the exact model the chunks were encoded with
    prefix = index["meta"].get("query_prefix", "")         # "query: " for E5; "" for a model without prefixes
    vec = model.encode([prefix + question],                # encode() wants a list, so pass a one-item list
                       normalize_embeddings=True,          # length 1, matching the stored vectors
                       convert_to_numpy=True)[0]           # [0] unwraps the single result row
    return vec.astype("float32")                           # same dtype as vectors.npy, so the dot product needs no upcast


def search_semantic(index: dict, question: str, k: int) -> list[dict]:
    """The vector search: cosine against every chunk, keep the k largest."""
    import numpy as np                    # local import, so bm25 mode stays numpy-free
    vectors = load_vectors(index)          # (count, dim) matrix, loaded on first use
    q = embed_query(index, question)       # (dim,) question vector
    sims = vectors @ q                      # normalised, so this is cosine
    # Negate so the ascending argsort becomes descending, then take the first k.
    top = np.argsort(-sims)[:k]
    # Return rows and scores only; search() attaches the chunk records later.
    # int()/float() convert numpy scalars so the result stays JSON-serialisable.
    return [{"row": int(i), "score": float(sims[i])} for i in top]


def score_all(index: dict, question: str) -> list[float]:
    """Cosine of the question against every chunk, in row order.

    search_semantic already computes this and throws away everything below k.
    Expansion needs the discarded tail -- the whole point is to reach a § that
    similarity ranked 32nd -- so this returns the full vector. It costs nothing
    extra: the matmul over 82x768 floats is the same one either way.
    """
    vectors = load_vectors(index)
    q = embed_query(index, question)
    return [float(s) for s in (vectors @ q)]


# --------------------------------------------------------------------------
# cross-reference expansion
# --------------------------------------------------------------------------
# WHY. notes.md §12: derogation sections are phrased as departures from
# another § ("abweichend von § 9 ... in Bäckereien") and never restate their
# own subject, so there is nothing topical to embed. The § they override is a
# near-perfect match for the question and crowds them out. For q19 the gold
# § 10 sits at rank 32 with cosine 0.753 against a top hit of 0.778 -- far
# below any k worth paying for, and inside a score band too narrow to
# threshold. Similarity cannot reach it; the citation graph can.
#
# THE DESIGN DECISION THAT MATTERS: expansion APPENDS, it does not reallocate.
# Three questions (q20, q21, q22) have their gold section at rank exactly 5, so
# spending top-k slots on neighbours would buy q19 and lose those three. The
# expanded §§ are therefore extra, and the semantic top-k arrives untouched.
# The cost is prompt size, not recall -- which is the trade a reader can
# actually judge.

def load_xrefs(path: Path = XREFS) -> dict:
    """Load step 2b's graph. Missing file is an error, not a silent no-op:
    asking for expansion and getting none would look like the idea failed."""
    if not path.exists():
        raise SystemExit(f"missing {path}\n  run: py scripts/02b_xref.py")
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def xref_neighbours(graph: dict, chunk_id: str) -> set[str]:
    """Depth-1 neighbours in both directions.

    `cited_by` is the direction that reaches a derogation from the § it
    departs from (§ 9 -> § 10). `cites` is the one that reaches a definition
    from the § leaning on it. Both are one hop; nothing here is transitive,
    because two hops from ArbZG § 3 covers most of the statute.
    """
    return set(graph.get("cites", {}).get(chunk_id, ())) | \
        set(graph.get("cited_by", {}).get(chunk_id, ()))


def edge_kinds_between(graph: dict, a: str, b: str) -> set[str]:
    """The kinds of every edge joining a and b, in either direction."""
    ek = graph.get("edge_kind", {})
    kinds = set()
    if b in ek.get(a, {}):
        kinds.add(ek[a][b])
    if a in ek.get(b, {}):
        kinds.add(ek[b][a])
    return kinds


def expand_xref_hits(index: dict, question: str, hits: list[dict], graph: dict,
                     limit: int) -> list[dict]:
    """Append up to `limit` cross-referenced §§ to `hits`, best cosine first.

    The appended records carry `via` (which retrieved § pulled them in) and a
    rank continuing the primary run, so step 5's prompt and the eval can both
    tell a graph hit from a similarity hit.
    """
    if limit <= 0 or not hits:
        return hits

    present = {h["id"] for h in hits}
    derogated_by = graph.get("derogated_by", {})

    # Candidate set: every neighbour of every primary hit not already in the
    # run, tagged with which hit reached it, by what kind of edge, and from
    # how far up the primary run.
    #
    # ORDERING IS NOT BY COSINE, and that is the whole point. Ranking
    # candidates by similarity reproduced the original failure: for q19 the
    # slots went to § 14, § 11 and § 22 while the gold § 10 stayed out at
    # 0.753. Derogations are precisely the sections similarity cannot see, so
    # they are promoted ahead of plain references, and cosine is demoted to a
    # tie-break inside each tier.
    candidates: dict[str, dict] = {}
    for h in hits:
        for nb in xref_neighbours(graph, h["id"]):
            if nb in present:
                continue
            kinds = edge_kinds_between(graph, h["id"], nb)
            # A penalty-only edge is dropped: ArbZG § 22 lists nearly every §
            # under "entgegen", so it neighbours everything, and a
            # Bussgeldvorschrift is almost never the answer to a question
            # about what the law permits.
            if kinds and kinds <= {"penalty"}:
                continue
            # tier 0: nb departs from a retrieved § -- the case this exists for
            tier = 0 if nb in derogated_by.get(h["id"], ()) else 1
            prev = candidates.get(nb)
            if prev is None or (tier, h["rank"]) < (prev["tier"], prev["via_rank"]):
                candidates[nb] = {"tier": tier, "via": h["id"],
                                  "via_rank": h["rank"],
                                  "kind": "derogation" if tier == 0
                                          else "reference"}
    if not candidates:
        return hits

    sims = score_all(index, question)
    rows = {c["id"]: i for i, c in enumerate(index["chunks"])}
    ranked = sorted(candidates,
                    key=lambda cid: (candidates[cid]["tier"], -sims[rows[cid]]))

    out = list(hits)
    for cid in ranked[:limit]:
        meta = candidates[cid]
        rec = dict(index["chunks"][rows[cid]])
        rec["score"] = sims[rows[cid]]
        rec["rank"] = len(out) + 1          # continues the primary numbering
        rec["mode"] = f"{hits[0]['mode']}+xref"
        rec["via"] = meta["via"]            # the retrieved § that reached it
        rec["via_kind"] = meta["kind"]      # derogation or plain reference
        out.append(rec)
    return out


# --------------------------------------------------------------------------
# BM25 keyword baseline
# --------------------------------------------------------------------------
# Kept deliberately dependency-free and in this file: it exists to be the
# honest baseline the vector search has to beat at step 6. If semantic search
# cannot beat word counting on these questions, the embedding model is not
# earning its 2.5 GB.

# German legal text, tokenised for keyword matching: letters (incl. umlauts)
# and digits. "§ 3" would otherwise become the two tokens "§" and "3" --
# useless -- so _tokens() glues a § to its number first, because "§ 3" as a
# query term is exactly the case BM25 is supposed to win.
# The three alternatives: a glued § token, a word, or a bare number with an
# optional letter suffix ("3b"). Input is lowercased first, hence no A-Z.
_TOKEN = re.compile(r"§\d+[a-z]?|[a-zäöüß]+|\d+[a-z]?")


def _tokens(text: str) -> list[str]:
    """Lowercase the text and cut it into comparable keyword tokens."""
    # Close the gap in "§ 3" (and "§   3") so it survives as one token.
    text = re.sub(r"§\s*(\d+[a-z]?)", r"§\1", text.lower())
    out = []
    for m in _TOKEN.finditer(text):      # every non-overlapping match, in order
        out.append(m.group(0))           # the matched text itself
    return out                           # a list, not a set: repeats are the term frequency


def build_bm25(index: dict, fields: str | None = None) -> dict:
    """Term statistics over the corpus, in the index's row order.

    `fields` mirrors 03_embed.py's choice so the baseline reads the same text
    the vectors were built from; defaults to whatever the index recorded.
    """
    fields = fields or index["meta"].get("fields", "full")   # explicit argument wins, else the index's own setting
    docs = []                            # one Counter of token -> count per chunk
    for rec in index["chunks"]:          # index row order, so row numbers mean the same thing in both modes
        if fields == "text":
            raw = rec["text"]            # baseline: legal text only
        else:
            # Mirror 03_embed.py's "full" string, so both methods see the same words.
            raw = f"{rec['law_title']} ({rec['law']}) {rec['section']} {rec['title']}\n{rec['text']}"
        docs.append(Counter(_tokens(raw)))        # term frequencies for this chunk
    n = len(docs)                        # corpus size, i.e. the number of chunks
    df = Counter()                       # document frequency: in how many chunks each term appears
    for d in docs:
        df.update(d.keys())              # .keys() so a term counts once per document, not once per occurrence
    # Robertson/Sparck-Jones idf with the +1 smoothing that keeps very
    # common terms from going negative.
    idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    lengths = [sum(d.values()) for d in docs]     # token count per chunk, for length normalisation
    return {"docs": docs, "idf": idf, "lengths": lengths,
            "avg_len": sum(lengths) / max(1, n),  # max(1, n) avoids dividing by zero on an empty corpus
            "k1": 1.5,                            # term-frequency saturation; 1.2-2.0 is the standard range
            "b": 0.75}                            # how strongly length is normalised; 0.75 is the usual default


def search_bm25(bm: dict, question: str, k: int) -> list[dict]:
    """Score every chunk with Okapi BM25 and return the k best."""
    k1, b, avg = bm["k1"], bm["b"], bm["avg_len"]   # unpack once, out of the inner loop
    q_terms = _tokens(question)                      # tokenise the question the same way as the documents
    scores = []
    for row, doc in enumerate(bm["docs"]):           # every chunk, by row number
        dl = bm["lengths"][row]                      # this chunk's length in tokens
        s = 0.0                                      # the accumulating score
        for t in q_terms:                            # each query term contributes independently
            tf = doc.get(t)                          # how often it occurs in this chunk
            if not tf:                               # absent (None) or zero: contributes nothing
                continue
            # BM25: idf x saturating term frequency, with the denominator
            # penalising chunks longer than average (dl/avg > 1).
            s += bm["idf"].get(t, 0.0) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avg))
        scores.append(s)
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]   # row numbers, highest score first
    # Unlike cosine, a BM25 score of 0 means "shares no query term at all", so
    # dropping those is honest here and can return fewer than k hits.
    return [{"row": i, "score": scores[i]} for i in order if scores[i] > 0]


# --------------------------------------------------------------------------
# fusion
# --------------------------------------------------------------------------

def fuse_rrf(runs: list[list[dict]], k: int, rrf_k: int = 60) -> list[dict]:
    """Reciprocal-rank fusion: combine runs by RANK, never by score.

    Adding cosine to BM25 would be meaningless -- cosine here lives in a
    0.05-wide band near 0.9 while BM25 is an unbounded sum of term weights, so
    any weighted sum is dominated by whichever scale happens to be larger.
    RRF throws the scores away and keeps only the position: a chunk that both
    methods put near the top wins, which is the actual signal we want.

    score(d) = sum over runs of 1 / (rrf_k + rank(d)), rank 1-based.
    rrf_k = 60 is the value from the original paper; it flattens the
    difference between rank 1 and rank 2 so one run cannot dominate alone.
    """
    agg: dict[int, float] = {}           # row -> fused score
    seen: dict[int, dict] = {}           # row -> the per-run (rank, score) pairs, kept for display
    for run in runs:                     # each run is one method's ranked hit list
        for rank, hit in enumerate(run, start=1):   # start=1 because the formula is 1-based
            # Add this run's contribution; .get(..., 0.0) handles a row seen for the first time.
            agg[hit["row"]] = agg.get(hit["row"], 0.0) + 1.0 / (rrf_k + rank)
            # Two setdefaults: create the row's dict if new, then its "parts"
            # list if new, then append this run's rank and original score.
            seen.setdefault(hit["row"], {}).setdefault("parts", []).append(
                (rank, hit["score"]))
    order = sorted(agg, key=lambda r: -agg[r])[:k]  # rows by fused score, highest first
    return [{"row": r, "score": agg[r], "parts": seen[r]["parts"]} for r in order]


# --------------------------------------------------------------------------
# top level
# --------------------------------------------------------------------------

def search(index: dict, question: str, k: int = 5, mode: str = "semantic",
           bm: dict | None = None, expand_xref: int = 0,
           graph: dict | None = None) -> list[dict]:
    """Return the k best chunks for `question`, best first.

    Each hit is the chunk record plus `score`, `rank` and `mode`. No filtering
    by score happens anywhere in here -- see the module docstring, point 4.

    `expand_xref` appends up to that many cross-referenced §§ AFTER the k
    primary hits, so the result can be longer than k. The primary run is never
    displaced; see the expansion section above for why that matters.
    """
    if mode == "semantic":
        raw = search_semantic(index, question, k)                 # vectors only
    elif mode == "bm25":
        # `bm or build_bm25(index)` reuses prebuilt stats when the caller has
        # them (the REPL does) and builds them on demand otherwise.
        raw = search_bm25(bm or build_bm25(index), question, k)
    elif mode == "hybrid":
        # Fuse deeper runs than we return: a chunk ranked 8th by one method and
        # 2nd by the other should be able to surface, which it cannot if each
        # run is truncated to k first.
        depth = max(k * 4, 20)                                    # at least 20, more when k is large
        raw = fuse_rrf([search_semantic(index, question, depth),
                        search_bm25(bm or build_bm25(index), question, depth)], k)
    else:
        raise ValueError(f"unknown mode {mode!r}")                # a typo should fail, not default silently

    hits = []
    for rank, h in enumerate(raw, start=1):      # raw holds row numbers and scores; attach the real records
        rec = dict(index["chunks"][h["row"]])    # copy, so adding score/rank never mutates the cached chunk
        rec["score"] = h["score"]                # cosine, BM25 or fused score, depending on mode
        rec["rank"] = rank                       # 1-based position, for display and eval
        rec["mode"] = mode                       # which method produced this hit
        if "parts" in h:                         # hybrid only: the per-method ranks behind the fused score
            rec["parts"] = h["parts"]
        hits.append(rec)

    if expand_xref:
        # `graph or load_xrefs()` reuses a caller-held graph (the eval sweeps
        # 22 questions and should not re-read the file 22 times).
        hits = expand_xref_hits(index, question, hits,
                                graph or load_xrefs(), expand_xref)
    return hits


def format_hits(hits: list[dict], question: str, *, chars: int = 240,
                show_text: bool = True) -> str:
    """Human-readable result block. Step 5 builds its prompt from the records,
    not from this string."""
    if not hits:                                 # bm25 can legitimately return nothing
        return f'no hits for "{question}"'
    lines = [f'"{question}"  ({hits[0]["mode"]})', ""]   # header: the question and the mode, then a blank line
    for h in hits:
        # Rank, score in a fixed-width column so the numbers line up, then the citation.
        # `via` marks a hit the citation graph pulled in rather than
        # similarity, so a reader never mistakes it for a top-k match.
        tag = (f'  <- {h.get("via_kind", "xref")} from {h["via"]}'
               if h.get("via") else "")
        lines.append(f'{h["rank"]}. {h["score"]:7.4f}  {h["law"]} {h["section"]}'
                     f'  {h["title"]}{tag}')
        if show_text:
            body = " ".join(h["text"].split())   # collapse all whitespace, so the § fits on one line
            if len(body) > chars:                # too long: cut it
                # Trim at the last space before the limit, so no word is cut in half.
                body = body[:chars].rsplit(" ", 1)[0] + " ..."
            lines.append(f"            {body}")  # indented under its citation line
        lines.append(f'            {h["source_url"]}  [{h["id"]}]')   # the official link and the chunk id
    # The margin, not the absolute score, is what carries confidence here.
    # BM25/hybrid scores are not on a comparable scale, so this is semantic-only.
    if len(hits) > 1 and hits[0]["mode"] == "semantic":
        margin = hits[0]["score"] - hits[1]["score"]   # the gap between first and second place
        note = "  <- effectively tied, treat both as candidates" \
            if margin < TIE_MARGIN else ""            # flag a tie, never drop a hit
        lines.append("")
        lines.append(f"  top-2 margin {margin:+.4f}{note}")   # the + forces an explicit sign
    return "\n".join(lines)


def main() -> int:
    """Parse the flags, run one search or a REPL. Returns the exit code."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])   # first docstring line as --help text
    ap.add_argument("question", nargs="*", help="the question; omit for a REPL")   # nargs="*" so unquoted words also work
    ap.add_argument("-k", type=int, default=5, help="how many § to return")
    ap.add_argument("--mode", default="semantic",
                    choices=["semantic", "bm25", "hybrid"])             # choices= rejects typos
    ap.add_argument("--index", type=Path, default=INDEX_DIR,
                    help="index directory (try data/index-text to compare)")
    ap.add_argument("--chars", type=int, default=240,
                    help="how much of each § to print (0 for none)")
    ap.add_argument("--json", action="store_true",
                    help="machine-readable hits, for step 5 / eval")    # store_true = a flag, no value
    ap.add_argument("--allow-stale", action="store_true",
                    help="search even if chunks.jsonl no longer matches the index")
    ap.add_argument("--expand-xref", type=int, default=0, metavar="N",
                    help="append up to N cross-referenced § after the top-k "
                         "(needs data/xrefs.json from step 2b)")
    args = ap.parse_args()

    # strict is the inverse of the escape hatch: --allow-stale downgrades the
    # mismatch check from a hard exit to a warning.
    index = load_index(args.index, strict=not args.allow_stale)
    meta = index["meta"]                         # model name, prefixes, counts
    # Only build the keyword statistics when a mode actually needs them.
    bm = build_bm25(index) if args.mode in ("bm25", "hybrid") else None
    # Load the citation graph once, not once per question.
    graph = load_xrefs() if args.expand_xref else None

    if not args.json:                            # the banner would corrupt machine-readable output
        print(f"{meta['count']} § indexed  fields={meta['fields']}  "
              f"model={meta['model'] if args.mode != 'bm25' else 'none (bm25)'}")   # bm25 uses no model
        if args.mode != "bm25" and meta.get("query_prefix"):
            print(f"  query prefix {meta['query_prefix']!r} (from meta.json)")      # proof it was not hardcoded
        print()

    # Join the words back into one question; an empty argv means REPL mode.
    questions = [" ".join(args.question)] if args.question else []

    if questions:                                # one-shot mode
        for q in questions:
            hits = search(index, q, k=args.k, mode=args.mode, bm=bm,
                          expand_xref=args.expand_xref, graph=graph)
            if args.json:
                print(json.dumps({"question": q, "mode": args.mode,
                                  "index": str(args.index),   # str() because Path is not JSON-serialisable
                                  "hits": hits},
                                 ensure_ascii=False, indent=2))
            else:
                print(format_hits(hits, q, chars=args.chars,
                                  show_text=args.chars > 0))   # --chars 0 means citations only
        return 0

    # REPL: the model costs ~10s to load, so asking several questions in one
    # process is much nicer than re-running the script.
    print("Ask a question (blank line or Ctrl-C to quit).")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):    # Ctrl-D / Ctrl-C: quit cleanly, no traceback
            print()                              # end the half-written prompt line
            break
        if not q:                                # a blank line is the other way out
            break
        print()
        # The model and (for bm25/hybrid) the term statistics are already in
        # memory here, so each extra question costs milliseconds.
        print(format_hits(search(index, q, k=args.k, mode=args.mode, bm=bm,
                                 expand_xref=args.expand_xref, graph=graph), q,
                          chars=args.chars, show_text=args.chars > 0))
        print()
    return 0


# Run main() only when executed directly -- step 5 imports the functions above
# without triggering a search. sys.exit makes the return value the exit code.
if __name__ == "__main__":
    sys.exit(main())
