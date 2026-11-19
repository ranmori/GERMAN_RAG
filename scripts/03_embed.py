"""Step 3: turn each § into a vector and save the index to disk.

Embedding means positioning a text in a space where distance is *meaning*,
so "wie lange Pause" lands near a § that says "Ruhepausen" despite sharing no
word. That is the whole point: a keyword index cannot do it, and German makes
it worse by compounding ("Arbeitszeitverlaengerung") so exact-match retrieval
misses constantly.

Three decisions worth knowing about, since each is a place this could quietly
go wrong rather than crash:

1. WHAT WE EMBED is not just `text`. notes.md asked whether to prefix
   law/section/title; we do, by default, because the title is usually the most
   topical sentence in the record ("Arbeitszeit der Arbeitnehmer" is a better
   summary of ArbZG § 3 than its first clause is). `--fields text` embeds the
   bare text so step 6 can measure whether that hunch was right. The choice is
   recorded in the index metadata, so a comparison can never silently compare
   two indexes built differently.

2. E5 MODELS NEED PREFIXES. intfloat/multilingual-e5-* were trained with
   "passage: " on documents and "query: " on questions, and they lose real
   accuracy without them. This is invisible: forget the prefix and you get
   slightly worse results forever, with nothing to debug. Hence PREFIXES
   lives here and `04_search.py` must read it from the metadata rather than
   hardcode its own.

3. NO FAISS. 82 chunks x 768 floats is a 250 KB matrix; brute-force cosine
   over it is well under a millisecond. An approximate-nearest-neighbour index
   would add a dependency and an approximation to save nothing measurable.
   We normalise the vectors at encode time, so cosine similarity IS the dot
   product, and search is one `vectors @ query`.

Run it:  PYTHONUTF8=1 py scripts/03_embed.py
"""
import argparse                          # command-line flags (--model, --fields, ...)
import hashlib                           # SHA-256, for the stale-index digest
import json                              # read chunks.jsonl, write meta.json
import platform                          # records the Python version in the metadata
import sys                               # sys.exit, to return a real process exit code
import time                              # wall-clock timing of load and encode
from datetime import datetime, timezone  # UTC timestamp for "built_at"
from pathlib import Path                 # OS-independent paths

ROOT = Path(__file__).resolve().parent.parent    # project root, two levels up
CHUNKS = ROOT / "data" / "chunks.jsonl"          # input: step 2's output
INDEX_DIR = ROOT / "data" / "index"              # default output directory for the index

DEFAULT_MODEL = "intfloat/multilingual-e5-base"  # multilingual so German works; "base" = 768 dims, ~1 GB

# Models trained with asymmetric prefixes. Keyed by substring of the model
# name. If a model isn't listed, it gets no prefix -- which is correct for
# paraphrase-* and most sentence-transformers models, and wrong only if a new
# prefixed family is added without a line here.
PREFIXES = {
    # E5: short symmetric markers on both sides.
    "e5": {"passage": "passage: ", "query": "query: "},
    # BGE: documents get nothing, queries get a full instruction sentence.
    "bge": {"passage": "", "query": "Represent this sentence for searching relevant passages: "},
}


def prefixes_for(model_name: str) -> dict[str, str]:
    """The passage/query prefixes this model was trained with."""
    low = model_name.lower()             # match case-insensitively against the table keys
    for key, pair in PREFIXES.items():   # substring match, so "intfloat/multilingual-e5-base" hits "e5"
        if key in low:
            return pair
    return {"passage": "", "query": ""}  # unknown model: no prefix, the safe default


def embed_text(rec: dict, fields: str) -> str:
    """Build the string that actually gets embedded for one chunk.

    `full` gives the model the citation context in words, not just the body:
    the law's name, the § number and the official title. `text` is the bare
    legal text, kept as the honest baseline to measure `full` against.
    """
    if fields == "text":
        return rec["text"]               # the baseline: legal text only
    if fields == "full":
        return (                         # header line of context, then a blank line, then the text
            f"{rec['law_title']} ({rec['law']}) "
            f"{rec['section']} {rec['title']}\n\n{rec['text']}"
        )
    # Fail loudly on a typo rather than silently embedding the wrong thing.
    raise ValueError(f"unknown --fields {fields!r}")


def load_chunks(path: Path) -> list[dict]:
    """Read chunks.jsonl into a list of dicts, preserving file order."""
    with path.open(encoding="utf-8") as fh:               # explicit UTF-8: the text is full of umlauts
        return [json.loads(line) for line in fh if line.strip()]   # skip blank lines, parse each JSON object


def file_digest(path: Path) -> str:
    """Hash of chunks.jsonl, stored so search can detect a stale index.

    Re-parsing the laws changes this; the index built from the old text does
    not announce itself as outdated otherwise. Cheap insurance against
    answering from vectors that no longer match the chunks they cite.
    """
    # 16 hex chars (64 bits) is far more than enough to notice an accidental
    # change; this is a change detector, not a security measure.
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> int:
    """Build the index. Returns a process exit code: 0 ok, 1 failed."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])   # reuse the docstring's first line as --help text
    ap.add_argument("--model", default=DEFAULT_MODEL)                   # any sentence-transformers model name
    ap.add_argument("--fields", default="full", choices=["full", "text"],
                    help="what to embed: 'full' prefixes law/section/title")   # choices= rejects typos for us
    ap.add_argument("--batch-size", type=int, default=16)               # lower it if the GPU/CPU runs out of memory
    ap.add_argument("--out", type=Path, default=None,
                    help="index directory (default data/index, or "
                         "data/index-<fields> when --fields text)")     # None means "derive it below"
    args = ap.parse_args()                                              # parse argv; exits with usage on an error

    if not CHUNKS.exists():              # fail with a useful instruction, not a traceback
        print(f"no chunks at {CHUNKS} -- run scripts/02_parse.py first")
        return 1

    # Imported here, not at module top, so --help works without torch loaded
    # (importing sentence_transformers takes several seconds).
    try:
        import numpy as np                                      # the array maths and .npy writer
        from sentence_transformers import SentenceTransformer    # wraps the model, tokeniser and pooling
    except ImportError as exc:           # turn a traceback into the install command
        print(f"missing dependency: {exc}")
        print("  py -m pip install sentence-transformers")
        return 1

    # Keep the two variants in separate directories, so building one never
    # overwrites the other and step 6 can compare them side by side.
    out_dir = args.out or (INDEX_DIR if args.fields == "full"
                           else INDEX_DIR.with_name(f"index-{args.fields}"))
    chunks = load_chunks(CHUNKS)         # the §§ to embed, in file order
    pref = prefixes_for(args.model)      # the prefix pair this model expects

    print(f"{len(chunks)} chunks, embedding {args.fields}, model {args.model}")
    if pref["passage"]:                  # only mention it when there is one, to keep the output quiet
        print(f"  passage prefix {pref['passage']!r}")

    t0 = time.time()                     # start the load timer
    model = SentenceTransformer(args.model)   # downloads on first use, then reads the local cache
    load_s = time.time() - t0            # how long the load took
    print(f"  model loaded in {load_s:.1f}s "
          f"(first run also downloads it, ~1 GB)")

    # One string per chunk, each with the passage prefix in front. List order
    # here is what defines the row order of the matrix below.
    texts = [pref["passage"] + embed_text(r, args.fields) for r in chunks]

    t0 = time.time()                     # restart the timer for the encode pass
    # normalize_embeddings=True is what makes dot product == cosine later.
    vectors = model.encode(
        texts,
        batch_size=args.batch_size,      # how many texts go through the model at once
        normalize_embeddings=True,       # scale every vector to length 1
        show_progress_bar=True,          # visible progress; the encode can take a minute on CPU
        convert_to_numpy=True,           # return a numpy array rather than torch tensors
    ).astype("float32")                  # halve the file size vs float64, at no accuracy cost that matters here
    encode_s = time.time() - t0          # how long the encoding took

    out_dir.mkdir(parents=True, exist_ok=True)      # create the index directory if it is new
    np.save(out_dir / "vectors.npy", vectors)       # the matrix: one row per chunk, in `chunks` order

    meta = {                                         # everything a reader needs to use these vectors correctly
        "model": args.model,                         # 04_search must encode questions with THIS model
        "fields": args.fields,                       # which variant this index is
        "dim": int(vectors.shape[1]),                # vector length, e.g. 768 (int() so JSON can serialise it)
        "count": int(vectors.shape[0]),              # number of chunks indexed
        "query_prefix": pref["query"],               # what 04_search must prepend to a question
        "passage_prefix": pref["passage"],           # what was prepended here, recorded for the record
        "chunks_digest": file_digest(CHUNKS),         # lets search detect that the chunks have changed since
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # UTC, so it is unambiguous
        "python": platform.python_version(),         # provenance, for reproducing an old index
        "encode_seconds": round(encode_s, 1),        # rough cost, useful when comparing models
        # Row order IS the mapping from vector to chunk. Stored explicitly so a
        # reordered chunks.jsonl can be detected instead of silently shifting
        # every citation by one.
        "ids": [r["id"] for r in chunks],
    }
    (out_dir / "meta.json").write_text(              # indent=2 so the file is readable/diffable by hand
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    mb = vectors.nbytes / 1e6                        # on-disk size of the matrix, in megabytes
    print(f"\n{vectors.shape[0]} x {vectors.shape[1]} vectors "
          f"({mb:.2f} MB) -> {out_dir}")
    # max(1, ...) guards against a division by zero on an empty corpus.
    print(f"  encoded in {encode_s:.1f}s "
          f"({encode_s / max(1, len(chunks)) * 1000:.0f} ms/chunk)")

    # A norm far from 1.0 means normalisation didn't happen, which would make
    # every cosine score in step 4 wrong but still plausible-looking.
    norms = np.linalg.norm(vectors, axis=1)          # axis=1 = length of each row
    print(f"  norms min {norms.min():.4f} max {norms.max():.4f} "
          f"(expect 1.0000)")

    # Cheap sanity check that the space is doing anything at all: the nearest
    # neighbour of a working-time § should be another working-time §, not a
    # leave or minimum-wage one. If this looks random, stop and investigate
    # before building step 4 on top of it.
    by_id = {r["id"]: r for r in chunks}             # id -> record, for O(1) lookup when printing
    probe = "ArbZG_3" if "ArbZG_3" in by_id else chunks[0]["id"]   # prefer a known § we can judge by eye
    i = meta["ids"].index(probe)                     # the probe's row number in the matrix
    sims = vectors @ vectors[i]                      # cosine of the probe against all chunks, one matrix-vector product
    # argsort is ascending, so [::-1] reverses to best-first; [1:4] drops
    # position 0, which is always the probe matching itself at 1.0.
    order = sims.argsort()[::-1][1:4]
    p = by_id[probe]                                 # the probe record, for the header line
    print(f"\n  nearest to {p['law']} {p['section']} ({p['title'][:34]}):")
    for j in order:                                  # the three nearest neighbours, best first
        n = by_id[meta["ids"][j]]                    # row number -> id -> record
        print(f"    {sims[j]:.3f}  {n['law']:6s} {n['section']:7s} {n['title'][:40]}")

    return 0                                         # success


# Run main() only when executed directly, and make its return value the
# process exit code so a shell or CI step can detect failure.
if __name__ == "__main__":
    sys.exit(main())
