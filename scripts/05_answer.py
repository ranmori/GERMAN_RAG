"""Step 5: answer a question in English from the retrieved §§, with citations.

This is the *generation* half of RAG. Step 4 found the sections; this step
hands them to Claude and asks for an answer that cites them. The split is
deliberate (see 04_search.py): if the right § never arrives here, no prompt
can rescue the answer, and the fix belongs in step 4.

Four decisions worth knowing about:

1. THE MODEL SEES ONLY THE RETRIEVED TEXT. The system prompt forbids answering
   from prior knowledge of German law. That is the entire point of RAG here:
   an answer we cannot trace to a § we can show the user is worse than no
   answer, because it is indistinguishable from a correct one.

2. "I DON'T KNOW" IS A FIELD, NOT A TONE. notes.md §6 rules out getting
   confidence from the retrieval scores (E5 cosines sit in a narrow high band,
   so an unrelated law still scores ~0.90). So the judgement has to happen
   here, by a model that has actually read the sections -- and it reports that
   judgement in `sufficient`, a boolean we can test in step 6, rather than
   hedging words in prose that an eval cannot grade.

3. STRUCTURED OUTPUT, NOT PROSE. `output_config.format` pins the reply to a
   JSON schema, so step 6 can score "did it cite ArbZG § 4" by reading a
   field instead of regexing English. The tradeoff: structured outputs cannot
   be combined with the API's own citations feature (`citations: {enabled:
   true}` on document blocks), which would tie each sentence to an exact span
   of the German text. Span-level grounding is the stronger guarantee; a
   machine-gradable answer key is more useful at step 6. Revisit after the
   eval exists.

4. CONFLICTS GET A FIELD TOO. notes.md asked what to do when the top two §§
   are effectively tied: both already go into the prompt, so the remaining
   question is the answer's shape. `conflict` lets the model say "these two
   sections pull in different directions" instead of silently picking one.

The German text is the authoritative version and is what we index; the English
answer is a translation produced for the reader (notes.md §8).

Run it:
    PYTHONUTF8=1 PYTHONIOENCODING=utf-8 py scripts/05_answer.py "how long is my break on an 8 hour day?"
    py scripts/05_answer.py --dry-run "..."     # print the prompt, call nothing
    py scripts/05_answer.py --json "..."        # machine-readable, for step 6
    py scripts/05_answer.py --mode hybrid -k 8 "Mindestlohn 2025"

Needs `py -m pip install anthropic` and credentials (ANTHROPIC_API_KEY, or an
`ant auth login` profile). `--dry-run` needs neither.
"""
import argparse                 # command-line flags
import importlib.util           # to load 04_search.py, whose name starts with a digit
import json                     # parse the model's JSON reply, emit --json output
import sys                      # stderr and the process exit code
from pathlib import Path        # OS-independent paths

ROOT = Path(__file__).resolve().parent.parent      # project root, two levels up
SEARCH_PY = Path(__file__).resolve().parent / "04_search.py"   # the retrieval half

# Claude Opus 5.5. Thinking is always on for this model, and its effort default
# is `medium`, so EFFORT below is set explicitly rather than left implicit.
MODEL = "claude-opus-5-5"
EFFORT = "high"           # low|medium|high|xhigh|max -- legal reading rewards care
MAX_TOKENS = 16000        # the non-streaming default; thinking tokens count toward it too

# Server-side refusal fallback: if a safety classifier declines the request,
# the API re-runs it on another model inside the same call instead of simply
# stopping. "default" routes by refusal category, so there is no model list
# here to maintain.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM = """\
You are a German labour-law assistant. You answer in English, for an audience \
that does not read German.

You will be given a question and a numbered list of sections (§§) from German \
labour law, in the original German. Those sections are your ONLY source.

Rules:
- Answer strictly from the provided sections. Do not use any other knowledge \
of German law, even if you are confident it is correct, and do not fill gaps \
from what the law usually says.
- If the provided sections do not actually answer the question, set \
`sufficient` to false and use `answer` to say what is missing and what the \
sections do cover. This is a correct and useful outcome, not a failure.
- Cite every section you rely on in `citations`, using the `id` exactly as \
given. Do not cite a section you did not use.
- When the question turns on a specific Absatz or Nummer, name it in the \
answer the way a German lawyer would: "ArbZG § 7 Abs. 1 Nr. 3".
- Quote the decisive German phrase in parentheses after your English \
rendering of it, so the reader can check the translation.
- If two sections pull in different directions, or one qualifies the other, \
describe that in `conflict` and name both. Never silently pick one.
- Numbers (hours, days, percentages, euro amounts) must come from the text \
verbatim. If a figure the question asks for is not stated in these sections, \
say so rather than estimating it.
- Be concise: a short paragraph, not an essay.\
"""

# The reply schema. `additionalProperties: false` plus a complete `required`
# list is what makes the output strictly validated -- every field is always
# present, so step 6 never has to guess whether a missing key means "no" or
# "the model forgot".
SCHEMA = {
    "type": "object",
    "properties": {
        "sufficient": {
            "type": "boolean",
            "description": "True only if the provided sections actually answer the question.",
        },
        "answer": {
            "type": "string",
            "description": "The answer in English, or, when sufficient is false, what is missing.",
        },
        "citations": {
            "type": "array",
            "description": "Every section relied on, and why. Empty when sufficient is false.",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "The id exactly as provided, e.g. ArbZG_4"},
                    "cite": {"type": "string", "description": "Human citation, e.g. 'ArbZG § 4' or 'ArbZG § 7 Abs. 1'"},
                    "why": {"type": "string", "description": "One clause on what this section contributes."},
                },
                "required": ["id", "cite", "why"],
                "additionalProperties": False,
            },
        },
        # ["string", "null"] rather than omitting the key: the field is always
        # present, and null unambiguously means "no conflict found".
        "conflict": {
            "type": ["string", "null"],
            "description": "How two sections disagree or qualify each other, naming both. Null if none.",
        },
    },
    "required": ["sufficient", "answer", "citations", "conflict"],
    "additionalProperties": False,
}


def load_search():
    """Import 04_search.py despite the leading digit in its filename.

    `import 04_search` is a syntax error (a module name cannot start with a
    digit), so the module is loaded from its path instead. notes.md §8 names
    this as the intended approach, the alternative being to shell out to
    `04_search.py --json`.
    """
    spec = importlib.util.spec_from_file_location("search04", SEARCH_PY)   # build a loader for that exact file
    if spec is None or spec.loader is None:        # malformed path or unreadable file
        raise SystemExit(f"cannot load {SEARCH_PY}")
    module = importlib.util.module_from_spec(spec)  # create the empty module object
    spec.loader.exec_module(module)                 # run its top-level code; its __name__ is "search04", so main() does not fire
    return module


def build_prompt(question: str, hits: list[dict]) -> str:
    """Render the retrieved §§ and the question into one user message.

    The sections come first and the question last. That ordering is the one
    prompt-caching wants (stable content before volatile) and it also reads
    better to the model: context, then the task.
    """
    parts = []
    for h in hits:                                  # hits are already best-first from step 4
        # A labelled block per section. `id` is what the model must echo in
        # `citations`, so it is stated explicitly rather than left implicit.
        parts.append(
            f"--- SECTION {h['rank']} (id: {h['id']}) ---\n"
            f"{h['law_title']} ({h['law']}) {h['section']}"
            f"{' — ' + h['title'] if h['title'] else ''}\n"
            f"Source: {h['source_url']}\n\n"
            f"{h['text']}"
        )
    sections = "\n\n".join(parts)                   # blank line between blocks, so they do not run together
    # The retrieval order is stated as a hint, not as an instruction to trust
    # it: the ranking is a similarity guess, and hit 3 is often the right § --
    # see notes.md §6 on how narrow the score band is.
    return (
        f"{len(hits)} sections were retrieved for this question, in order of "
        f"estimated relevance. The order is a guess from a similarity search, "
        f"not a judgement about the law: read all of them.\n\n"
        f"{sections}\n\n"
        f"--- QUESTION ---\n{question}"
    )


def ask_claude(prompt: str, *, model: str, effort: str, show_thinking: bool) -> dict:
    """Send the prompt and return the validated reply dict.

    Raises SystemExit with a readable message on a missing dependency, missing
    credentials, a refusal, or a truncated response.
    """
    try:
        import anthropic                 # imported here so --dry-run needs no SDK installed
    except ImportError:
        raise SystemExit("missing dependency: anthropic\n"
                         "  py -m pip install anthropic\n"
                         "  (or use --dry-run to see the prompt without calling the API)")

    # Zero-argument constructor on purpose: it resolves ANTHROPIC_API_KEY, then
    # ANTHROPIC_AUTH_TOKEN, then an `ant auth login` profile. Passing a key
    # read from os.environ here would break the profile path for no gain.
    client = anthropic.Anthropic()

    try:
        # client.beta.messages because the refusal-fallback parameter is still
        # behind a beta flag; everything else is the ordinary Messages API.
        response = client.beta.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            betas=[FALLBACK_BETA],
            fallbacks="default",                  # on a policy decline, rerun on another model in the same call
            system=SYSTEM,                        # the rules; stable across every question
            # Thinking is always on for this model. "summarized" returns a
            # readable summary of the reasoning; the default omits it, which
            # for a learning project hides the interesting part.
            thinking={"type": "adaptive",
                      "display": "summarized" if show_thinking else "omitted"},
            output_config={
                "effort": effort,                 # how hard to think; see EFFORT above
                "format": {"type": "json_schema", "schema": SCHEMA},   # pin the reply shape
            },
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.AuthenticationError:
        raise SystemExit("authentication failed -- set ANTHROPIC_API_KEY or run `ant auth login`")
    except anthropic.BadRequestError as exc:      # a malformed schema or an unsupported parameter lands here
        raise SystemExit(f"bad request: {exc}")
    except anthropic.RateLimitError as exc:       # the SDK already retried; surface the server's own hint
        raise SystemExit(f"rate limited: retry after "
                         f"{exc.response.headers.get('retry-after', '?')}s")
    except anthropic.APIStatusError as exc:       # anything else the API returned with a status code
        raise SystemExit(f"API error {exc.status_code}: {exc.message}")
    except anthropic.APIConnectionError as exc:   # DNS, TLS, timeout -- never reached the API
        raise SystemExit(f"could not reach the API: {exc}")

    # Check why generation stopped BEFORE reading content. A refusal returns
    # HTTP 200 with content that does not match the schema, so parsing first
    # would produce a confusing JSON error instead of the real reason.
    if response.stop_reason == "refusal":
        detail = ""
        if response.stop_details:                 # only populated for refusals; always guard
            detail = f" ({response.stop_details.category}: {response.stop_details.explanation})"
        raise SystemExit(f"the request was declined{detail}")
    if response.stop_reason == "max_tokens":      # a truncated reply is invalid JSON, so say why
        raise SystemExit(f"response hit max_tokens ({MAX_TOKENS}); raise MAX_TOKENS or lower -k")

    if show_thinking:                             # the reasoning summary, if we asked for one
        for block in response.content:
            if block.type == "thinking" and block.thinking:
                print(f"--- thinking ---\n{block.thinking}\n", file=sys.stderr)

    # With output_config.format set, the first text block is guaranteed to be
    # valid JSON matching SCHEMA. next() raises StopIteration if there is no
    # text block at all, which would mean something unmodelled happened.
    try:
        text = next(b.text for b in response.content if b.type == "text")
    except StopIteration:
        raise SystemExit(f"no text block in the response (stop_reason={response.stop_reason})")
    data = json.loads(text)

    # Carry the usage numbers out for the caller to print: at step 6 the cost
    # per question is part of judging whether a recipe is worth adopting.
    data["_usage"] = {
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "model": response.model,                  # the model that actually served it, after any fallback
    }
    return data


def format_answer(data: dict, hits: list[dict]) -> str:
    """Render the reply for a terminal reader."""
    lines = []
    if not data["sufficient"]:                    # lead with the caveat, so it cannot be skimmed past
        lines.append("NOT COVERED by the retrieved sections:")
    lines.append(data["answer"])

    if data.get("conflict"):                      # null for most questions
        lines.append("")
        lines.append(f"CONFLICT: {data['conflict']}")

    if data["citations"]:
        lines.append("")
        lines.append("Cited:")
        by_id = {h["id"]: h for h in hits}        # to show the rank and the source link per citation
        for c in data["citations"]:
            h = by_id.get(c["id"])
            # A cited id that was never retrieved means the model invented one;
            # flag it loudly rather than printing a dead citation.
            rank = f"hit {h['rank']}" if h else "NOT IN RETRIEVED SET"
            lines.append(f"  {c['cite']:28s} [{c['id']}]  ({rank})")
            lines.append(f"      {c['why']}")
            if h:
                lines.append(f"      {h['source_url']}")

    u = data.get("_usage")
    if u:                                         # absent on a --dry-run-shaped dict
        lines.append("")
        lines.append(f"  {u['model']}  {u['input_tokens']:,d} in / "
                     f"{u['output_tokens']:,d} out tokens")
    return "\n".join(lines)


def main() -> int:
    """Retrieve, ask, print. Returns the process exit code."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("question", nargs="+", help="the question, in English or German")
    ap.add_argument("-k", type=int, default=5, help="how many § to put in the prompt")
    ap.add_argument("--mode", default="semantic",
                    choices=["semantic", "bm25", "hybrid"], help="retrieval mode (step 4)")
    ap.add_argument("--index", type=Path, default=None,
                    help="index directory (default: step 4's default)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--effort", default=EFFORT,
                    choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--show-thinking", action="store_true",
                    help="print Claude's reasoning summary to stderr")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the assembled prompt and exit; calls no API")
    ap.add_argument("--json", action="store_true",
                    help="machine-readable answer, for step 6 / eval")
    ap.add_argument("--allow-stale", action="store_true",
                    help="retrieve even if chunks.jsonl no longer matches the index")
    args = ap.parse_args()

    question = " ".join(args.question)            # nargs="+" means unquoted questions work too

    search = load_search()                        # the step 4 module, loaded by path
    index_dir = args.index or search.INDEX_DIR    # reuse step 4's default rather than restating it
    index = search.load_index(index_dir, strict=not args.allow_stale)
    # Only build the keyword statistics when the chosen mode needs them.
    bm = search.build_bm25(index) if args.mode in ("bm25", "hybrid") else None
    hits = search.search(index, question, k=args.k, mode=args.mode, bm=bm)

    if not hits:                                  # bm25 can return nothing at all
        print(f'no sections retrieved for "{question}" -- nothing to answer from')
        return 1

    prompt = build_prompt(question, hits)

    if args.dry_run:                              # everything above this line is free; stop here
        print("--- SYSTEM ---")
        print(SYSTEM)
        print()
        print("--- USER ---")
        print(prompt)
        print()
        print(f"[dry run: {len(hits)} sections, ~{len(SYSTEM) + len(prompt):,d} chars, "
              f"no API call made]", file=sys.stderr)
        return 0

    data = ask_claude(prompt, model=args.model, effort=args.effort,
                      show_thinking=args.show_thinking)

    if args.json:
        # Record what was retrieved alongside the answer: at step 6, "the
        # answer was wrong" and "the right § was never retrieved" are
        # different failures with different fixes.
        print(json.dumps({
            "question": question,
            "mode": args.mode,
            "index": str(index_dir),
            "retrieved": [{"id": h["id"], "rank": h["rank"], "score": h["score"]} for h in hits],
            "answer": data,
        }, ensure_ascii=False, indent=2))
    else:
        print(format_answer(data, hits))

    # Exit 1 when the sections did not cover the question: a correct outcome,
    # but one a shell script or eval harness should be able to detect.
    return 0 if data["sufficient"] else 1


# Run main() only when executed directly, so step 6 can import build_prompt /
# ask_claude without triggering a question.
if __name__ == "__main__":
    sys.exit(main())
