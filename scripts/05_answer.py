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

5. THE GENERATOR IS A SWAPPABLE BACKEND. Everything above this step is local
   and free; this step is the only one that needs a remote model, which made
   it the only thing blocking step 6. So there are two backends behind one
   prompt and one SCHEMA: `claude` (the Anthropic SDK) and `openai`, which
   speaks the OpenAI-compatible protocol that Google AI Studio, Groq,
   OpenRouter and a local Ollama all expose. The point is not provider
   shopping -- it is that "the answer was wrong" and "this model is weak at
   German" are different failures, and you cannot separate them without
   running the same prompt through two models. See PRESETS below.

The German text is the authoritative version and is what we index; the English
answer is a translation produced for the reader (notes.md §8).

Run it:
    PYTHONUTF8=1 PYTHONIOENCODING=utf-8 py scripts/05_answer.py "how long is my break on an 8 hour day?"
    py scripts/05_answer.py --dry-run "..."     # print the prompt, call nothing
    py scripts/05_answer.py --json "..."        # machine-readable, for step 6
    py scripts/05_answer.py --mode hybrid -k 8 "Mindestlohn 2025"

On a free provider (no card, no local GPU) -- pick a preset, then a model:
    py scripts/05_answer.py --backend gemini --list-models
    py scripts/05_answer.py --backend gemini --model <id> "..."
    py scripts/05_answer.py --backend groq   --model <id> "..."
    py scripts/05_answer.py --backend local  --model qwen3:4b "..."   # ollama

`--list-models` asks the provider what it actually serves today, because model
ids churn and a hardcoded one rots silently into a 404.

Needs:
  --backend claude   `py -m pip install anthropic`, plus ANTHROPIC_API_KEY or
                     an `ant auth login` profile.
  everything else    `py -m pip install requests` (already a step-1 dependency)
                     and the preset's API key in its env var (see PRESETS).
  --dry-run          nothing at all.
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

# OpenAI-compatible backends, as (base_url, api-key env var). All four speak
# the same /chat/completions protocol, so one adapter covers them; they differ
# only in URL, key, and which models they serve.
#
# No default model id is listed on purpose. Provider model names change often
# enough that a baked-in default would mostly serve to produce a confusing 404
# six months from now -- `--list-models` asks instead.
#
#   gemini      Google AI Studio. Free tier, no card. Strongest German of the
#               four, which matters most here (the corpus is German statute).
#   groq        Free tier, open-weights models, very fast.
#   openrouter  Aggregator; its `:free` model ids cost nothing. Check the
#               model's page for json_schema support before trusting --json.
#   local       Ollama or llama.cpp on localhost. No key, no network, no
#               rate limit. On 8GB of RAM expect a ~4B model, i.e. the weakest
#               option -- useful as a control, not as the answer.
PRESETS = {
    "gemini":     ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "groq":       ("https://api.groq.com/openai/v1",                           "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1",                             "OPENROUTER_API_KEY"),
    "local":      ("http://localhost:11434/v1",                                "OLLAMA_API_KEY"),
}

# Budget for the OpenAI-compatible path. Lower than MAX_TOKENS because a free
# tier's tokens-per-minute cap is the binding constraint, not the model's
# ceiling.
#
# Not as low as the ~600 tokens an answer actually needs, though: Gemini 2.5+
# and other thinking models served over this protocol DO bill reasoning tokens
# against max_tokens, and spend them before emitting the first visible byte.
# At 2000 the eval died on q03 with a response that hit the cap having produced
# no prose at all. The headroom below is for thinking, not for a longer answer.
MAX_TOKENS_OPENAI = 8000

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


def _resolve_backend(backend: str, api_key: str | None = None) -> tuple[str, str]:
    """Return (base_url, api_key) for an OpenAI-compatible preset.

    An explicit `api_key` wins over the environment. The CLI never passes one
    -- env vars are the right channel there -- but app.py serves several
    visitors in one process, each bringing their own key. Threading it through
    as an argument is the only safe way to do that: setting os.environ around
    the call would be a race, and under concurrent requests one visitor's key
    could be used for another's question.
    """
    import os

    base_url, env_var = PRESETS[backend]
    api_key = api_key or os.environ.get(env_var, "")
    # The local preset needs no real credential, but the OpenAI client library
    # and most servers still want *something* in the Authorization header.
    if not api_key:
        if backend == "local":
            api_key = "not-needed"
        else:
            raise SystemExit(
                f"no API key for --backend {backend}\n"
                f"  set {env_var} (free, no card: "
                f"{'aistudio.google.com' if backend == 'gemini' else 'the provider console'})"
            )
    return base_url.rstrip("/"), api_key


def list_models(backend: str) -> int:
    """Print the model ids this provider actually serves right now.

    Exists because provider model names churn: discovering them beats guessing
    and getting a 404 that reads like a broken script.
    """
    import requests

    base_url, api_key = _resolve_backend(backend)
    try:
        r = requests.get(f"{base_url}/models",
                         headers={"Authorization": f"Bearer {api_key}"},
                         timeout=30)
    except requests.RequestException as exc:
        raise SystemExit(f"could not reach {base_url}: {exc}")
    if r.status_code != 200:
        raise SystemExit(f"{base_url}/models returned {r.status_code}: {r.text[:300]}")

    ids = sorted(m["id"] for m in r.json().get("data", []))
    for i in ids:
        print(i)
    print(f"\n[{len(ids)} models on {backend}; pass one as --model]", file=sys.stderr)
    return 0


def ask_openai_compatible(prompt: str, *, model: str, backend: str,
                          api_key: str | None = None) -> dict:
    """Send the prompt to an OpenAI-compatible endpoint and validate the reply.

    Same prompt, same SCHEMA, same returned dict shape as ask_claude -- so step
    6 cannot tell which backend produced an answer, and the two are comparable.

    Two JSON strategies, tried in order, because support is uneven across free
    providers:

      1. `response_format: json_schema` -- the server constrains decoding, so
         the reply cannot violate SCHEMA. Equivalent to Claude's
         output_config.format.
      2. `response_format: json_object` + the schema pasted into the prompt --
         valid JSON is guaranteed, conformance to SCHEMA is not. A weak model
         will omit `conflict` or invent a field, so the reply is checked
         against SCHEMA's required keys here rather than trusted.

    Strategy 2 is a real downgrade, not a transparent fallback: it is the
    difference between "cannot be malformed" and "usually isn't".
    """
    import requests

    base_url, api_key = _resolve_backend(backend, api_key)
    url = f"{base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def post(body: dict) -> requests.Response:
        try:
            return requests.post(url, headers=headers, json=body, timeout=180)
        except requests.RequestException as exc:
            raise SystemExit(f"could not reach {url}: {exc}")

    base_body = {
        "model": model,
        "max_tokens": MAX_TOKENS_OPENAI,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": prompt}],
    }

    # Strategy 1: server-enforced schema.
    body = dict(base_body)
    body["response_format"] = {
        "type": "json_schema",
        "json_schema": {"name": "labour_law_answer", "strict": True, "schema": SCHEMA},
    }
    r = post(body)

    # A 400 *can* mean "this model does not do json_schema" -- but it is also
    # what a bad key, an unknown model id or a malformed body return, and
    # retrying those in json_object mode just fails twice while printing a
    # message that wrongly claims the schema guarantee was dropped. So only
    # treat it as a schema refusal when the body actually says so; otherwise
    # fall through and report the provider's own error.
    schema_refused = (r.status_code == 400
                      and any(term in r.text.lower() for term in
                              ("response_format", "json_schema", "schema",
                               "responseschema")))
    if schema_refused:
        print(f"[{model} rejected json_schema; retrying in json_object mode "
              f"-- SCHEMA is no longer enforced by the server]", file=sys.stderr)
        body = dict(base_body)
        body["response_format"] = {"type": "json_object"}
        body["messages"] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt + "\n\n--- REPLY FORMAT ---\n"
                                       "Reply with JSON only, matching this schema exactly:\n"
                                       + json.dumps(SCHEMA, indent=2)},
        ]
        r = post(body)

    if r.status_code == 429:                      # free tiers hit this routinely
        raise SystemExit(f"rate limited by {backend}; retry after "
                         f"{r.headers.get('retry-after', 'a minute')}s")
    if r.status_code != 200:
        raise SystemExit(f"{backend} returned {r.status_code}: {r.text[:500]}")

    payload = r.json()
    try:
        choice = payload["choices"][0]
    except (KeyError, IndexError):
        raise SystemExit(f"unexpected response shape from {backend}: {str(payload)[:300]}")

    # A truncated reply is invalid JSON, so name the real cause rather than
    # letting json.loads raise something cryptic.
    if choice.get("finish_reason") == "length":
        raise SystemExit(f"response hit max_tokens ({MAX_TOKENS_OPENAI}); lower -k")

    text = (choice.get("message") or {}).get("content") or ""
    if not text.strip():
        raise SystemExit(f"empty reply from {model} (finish_reason="
                         f"{choice.get('finish_reason')})")

    # Some models wrap JSON in a markdown fence despite being asked not to.
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{model} did not return valid JSON ({exc})\n{text[:500]}")

    # Under strategy 2 nothing guaranteed the shape, so check it here. Step 6
    # indexes these keys unconditionally; a KeyError three files away is a
    # worse error message than this one.
    missing = [k for k in SCHEMA["required"] if k not in data]
    if missing:
        raise SystemExit(f"{model} omitted required field(s): {', '.join(missing)}")
    data.setdefault("conflict", None)

    usage = payload.get("usage") or {}
    data["_usage"] = {
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "model": payload.get("model", model),     # what the provider says it used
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
    # nargs="*" rather than "+": --list-models takes no question.
    ap.add_argument("question", nargs="*", help="the question, in English or German")
    ap.add_argument("--backend", default="claude", choices=["claude", *PRESETS],
                    help="which model serves step 5 (default: claude)")
    ap.add_argument("--list-models", action="store_true",
                    help="print the model ids --backend serves, then exit")
    ap.add_argument("-k", type=int, default=5, help="how many § to put in the prompt")
    ap.add_argument("--mode", default="semantic",
                    choices=["semantic", "bm25", "hybrid"], help="retrieval mode (step 4)")
    ap.add_argument("--index", type=Path, default=None,
                    help="index directory (default: step 4's default)")
    # No default: it is MODEL only for --backend claude, and a required flag
    # for the others, where guessing an id is how you get a 404.
    ap.add_argument("--model", default=None,
                    help=f"model id (default for --backend claude: {MODEL})")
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

    # Discovery mode: needs a backend and a key, but no question and no index.
    if args.list_models:
        if args.backend == "claude":
            raise SystemExit("--list-models applies to the OpenAI-compatible backends; "
                             f"for Claude the model is {MODEL}")
        return list_models(args.backend)

    if not args.question:
        ap.error("a question is required (or pass --list-models)")

    if args.model is None:
        if args.backend == "claude":
            args.model = MODEL
        else:
            raise SystemExit(
                f"--backend {args.backend} needs an explicit --model\n"
                f"  py scripts/05_answer.py --backend {args.backend} --list-models")

    question = " ".join(args.question)            # nargs="*" means unquoted questions work too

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

    if args.backend == "claude":
        data = ask_claude(prompt, model=args.model, effort=args.effort,
                          show_thinking=args.show_thinking)
    else:
        # --effort and --show-thinking are Claude-only; the OpenAI-compatible
        # protocol has no equivalent, so they are silently inapplicable rather
        # than silently ignored.
        data = ask_openai_compatible(prompt, model=args.model, backend=args.backend)

    if args.json:
        # Record what was retrieved alongside the answer: at step 6, "the
        # answer was wrong" and "the right § was never retrieved" are
        # different failures with different fixes.
        print(json.dumps({
            "question": question,
            "backend": args.backend,              # so a results file says which model answered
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
