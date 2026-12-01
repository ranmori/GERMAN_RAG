# Deploying the demo to Hugging Face Spaces

**A new Gradio Space requires an HF PRO subscription.** Creating one on free
`cpu-basic` returns `402 Payment Required`:

> Static Spaces are free for everyone, but hosting Gradio and Docker Spaces on
> free cpu-basic requires a PRO subscription.

Gradio Spaces created *before* that change keep running, which is misleading if
you have one — ours did. So there are two deployment targets, and the free one
is the default.

| | `--sdk static` (default) | `--sdk gradio` |
|---|---|---|
| cost | **free** | HF PRO (~$9/mo) |
| the graded 25-question eval | ✅ all of it | ✅ |
| live free-text retrieval | ❌ runs locally instead | ✅ |
| build time | none, serves instantly | ~500 MB model download |
| sleeps when idle | never | yes |

The static page loses less than it sounds. The eval was always the centrepiece,
and it is **precomputed data** — grades, answers, citations and the retrieved
German text all bake into one 163 kB HTML file. Only the free-text box genuinely
needs a process, because an arbitrary question needs the ~500 MB
`intfloat/multilingual-e5-base`. (The *index* is trivial — 0.3 MB, 82×768
float32, brute-force cosine over 82 rows is microseconds. The model is the only
reason this ever needed a server, and the reason serverless was ruled out.)

There is deliberately **no client-side search substitute** on the static page.
A lexical JS index would be easy and would contradict the project's own finding
that BM25 scores 0.021 MRR on English questions here.

## Run it locally first

```sh
py -m pip install -r requirements.txt
py app.py                        # http://127.0.0.1:7860
py app.py --share                # temporary public link
py app.py --no-warm              # skip the startup model load
```

The app needs a built corpus (`data/chunks.jsonl`, `data/index/`,
`data/xrefs.json`) and the graded run (`eval/runs/answers.jsonl`). If the index
is missing, rebuild with steps 01–03; if the run file is missing the gallery
degrades to a notice rather than crashing, and the "Ask it yourself" tab still
works.

## Publishing

```sh
py deploy/build_static.py                                 # -> deploy/static/index.html
py deploy/build_static.py --open                          # and view it

py deploy/push_space.py --space <user>/<name> --dry-run   # list, upload nothing
py deploy/push_space.py --space <user>/<name>             # static, private
py deploy/push_space.py --space <user>/<name> --public
py deploy/push_space.py --space <user>/<name> --sdk gradio # needs PRO
```

`build_static.py` recomputes the grades from `questions.jsonl` +
`answers.jsonl` through the same `grade_answer()` the eval uses, so the page
cannot drift from the committed numbers. Rebuild and re-push after any new eval
run.

### Test the page before pushing

The static page is generated JS inside generated HTML — two layers where a
quoting slip yields a blank page rather than an error. It has already happened
once: a Python-level `\"` collapsed inside the template and emitted
`class="k"` unescaped. Reading it did not catch that; running it did.

```sh
npm install jsdom                 # not a project dependency
node deploy/test_static.js deploy/static/index.html
```

If you install jsdom somewhere other than this directory, point node at it —
`require` resolves relative to the *script*, not your shell's cwd:

```sh
NODE_PATH=/path/to/node_modules node deploy/test_static.js deploy/static/index.html
```

22 checks: no JS errors, all 25 entries render, exactly three graded failures
(q16/q17/q19), q16 badged a failure *despite* a correct sufficiency call, and
q09's correct refusal **not** badged one.

About 0.86 MB across 22 files. It defaults to **private**, because a Space is a
public web page under your name and that should be typed, not defaulted.

### Why a script and not `git push space`

This project is a **subdirectory** (`Rag/`) of a repo whose root holds an
unrelated project, with its own remotes. A Space serves `app_file` from the
repo *root*, so pushing the git repo would place `Rag/app.py` one level too
deep — the Space would not find the app — and would ship the sibling project
alongside it. Uploading the folder makes `Rag/`'s contents the Space root.

It also solves the data problem without touching `.gitignore`. `data/` and
`eval/runs/` are gitignored on purpose — the corpus is re-downloadable and the
cached answers cost money rather than being source — and that policy stays,
while `upload_folder` ships the four derived files the Space needs anyway.

The upload list is an **allowlist**, not an ignore-list. That is deliberate:
since this deliberately ships gitignored files, "everything except X" is how a
stray model cache or a `.env` ends up on a public page.

Two things to get right:

- **`chunks.jsonl` and the index ship together.** `load_index(strict=True)`
  verifies `chunks_digest`, and app.py keeps `strict=True` so a mismatch fails
  at boot rather than serving sections the vectors don't describe. Ship one
  without the other and the Space won't start — correct behaviour, confusing if
  unexpected. The script's allowlist always takes both.
- **`deploy/space-README.md` uploads as `README.md`.** HF reads the Space
  config from frontmatter in the root README, and the project's own README is a
  different document. The script uploads it under the new name rather than
  copying over anything locally.

Pre-shipping the index beats rebuilding at boot: deterministic startup, and no
dependency on gesetze-im-internet.de being reachable from HF's build container.
`data/raw/` (~2 MB of source XML) is not uploaded — step 01 re-downloads it and
nothing reads it at serve time.

## What the Space does and doesn't need

- **No secrets.** Generation uses a visitor-supplied key, passed per-call as an
  argument (never through `os.environ` — with several visitors in one process
  that would be a race, and one visitor's key could serve another's question;
  see `_resolve_backend` in `scripts/05_answer.py`).
- **No `lxml`.** `requirements.txt` is serving-only; `lxml` is ingest-only and
  would bloat the image. Rebuilding the corpus uses
  `requirements-ingest.txt`.
- **First build is slow** — the model download dominates. It is cached in the
  Space layer afterwards; `warm_model()` loads it at boot so the first visitor
  doesn't wait.
- **`python_version: "3.12"`** in the frontmatter. Developed on 3.13; 3.12 is
  the conservative choice because Spaces' support for the newest Python can
  lag. Bump it if 3.13 images are available.

## If the build fails

| symptom | cause |
|---|---|
| `index corrupt: N vectors but M ids` | shipped `vectors.npy` and `meta.json` from different builds |
| `chunks.jsonl no longer matches` at boot | `chunks.jsonl` and the index came from different runs of step 03 |
| gallery shows a notice, app otherwise fine | `eval/runs/answers.jsonl` missing; run the eval, then re-push |
| `ModuleNotFoundError: lxml` | something is importing step 02 at serve time; it shouldn't be |
| gradio API errors after an SDK bump | `sdk_version` in frontmatter drifted from the `gradio==` pin in `requirements.txt`; keep them equal |
| `402 Payment Required` on create | a new Gradio Space needs HF PRO; use `--sdk static` |
| `short_description` rejected | the frontmatter field caps at 60 characters |
| static Space shows a default page | `index.html` must be at the repo ROOT, not in `deploy/static/` |
