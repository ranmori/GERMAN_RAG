# Deploying the demo to Hugging Face Spaces

Target is **HF Spaces, free CPU tier**. Chosen because the index is trivial
(0.3 MB, 82×768 float32 — brute-force cosine over 82 rows is microseconds) but
the embedding model is not: `intfloat/multilingual-e5-base` is ~500 MB and must
be resident. That rules out serverless on cold-start grounds, and makes Spaces
the natural home — the model comes off HF's own CDN and `sentence-transformers`
is native there.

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

## The one wrinkle: shipping the derived data

`data/` and `eval/runs/` are **gitignored on purpose** — the corpus is
re-downloadable and the cached answers cost money rather than being source.
That policy stays. But the Space needs them, so they are force-added **to the
Space remote only**:

```sh
git remote add space https://huggingface.co/spaces/<user>/<space-name>

cp deploy/space-README.md README.md        # HF reads frontmatter from README.md
git add -f README.md \
           data/index/meta.json data/index/vectors.npy \
           data/chunks.jsonl data/xrefs.json \
           eval/runs/answers.jsonl
git commit -m "Space: ship prebuilt index and graded run"
git push space HEAD:main
```

About 0.5 MB in total. Two things to get right:

- **`chunks.jsonl` and the index must ship together.** `load_index(strict=True)`
  verifies `chunks_digest`, and app.py deliberately keeps `strict=True` so a
  mismatch fails at boot rather than serving sections the vectors don't
  describe. Ship one without the other and the Space won't start — which is the
  correct behaviour, but confusing if you weren't expecting it.
- **Don't let that `README.md` copy land on `main`.** It replaces the project
  README with the Space's. Keep it on the Space branch, or copy it in a
  throwaway worktree.

Pre-shipping beats rebuilding at boot: deterministic startup, and no dependency
on gesetze-im-internet.de being reachable from HF's build container.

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
| gallery shows a notice, app otherwise fine | `eval/runs/answers.jsonl` wasn't force-added |
| `ModuleNotFoundError: lxml` | something is importing step 02 at serve time; it shouldn't be |
| gradio API errors after an SDK bump | `sdk_version` in frontmatter drifted from the `gradio==` pin in `requirements.txt`; keep them equal |
