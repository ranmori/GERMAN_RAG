"""Publish the demo to a Hugging Face Space.

Two SDKs, because HF charges for one of them:

  --sdk static (default)  The generated eval page, deploy/static/index.html.
                          FREE for everyone. Carries the whole 25-question
                          gallery -- grades, answers, citations, the German
                          text, the failure analysis -- because all of that is
                          precomputed data. No live free-text box: an arbitrary
                          question needs the 500 MB embedding model, which
                          needs a process. Build it first with
                          deploy/build_static.py.
  --sdk gradio            The full app.py, live retrieval included. Requires an
                          HF **PRO subscription**: creating a new Gradio Space
                          on free cpu-basic returns 402 Payment Required
                          ("Static Spaces are free for everyone, but hosting
                          Gradio and Docker Spaces on free cpu-basic requires a
                          PRO subscription"). Existing Gradio Spaces created
                          before that change keep working.

Why a script rather than `git push space`: this project lives in a
SUBDIRECTORY (`Rag/`) of a repo whose root also holds an unrelated project.
A Space serves `app_file` from the repo *root*, so pushing the git repo would
put `Rag/app.py` one level too deep and ship a stranger's micrograd code
alongside it. Uploading a folder sidesteps that entirely, and it also lets us
ship the derived files that are deliberately gitignored (see DEPLOY.md)
without touching .gitignore.

Defaults to PRIVATE. A Space is a public web page under your name, and that
should be a decision you type, not one a default makes for you. Flip it in the
UI, or pass --public.

    py deploy/push_space.py --space <user>/<name> --dry-run   # list, upload nothing
    py deploy/push_space.py --space <user>/<name>             # static, private
    py deploy/push_space.py --space <user>/<name> --public
    py deploy/push_space.py --space <user>/<name> --sdk gradio # needs PRO
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # the Rag/ project directory

# What the Space needs, as explicit patterns. An allowlist rather than an
# ignore-list on purpose: this uploads normally-gitignored data, so "everything
# except X" is how a stray 500 MB model cache or a .env ends up public.
#
# The source files ship under both SDKs. Under `static` nothing executes them,
# but this is a portfolio piece and the Files tab being readable is most of the
# point -- the README calls notes.md the real document.
ALLOW = [
    "app.py",
    "requirements.txt",
    "scripts/*.py",                 # 01-05; only 04/05 load at serve time, the
                                    # rest ship because the project is meant to be read
    "eval/*.py",                    # app.py loads grade_answers.py for the marks
    "eval/questions.jsonl",         # the hand-built answer key
    "eval/runs/answers.jsonl",      # the 25 graded answers the gallery shows
    "eval/results_retrieval.json",
    "eval/results_xref.json",
    "data/chunks.jsonl",            # gitignored; must ship WITH the index below,
    "data/xrefs.json",              # because load_index(strict=True) checks the digest
    "data/index/meta.json",
    "data/index/vectors.npy",
    "notes.md",                     # the real document, per the README
    "INTERVIEW.md",
]

# Deliberately NOT uploaded:
#   data/raw/**        ~2 MB of source XML, re-downloadable by step 01 and
#                      never read at serve time
#   requirements-ingest.txt  pulls lxml, which a Space must not install
#   __pycache__, .venv, deploy/
SKIP_NOTE = "data/raw (re-downloadable), ingest deps, caches"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--space", required=True,
                    help="target repo id, e.g. ranNaema/german-labour-law-rag")
    ap.add_argument("--sdk", default="static", choices=["static", "gradio"],
                    help="static is free; gradio needs an HF PRO subscription")
    ap.add_argument("--public", action="store_true",
                    help="make the Space public (default: private)")
    ap.add_argument("--dry-run", action="store_true",
                    help="list what would be uploaded and exit")
    args = ap.parse_args()

    # The static SDK serves index.html from the repo root; the generated page
    # lives in deploy/static/, so it is uploaded separately under the root name.
    page = ROOT / "deploy" / "static" / "index.html"
    if args.sdk == "static" and not page.exists():
        raise SystemExit(f"no built page at {page.relative_to(ROOT).as_posix()}\n"
                         f"  py deploy/build_static.py")

    # Resolve the allowlist against the filesystem so a missing file is caught
    # here, by name, rather than as a 404 on the live Space.
    files, missing = [], []
    for pat in ALLOW:
        hits = sorted(ROOT.glob(pat))
        if not hits:
            missing.append(pat)
        files.extend(hits)

    total = sum(f.stat().st_size for f in files)
    if args.sdk == "static":
        total += page.stat().st_size
        print(f"sdk=static (free) · "
              f"deploy/static/index.html -> index.html "
              f"({page.stat().st_size / 1e3:.1f} kB)")
    else:
        print("sdk=gradio · requires an HF PRO subscription")
    print(f"{len(files)} source files, {total / 1e6:.2f} MB total -> {args.space}")
    for f in files:
        print(f"  {f.relative_to(ROOT).as_posix():<34} {f.stat().st_size / 1e3:>8.1f} kB")
    print(f"\nnot uploaded: {SKIP_NOTE}")

    if missing:
        # data/* and eval/runs/* are the likely ones: they are gitignored, so a
        # fresh clone has to run steps 01-03 and the eval before publishing.
        print(f"\nMISSING ({len(missing)}):", file=sys.stderr)
        for pat in missing:
            print(f"  {pat}", file=sys.stderr)
        print("  data/* -> run scripts/01..03; eval/runs/* -> run the eval",
              file=sys.stderr)
        return 1

    # Each SDK needs its own frontmatter (sdk:, app_file:), so there are two.
    readme = ROOT / "deploy" / (f"space-README-static.md" if args.sdk == "static"
                                else "space-README.md")
    if not readme.exists():
        raise SystemExit(f"missing {readme}")
    print(f"\nREADME: {readme.relative_to(ROOT).as_posix()} -> README.md "
          f"(Space frontmatter)")

    if args.dry_run:
        print("\n[--dry-run: nothing uploaded]")
        return 0

    from huggingface_hub import HfApi
    api = HfApi()
    who = api.whoami()["name"]
    print(f"\nauthenticated as {who}")

    try:
        api.create_repo(args.space, repo_type="space", space_sdk=args.sdk,
                        private=not args.public, exist_ok=True)
    except Exception as exc:
        if "402" in str(exc) and args.sdk == "gradio":
            raise SystemExit(
                "HF refused: a new Gradio Space needs a PRO subscription.\n"
                "  --sdk static is free and carries the whole graded eval:\n"
                "    py deploy/build_static.py\n"
                "    py deploy/push_space.py --space <id>   # static is the default")
        raise
    print(f"space ready: https://huggingface.co/spaces/{args.space}"
          f"  ({'public' if args.public else 'private'}, sdk={args.sdk})")

    api.upload_folder(
        folder_path=str(ROOT),
        repo_id=args.space,
        repo_type="space",
        allow_patterns=ALLOW,
        commit_message="Source: pipeline, eval harness, prebuilt index, graded run",
    )
    if args.sdk == "static":
        # Everything in deploy/static/ goes to the Space ROOT: index.html plus
        # the live box's search.js, search-ui.js, corpus.json and vectors.bin,
        # which the page fetches by bare name.
        api.upload_folder(
            folder_path=str(page.parent),
            repo_id=args.space,
            repo_type="space",
            commit_message="The graded eval and in-browser live search",
        )
    # Uploaded separately because the Space needs this file AS README.md at the
    # root, and the project's own README.md is a different document.
    api.upload_file(
        path_or_fileobj=str(readme),
        path_in_repo="README.md",
        repo_id=args.space,
        repo_type="space",
        commit_message="Space README with frontmatter",
    )

    url = f"https://huggingface.co/spaces/{args.space}"
    print(f"\ndone: {url}")
    if args.sdk == "static":
        print("static: serves immediately, no build, never sleeps.")
    else:
        print("first build downloads the ~500 MB embedding model; watch the log.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
