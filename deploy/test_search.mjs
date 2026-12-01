// Asserts that the browser builds the SAME prompt as the eval did.
//
// search.js reimplements build_prompt() in JS, because the browser has to
// build prompts for arbitrary queries and cannot call Python. A second
// implementation of anything is the drift this project keeps warning about, so
// it gets a guard: this loads the real search.js the page ships and compares
// its output, byte for byte, against Python's for every eval question.
//
// If this fails after you edit build_prompt() in scripts/05_answer.py, that is
// the test doing its job -- update buildPrompt in deploy/assets/search.js to
// match. A live box that prompts differently from the graded run would make
// the numbers at the top of the page describe a different system.
//
//   py deploy/build_static.py --fixture
//   node deploy/test_search.mjs
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { createRequire } from "module";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.dirname(HERE);
const fixture = path.join(HERE, "_prompts.json");

if (!fs.existsSync(fixture)) {
  console.error("missing deploy/_prompts.json\n  py deploy/build_static.py --fixture");
  process.exit(2);
}

// search.js is a classic script that assigns globalThis.RAG, so require()
// executes it exactly as a browser <script> would.
createRequire(import.meta.url)(path.join(HERE, "assets", "search.js"));

const fx = JSON.parse(fs.readFileSync(fixture, "utf8"));
const cases = fx.cases;
let bad = 0;

for (const c of cases) {
  const got = globalThis.RAG.buildPrompt(c.question, c.hits);
  if (got === c.expected) continue;
  bad++;
  console.log(`  FAIL ${c.qid}: prompt differs (js ${got.length} chars, py ${c.expected.length})`);
  // Point at the first divergence rather than dumping two 3 kB strings.
  for (let i = 0; i < Math.max(got.length, c.expected.length); i++) {
    if (got[i] !== c.expected[i]) {
      console.log(`       first difference at char ${i}`);
      console.log(`       py: ${JSON.stringify(c.expected.slice(Math.max(0, i - 30), i + 30))}`);
      console.log(`       js: ${JSON.stringify(got.slice(Math.max(0, i - 30), i + 30))}`);
      break;
    }
  }
}

// Sanity-check the rest of the surface the page depends on, so a rename in
// search.js fails here instead of as a blank panel in the browser.
const needed = ["loadIndex", "loadModel", "embedQuery", "topK", "search",
                "buildPrompt", "generate"];
const missing = needed.filter((k) => typeof globalThis.RAG[k] !== "function");
if (missing.length) {
  bad++;
  console.log("  FAIL RAG is missing: " + missing.join(", "));
}
if (globalThis.RAG.DTYPE !== "fp16") {
  bad++;
  console.log(`  FAIL dtype is ${globalThis.RAG.DTYPE}, not fp16 -- int8 reorders ` +
    "near-tied sections (1/7 exact top-5) and the page quotes measured numbers");
}

// The page fetches these by bare name from the Space root.
for (const f of ["index.html", "search.js", "search-ui.js", "corpus.json", "vectors.bin"]) {
  const p = path.join(ROOT, "deploy", "static", f);
  if (!fs.existsSync(p)) {
    bad++;
    console.log(`  FAIL deploy/static/${f} not built -- py deploy/build_static.py`);
  }
}

// vectors.bin must be exactly ids x dim float32, or the browser throws.
const corpusPath = path.join(ROOT, "deploy", "static", "corpus.json");
if (fs.existsSync(corpusPath)) {
  const corpus = JSON.parse(fs.readFileSync(corpusPath, "utf8"));
  const bytes = fs.statSync(path.join(ROOT, "deploy", "static", "vectors.bin")).size;
  const want = corpus.ids.length * corpus.dim * 4;
  if (bytes !== want) {
    bad++;
    console.log(`  FAIL vectors.bin is ${bytes} bytes, expected ${want} ` +
      `(${corpus.ids.length} x ${corpus.dim} x 4)`);
  } else {
    console.log(`  ok   vectors.bin ${bytes} bytes = ${corpus.ids.length} x ${corpus.dim} float32`);
  }
}

// --- the retrieval path: loadIndex reading vectors.bin, and topK's arithmetic.
// fetch is shimmed to disk so the real loadIndex runs, exactly as in a browser
// but against the built files. The model is not involved here: Python's own
// query vectors are fed in, so any disagreement is this code's fault, not the
// embedder's.
globalThis.fetch = async (url) => {
  const p = path.join(ROOT, "deploy", "static", String(url));
  if (!fs.existsSync(p)) return { ok: false, status: 404 };
  const buf = fs.readFileSync(p);
  return {
    ok: true,
    status: 200,
    json: async () => JSON.parse(buf.toString("utf8")),
    arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
  };
};

try {
  await globalThis.RAG.loadIndex("");
  console.log("  ok   loadIndex parsed corpus.json + vectors.bin");
  for (const probe of fx.probes || []) {
    const got = globalThis.RAG.topK(Float32Array.from(probe.vec), 5);
    const gotIds = got.map((h) => h.id).join(",");
    const wantIds = probe.top5.map((h) => h.id).join(",");
    const maxDelta = Math.max(...got.map((h, i) => Math.abs(h.score - probe.top5[i].score)));
    if (gotIds !== wantIds) {
      bad++;
      console.log(`  FAIL topK order differs for "${probe.q.slice(0, 40)}"`);
      console.log(`       py: ${wantIds}`);
      console.log(`       js: ${gotIds}`);
    } else if (maxDelta > 1e-5) {
      bad++;
      console.log(`  FAIL topK scores drift by ${maxDelta.toExponential(2)}`);
    } else {
      console.log(`  ok   topK matches python (delta ${maxDelta.toExponential(1)}) ` +
        `"${probe.q.slice(0, 38)}"`);
    }
    // The prompt needs law_title, which the gallery's trimmed records lack.
    if (got.some((h) => !h.law_title || !h.source_url)) {
      bad++;
      console.log("  FAIL topK hits missing law_title/source_url -- buildPrompt would " +
        "emit 'undefined'");
    }
  }
} catch (e) {
  bad++;
  console.log("  FAIL loadIndex/topK threw: " + e.message);
}

console.log(bad
  ? `\n${bad} CHECK(S) FAILED`
  : `\nall checks passed (${cases.length} prompts byte-identical to build_prompt)`);
process.exit(bad ? 1 : 0);
