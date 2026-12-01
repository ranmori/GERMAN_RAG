// Does transformers.js reproduce Python's E5 query embeddings well enough that
// the browser's retrieval IS the retrieval that was measured?
//
// This is the test behind the dtype choice in deploy/assets/search.js, and the
// claim on the page. It is opt-in because each dtype downloads the model:
//
//   py deploy/build_static.py --fixture
//   npm install @huggingface/transformers
//   node deploy/test_embedding.mjs              # fp16 (what we ship)
//   node deploy/test_embedding.mjs q8 fp16      # the comparison
//
// Measured 2026-12-01, 7 questions (base model intfloat/multilingual-e5-base):
//
//   dtype  size      min cosine   top-5 exact   max |score delta|
//   q8      278 MB   0.97915      1/7           0.021
//   fp16    555 MB   1.00000      7/7           0.00006
//   fp32   1110 MB   1.00000      7/7           0.00001
//
// The gate is NOT "are the vectors close" -- it is "does retrieval return the
// same sections in the same order", because that is what the numbers on the
// page describe. q8 fails it: E5 cosines over this corpus sit in a ~0.05-wide
// band (notes.md 6), so sections are near-tied and a 0.02 perturbation
// reshuffles them, in one case changing which sections appeared at all.
//
// fp32 passing is the other half: it proves the pooling and the "query: "
// prefix match scripts/03_embed.py, so this is faithful rather than merely
// approximately right.
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { createRequire } from "module";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.dirname(HERE);
const require_ = createRequire(import.meta.url);

const fixture = path.join(HERE, "_prompts.json");
if (!fs.existsSync(fixture)) {
  console.error("missing deploy/_prompts.json\n  py deploy/build_static.py --fixture");
  process.exit(2);
}
const probes = JSON.parse(fs.readFileSync(fixture, "utf8")).probes || [];
if (!probes.length) {
  console.error("fixture has no probes; rebuild it");
  process.exit(2);
}

// Same disk-backed fetch shim as test_search.mjs, so the real loadIndex runs.
globalThis.fetch = async (url) => {
  const p = path.join(ROOT, "deploy", "static", String(url));
  if (!fs.existsSync(p)) return { ok: false, status: 404 };
  const buf = fs.readFileSync(p);
  return {
    ok: true, status: 200,
    json: async () => JSON.parse(buf.toString("utf8")),
    arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
  };
};

require_(path.join(HERE, "assets", "search.js"));
await globalThis.RAG.loadIndex("");

let tf;
try {
  tf = require_("@huggingface/transformers");
} catch {
  console.error("needs transformers.js:  npm install @huggingface/transformers");
  process.exit(2);
}
tf.env.allowLocalModels = false;

const QUERY_PREFIX = "query: ";
const dot = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

const dtypes = process.argv.slice(2).length ? process.argv.slice(2) : ["fp16"];
let failed = 0;

for (const dtype of dtypes) {
  console.log(`=== dtype=${dtype} ===`);
  let extractor;
  try {
    extractor = await tf.pipeline("feature-extraction", globalThis.RAG.MODEL_ID, { dtype });
  } catch (e) {
    console.log(`  could not load: ${e.message.slice(0, 120)}`);
    failed++;
    continue;
  }

  let minCos = 1, exact = 0, top1 = 0, maxDelta = 0;
  for (const p of probes) {
    const out = await extractor(QUERY_PREFIX + p.q, { pooling: "mean", normalize: true });
    const vec = out.data;
    const cos = dot(vec, p.vec);
    minCos = Math.min(minCos, cos);

    const got = globalThis.RAG.topK(vec, 5);
    const gotIds = got.map((h) => h.id).join(",");
    const wantIds = p.top5.map((h) => h.id).join(",");
    if (got[0].id === p.top5[0].id) top1++;
    if (gotIds === wantIds) exact++;
    maxDelta = Math.max(maxDelta,
      ...got.map((h, i) => Math.abs(h.score - p.top5[i].score)));

    console.log(`  ${gotIds === wantIds ? "ok  " : "DIFF"} cos=${cos.toFixed(5)}  ` +
      `${p.q.slice(0, 44)}`);
    if (gotIds !== wantIds) {
      console.log(`       py: ${wantIds}`);
      console.log(`       js: ${gotIds}`);
    }
  }

  const n = probes.length;
  console.log(`  --- min cosine ${minCos.toFixed(5)} · top-1 ${top1}/${n} · ` +
    `top-5 exact ${exact}/${n} · max delta ${maxDelta.toFixed(5)}`);
  const pass = exact === n && minCos > 0.9999;
  console.log(`  --- ${pass ? "PASS" : "FAIL"}  ${pass ? "" :
    "(retrieval order differs from the measured system)"}\n`);
  if (!pass) failed++;
}

process.exit(failed ? 1 : 0);
