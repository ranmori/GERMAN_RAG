// Functional test of the static eval page, in a real DOM.
//
// The static page is generated JS inside generated HTML, which is two layers
// where a quoting mistake produces a blank page rather than an error. It has
// already happened once: a Python-level escape collapsed inside the template
// and emitted `class="k"` unescaped, which `node --check` caught and no amount
// of reading did. So this runs the page for real and clicks all 25 entries.
//
// Needs jsdom, which is NOT a project dependency -- install it wherever:
//     npm install jsdom
//     node deploy/test_static.js deploy/static/index.html
const fs = require("fs");
const { JSDOM, VirtualConsole } = require("jsdom");

const file = process.argv[2];
const html = fs.readFileSync(file, "utf8");

const errors = [];
const vc = new VirtualConsole();
vc.on("jsdomError", (e) => errors.push("jsdomError: " + e.message));
vc.on("error", (m) => errors.push("console.error: " + m));
vc.on("warn", (m) => errors.push("console.warn: " + m));

const dom = new JSDOM(html, {
  runScripts: "dangerously",
  virtualConsole: vc,
  url: "https://example.invalid/",
});
const doc = dom.window.document;

function check(name, cond, detail) {
  if (cond) {
    console.log("  ok   " + name);
    return 0;
  }
  console.log("  FAIL " + name + (detail ? " -- " + detail : ""));
  return 1;
}

let bad = 0;
console.log("script errors:", errors.length ? errors : "none");
bad += check("no JS errors on load", errors.length === 0, errors.join(" | "));

const data = JSON.parse(doc.getElementById("data").textContent);
const n = data.entries.length;

// --- static scaffolding
bad += check("7 summary cards", doc.querySelectorAll("#cards .card").length === 7);
bad += check(n + " question buttons", doc.querySelectorAll("#qlist .qbtn").length === n);
bad += check("headline populated", doc.getElementById("headline").textContent.length > 150);
bad += check("model name shown",
  doc.getElementById("modelname").textContent === data.model,
  doc.getElementById("modelname").textContent);
bad += check("detail rendered on load",
  doc.getElementById("detail").innerHTML.length > 1000);
bad += check("no placeholder left in body",
  !doc.body.innerHTML.includes("__"),
  "found __ placeholder");

// metrics actually on screen, not just in the JSON
const cardText = doc.getElementById("cards").textContent;
for (const v of ["0.92", "0.86", "0.73", "1.00", "25"]) {
  bad += check("card shows " + v, cardText.includes(v), cardText.replace(/\s+/g, " "));
}

// --- every entry renders
const btns = Array.from(doc.querySelectorAll("#qlist .qbtn"));
const detail = doc.getElementById("detail");
let entryFails = 0;
const expectedFailures = [];

btns.forEach((b, i) => {
  b.dispatchEvent(new dom.window.MouseEvent("click", { bubbles: true }));
  const h = detail.innerHTML;
  const t = detail.textContent;
  const e = data.entries[i];
  const probs = [];

  if (h.length < 600) probs.push("detail too short (" + h.length + ")");
  if (t.includes("undefined")) probs.push('text contains "undefined"');
  if (t.includes("NaN")) probs.push("text contains NaN");
  if (!h.includes('class="qtext"')) probs.push("question block missing");
  if (!t.includes(e.question.slice(0, 25))) probs.push("question text not shown");
  if (e.retrieved.length && !h.includes('class="sec"')) probs.push("no section blocks");
  if (h.match(/class="sec"/g || []).length !== e.retrieved.length) {
    probs.push("section count " + (h.match(/class="sec"/g) || []).length +
      " != retrieved " + e.retrieved.length);
  }
  if (!e.grade.ok) {
    expectedFailures.push(e.qid);
    if (!t.includes("graded a failure")) probs.push("failure badge missing");
    if (!t.includes(e.grade.why)) probs.push("failure reason missing");
  }
  if (!e.answer.sufficient && !t.includes("Not covered by the retrieved sections")) {
    probs.push("refusal banner missing");
  }
  if (e.answer.conflict && !t.includes("Conflict between sections")) {
    probs.push("conflict block missing");
  }
  if (e.answer.citations.length && !h.includes('class="cites"')) {
    probs.push("citation list missing");
  }
  if (probs.length) {
    entryFails++;
    console.log("  FAIL " + e.qid + ": " + probs.join("; "));
  }
});
bad += check("all " + n + " entries render cleanly", entryFails === 0,
  entryFails + " entries had problems");

// --- the page's central claim
bad += check("exactly 3 graded failures",
  expectedFailures.length === 3, expectedFailures.join(","));
bad += check("failures are q16 q17 q19",
  expectedFailures.sort().join(",") === "q16,q17,q19",
  expectedFailures.join(","));

// q16 specifically: the worst failure must be unmistakable
const i16 = data.entries.findIndex((e) => e.qid === "q16");
btns[i16].dispatchEvent(new dom.window.MouseEvent("click", { bubbles: true }));
const t16 = detail.textContent;
bad += check("q16 badged a failure", t16.includes("graded a failure"));
bad += check("q16 says gold never cited", t16.includes("gold section never cited"));
bad += check("q16 marks ArbZG_18 never retrieved", t16.includes("never retrieved"));
bad += check("q16 callout present", t16.includes("worst failure"));
bad += check("q16 shows sufficiency call as correct",
  detail.innerHTML.includes('class="pill ok">correct'),
  "the sufficiency call WAS right; that is the point");

// q09: a correct refusal with recall 0 must NOT be badged a failure
const i09 = data.entries.findIndex((e) => e.qid === "q09");
btns[i09].dispatchEvent(new dom.window.MouseEvent("click", { bubbles: true }));
bad += check("q09 (correct refusal) not badged a failure",
  !detail.textContent.includes("graded a failure"));

// --- links
const links = Array.from(doc.querySelectorAll("#detail a[href]"));
bad += check("detail links are absolute http(s)",
  links.every((a) => /^https?:\/\//.test(a.getAttribute("href"))),
  links.map((a) => a.getAttribute("href")).slice(0, 3).join(" "));

console.log(bad ? "\n" + bad + " CHECK(S) FAILED" : "\nall checks passed");
process.exit(bad ? 1 : 0);
