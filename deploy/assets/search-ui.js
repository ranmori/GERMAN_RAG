/* Wiring for the live search box. Logic lives in search.js (which the node
 * test imports); this file only touches the DOM.
 *
 * The model download is behind an explicit button. 572 MB is not something to
 * start on page load, and a visitor who came to read the eval should never pay
 * for it -- which is also why corpus.json and vectors.bin are separate files.
 */
(function () {
  "use strict";

  var D = JSON.parse(document.getElementById("data").textContent);
  var LIVE = D.live;
  var el = function (id) { return document.getElementById(id); };
  var esc = function (s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c];
    });
  };

  var statusEl, answerEl, sourcesEl, qEl, kEl, keyEl, askBtn, loadBtn;

  function setStatus(html, kind) {
    statusEl.className = kind === "err" ? "callout" : (kind === "warn" ? "callout soft" : "meta");
    statusEl.innerHTML = html;
  }

  function renderHits(hits) {
    if (!hits.length) return "<p class=\"meta\">No sections retrieved.</p>";
    var out = ["<p class=\"meta\">" + hits.length + " sections, best first. The German is " +
      "the legally current wording and is what was indexed.</p>"];
    hits.forEach(function (h) {
      out.push('<details class="sec"' + (h.rank === 1 ? " open" : "") + ">" +
        "<summary><strong>" + h.rank + ". " + esc(h.law + " " + h.section) + "</strong> " +
        esc(h.title) + '<span class="meta mono">cos ' + h.score.toFixed(3) + "</span></summary>" +
        '<div class="body"><p class="de">' + esc(h.text) + "</p>" +
        '<p class="meta"><a href="' + esc(h.source_url) + '" rel="noopener">' +
        esc(h.id) + " on gesetze-im-internet.de</a></p></div></details>");
    });
    return out.join("");
  }

  // Same precedence as the gallery renderer and as format_answer() in
  // 05_answer.py: the not-covered caveat leads so it cannot be skimmed past,
  // conflict is surfaced, and a citation naming a section that was not
  // retrieved is flagged rather than printed as a dead link.
  function renderAnswer(data, hits) {
    var byId = {};
    hits.forEach(function (h) { byId[h.id] = h; });
    var out = [];
    if (!data.sufficient) {
      out.push('<div class="refused"><strong>Not covered by the retrieved sections.</strong> ' +
        "The model was asked to refuse rather than guess when the sections it was given " +
        "do not answer the question. This is a correct outcome, not an error.</div>");
    }
    out.push('<div class="answer">' + esc(data.answer) + "</div>");
    if (data.conflict) {
      out.push('<div class="callout soft"><strong>Conflict between sections.</strong> ' +
        esc(data.conflict) + "</div>");
    }
    if ((data.citations || []).length) {
      out.push('<h3>Cited</h3><ul class="cites">' + data.citations.map(function (c) {
        var h = byId[c.id];
        if (!h) {
          return '<li><span class="miss">&#9888; ' + esc(c.id) +
            " was never retrieved — fabricated citation.</span> " + esc(c.why) + "</li>";
        }
        return "<li><strong>" + esc(c.cite || c.id) + "</strong> " +
          '<span class="meta">(hit ' + h.rank + ")</span> — " + esc(c.why) +
          ' <a class="mono" href="' + esc(h.source_url) + '" rel="noopener">source</a></li>';
      }).join("") + "</ul>");
    }
    var u = data._usage;
    if (u) {
      out.push('<p class="meta mono">' + esc(u.model) + " · " + u.input_tokens +
        " in / " + u.output_tokens + " out tokens</p>");
    }
    return out.join("");
  }

  async function enable() {
    loadBtn.disabled = true;
    try {
      setStatus("Fetching the index (0.3 MB)…");
      await RAG.loadIndex("");
      setStatus("Loading " + esc(RAG.MODEL_ID) + " at " + RAG.DTYPE +
        " — about 572 MB, cached by your browser afterwards…");
      await RAG.loadModel(function (p) {
        if (p && p.status === "progress" && p.total) {
          var pct = Math.round((p.loaded / p.total) * 100);
          setStatus("Downloading " + esc(p.file || "model") + ": " + pct + "%");
        }
      });
      setStatus("Model ready — retrieval now runs in this tab, with no server.");
      loadBtn.style.display = "none";
      askBtn.disabled = false;
      qEl.disabled = false;
    } catch (e) {
      setStatus("<strong>Could not start live search.</strong> " + esc(e.message) +
        " The graded eval above is unaffected.", "err");
      loadBtn.disabled = false;
    }
  }

  async function ask() {
    var q = (qEl.value || "").trim();
    if (!q) { setStatus("Type a question first.", "warn"); return; }
    askBtn.disabled = true;
    answerEl.innerHTML = "";
    try {
      setStatus("Embedding the question and scoring 82 sections…");
      var hits = await RAG.search(q, Number(kEl.value), LIVE.query_prefix, "");
      sourcesEl.innerHTML = renderHits(hits);

      var key = (keyEl.value || "").trim();
      if (!key) {
        setStatus("Retrieval done. These are the sections an answer would be built " +
          "from — generating one costs a request, so it needs your own " +
          '<a href="https://aistudio.google.com/apikey" rel="noopener">Google AI Studio</a> ' +
          "key (free, no card). Nothing is stored and it is sent only to Google.", "warn");
        askBtn.disabled = false;
        return;
      }

      setStatus("Asking " + esc(LIVE.model) + "…");
      var prompt = RAG.buildPrompt(q, hits);
      var data = await RAG.generate(prompt, {
        apiKey: key, model: LIVE.model, system: LIVE.system,
        schema: LIVE.schema, maxTokens: LIVE.max_tokens,
      });
      answerEl.innerHTML = renderAnswer(data, hits);
      setStatus("Answered. The sections on the right are exactly what the model was given.");
    } catch (e) {
      setStatus("<strong>" + esc(e.message) + "</strong>", "err");
    }
    askBtn.disabled = false;
  }

  document.addEventListener("DOMContentLoaded", function () {
    statusEl = el("live-status"); answerEl = el("live-answer");
    sourcesEl = el("live-sources"); qEl = el("live-q"); kEl = el("live-k");
    keyEl = el("live-key"); askBtn = el("live-ask"); loadBtn = el("live-load");
    if (!loadBtn) return;
    loadBtn.addEventListener("click", enable);
    askBtn.addEventListener("click", ask);
    qEl.addEventListener("keydown", function (ev) {
      if (ev.key === "Enter" && !askBtn.disabled) ask();
    });
    document.querySelectorAll("[data-example]").forEach(function (b) {
      b.addEventListener("click", function () {
        qEl.value = b.getAttribute("data-example");
        if (!askBtn.disabled) ask();
      });
    });
  });
})();
