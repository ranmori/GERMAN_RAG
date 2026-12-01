/* Live retrieval and answering, entirely in the browser.
 *
 * WHY THIS EXISTS: a new Gradio Space needs HF PRO, and static Spaces are
 * free. The only thing that genuinely needed a server was embedding an
 * arbitrary query -- the index is 82x768 floats (0.25 MB) and cosine over 82
 * rows is microseconds. So the embedding model runs client-side via
 * transformers.js and nothing is hosted at all.
 *
 * FIDELITY IS THE WHOLE POINT. This page advertises measured numbers
 * (sufficient 0.92, citation recall 0.86), so live search has to be the system
 * that produced them, not an approximation:
 *
 *   - dtype is fp16, NOT q8. Measured against Python for 7 questions: fp16
 *     gives cosine 1.00000 and identical top-5 ordering 7/7 (max score delta
 *     0.00006). q8 gives 0.979-0.991 and identical ordering only 1/7, and even
 *     changed set membership. That is not quantization being unlucky -- E5
 *     cosines sit in a ~0.05-wide band here (notes.md 6), so sections are
 *     near-tied and a 0.02 perturbation reshuffles them. fp16 costs 555 MB
 *     against int8's 278 MB and is worth it.
 *   - buildPrompt below is a byte-exact port of build_prompt in
 *     scripts/05_answer.py. deploy/test_search.mjs asserts that for all 25
 *     eval questions against a Python-generated fixture. If you change the
 *     Python, that test fails and you change this too.
 *   - SYSTEM and SCHEMA are not duplicated here at all: they are read from
 *     05_answer.py at build time and handed in by the page.
 *
 * Deliberately NOT here: any lexical/BM25 fallback for when the model is not
 * loaded. BM25 scores 0.021 MRR on English questions over this corpus, and
 * shipping it as "search" would contradict the finding the page reports.
 *
 * Loads in a browser as a classic script and in node via require(), so the
 * test runs the same code the page does.
 */
(function (global) {
  "use strict";

  var MODEL_ID = "Xenova/multilingual-e5-base";
  var DTYPE = "fp16";
  // transformers.js is pulled only when someone actually uses the box, so a
  // visitor who just reads the eval downloads none of it.
  var CDN = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.0";

  var extractor = null;
  var corpus = null;     // id -> full chunk record (needs law_title for the prompt)
  var ids = null;        // row order, matching vectors
  var vectors = null;    // Float32Array, rows * dim, L2-normalised by step 03
  var dim = 0;

  /* ---------------------------------------------------------------- loading */

  async function loadIndex(base) {
    if (vectors) return;
    base = base || "";
    var cRes = await fetch(base + "corpus.json");
    if (!cRes.ok) throw new Error("could not fetch corpus.json (" + cRes.status + ")");
    var c = await cRes.json();
    corpus = c.sections;
    ids = c.ids;
    dim = c.dim;

    var vRes = await fetch(base + "vectors.bin");
    if (!vRes.ok) throw new Error("could not fetch vectors.bin (" + vRes.status + ")");
    var buf = await vRes.arrayBuffer();
    vectors = new Float32Array(buf);
    if (vectors.length !== ids.length * dim) {
      throw new Error("index corrupt: " + vectors.length + " floats but " +
        ids.length + " ids x " + dim + " dims");
    }
  }

  async function loadModel(onProgress) {
    if (extractor) return extractor;
    var mod = await import(CDN);
    mod.env.allowLocalModels = false;
    extractor = await mod.pipeline("feature-extraction", MODEL_ID, {
      dtype: DTYPE,
      progress_callback: onProgress || undefined,
    });
    return extractor;
  }

  /* -------------------------------------------------------------- retrieval */

  async function embedQuery(question, queryPrefix) {
    var ex = await loadModel();
    // E5 requires the "query: " prefix, and sentence-transformers applies mean
    // pooling + L2 normalisation. All three must match scripts/03_embed.py or
    // the vectors are not in the same space. The prefix comes from the index
    // metadata rather than being hardcoded, for the same reason step 4 reads
    // it from meta.json.
    var out = await ex(queryPrefix + question, { pooling: "mean", normalize: true });
    return out.data;
  }

  // Same arithmetic as search_semantic in scripts/04_search.py: stored vectors
  // are normalised, so a dot product IS cosine, and no score threshold is
  // applied anywhere (notes.md 6 -- the band is too narrow to threshold).
  function topK(queryVec, k) {
    var n = ids.length;
    var scored = new Array(n);
    for (var row = 0; row < n; row++) {
      var off = row * dim;
      var s = 0;
      for (var j = 0; j < dim; j++) s += vectors[off + j] * queryVec[j];
      scored[row] = { id: ids[row], score: s };
    }
    scored.sort(function (a, b) { return b.score - a.score; });
    return scored.slice(0, k).map(function (h, i) {
      var rec = corpus[h.id];
      return {
        id: h.id, rank: i + 1, score: h.score, mode: "semantic",
        law: rec.law, law_title: rec.law_title, section: rec.section,
        title: rec.title, text: rec.text, source_url: rec.source_url,
      };
    });
  }

  async function search(question, k, queryPrefix, base) {
    await loadIndex(base);
    var vec = await embedQuery(question, queryPrefix);
    return topK(vec, k);
  }

  /* ----------------------------------------------------------------- prompt */

  // Byte-exact port of build_prompt() in scripts/05_answer.py. Sections first,
  // question last. Verified against Python for all 25 eval questions by
  // deploy/test_search.mjs -- do not "tidy" the whitespace.
  function buildPrompt(question, hits) {
    var parts = hits.map(function (h) {
      return "--- SECTION " + h.rank + " (id: " + h.id + ") ---\n" +
        h.law_title + " (" + h.law + ") " + h.section +
        (h.title ? " — " + h.title : "") + "\n" +
        "Source: " + h.source_url + "\n\n" +
        h.text;
    });
    var sections = parts.join("\n\n");
    return hits.length + " sections were retrieved for this question, in order of " +
      "estimated relevance. The order is a guess from a similarity search, " +
      "not a judgement about the law: read all of them.\n\n" +
      sections + "\n\n--- QUESTION ---\n" + question;
  }

  /* ------------------------------------------------------------- generation */

  // Mirrors ask_openai_compatible() in scripts/05_answer.py, including its
  // two JSON strategies and the reason for each. Google's endpoint sends
  // CORS headers for this origin and allows the authorization header, so the
  // key never leaves the visitor's browser -- there is no proxy to trust.
  async function generate(prompt, opts) {
    var url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions";
    var headers = {
      "Authorization": "Bearer " + opts.apiKey,
      "Content-Type": "application/json",
    };
    var base = {
      model: opts.model,
      max_tokens: opts.maxTokens || 8000,   // headroom for thinking tokens, not prose
      messages: [
        { role: "system", content: opts.system },
        { role: "user", content: prompt },
      ],
    };

    function post(body) {
      return fetch(url, { method: "POST", headers: headers, body: JSON.stringify(body) });
    }

    // Strategy 1: server-enforced schema -- the reply cannot violate SCHEMA.
    var body = Object.assign({}, base, {
      response_format: {
        type: "json_schema",
        json_schema: { name: "labour_law_answer", strict: true, schema: opts.schema },
      },
    });
    var r = await post(body);

    // A 400 can mean "this model does not do json_schema", but it is also what
    // a bad key or model id returns. Only downgrade when the body says so.
    if (r.status === 400) {
      var t400 = await r.text();
      if (/response_format|json_schema|schema/i.test(t400)) {
        var body2 = Object.assign({}, base, {
          response_format: { type: "json_object" },
          messages: [
            { role: "system", content: opts.system },
            {
              role: "user", content: prompt +
                "\n\n--- REPLY FORMAT ---\nReply with JSON only, matching this schema exactly:\n" +
                JSON.stringify(opts.schema, null, 2),
            },
          ],
        });
        r = await post(body2);
      } else {
        throw new Error("Gemini returned 400: " + t400.slice(0, 400));
      }
    }
    if (r.status === 401 || r.status === 403) {
      throw new Error("key rejected (" + r.status + "). Check the key is a Google AI " +
        "Studio key for the Gemini API.");
    }
    if (r.status === 429) throw new Error("rate limited by the free tier; wait a minute.");
    if (!r.ok) throw new Error("Gemini returned " + r.status + ": " + (await r.text()).slice(0, 400));

    var payload = await r.json();
    var choice = (payload.choices || [])[0];
    if (!choice) throw new Error("unexpected response shape");
    if (choice.finish_reason === "length") {
      throw new Error("response hit max_tokens before finishing; lower k");
    }
    var text = ((choice.message || {}).content || "").trim();
    if (!text) throw new Error("empty reply (finish_reason=" + choice.finish_reason + ")");

    // Some models fence JSON despite being told not to.
    if (text.indexOf("```") === 0) {
      text = text.indexOf("\n") >= 0 ? text.slice(text.indexOf("\n") + 1) : text;
      var fence = text.lastIndexOf("```");
      if (fence >= 0) text = text.slice(0, fence);
    }

    var data;
    try {
      data = JSON.parse(text);
    } catch (e) {
      throw new Error("model did not return valid JSON: " + e.message);
    }
    // Under strategy 2 nothing guaranteed the shape, so check it here rather
    // than letting the renderer fail on a missing key.
    var missing = (opts.schema.required || []).filter(function (key) {
      return !(key in data);
    });
    if (missing.length) throw new Error("reply omitted: " + missing.join(", "));
    if (!("conflict" in data)) data.conflict = null;

    var usage = payload.usage || {};
    data._usage = {
      model: payload.model || opts.model,
      input_tokens: usage.prompt_tokens || 0,
      output_tokens: usage.completion_tokens || 0,
    };
    return data;
  }

  global.RAG = {
    MODEL_ID: MODEL_ID,
    DTYPE: DTYPE,
    loadIndex: loadIndex,
    loadModel: loadModel,
    embedQuery: embedQuery,
    topK: topK,
    search: search,
    buildPrompt: buildPrompt,
    generate: generate,
    isModelLoaded: function () { return !!extractor; },
    isIndexLoaded: function () { return !!vectors; },
  };
})(typeof globalThis !== "undefined" ? globalThis : this);
