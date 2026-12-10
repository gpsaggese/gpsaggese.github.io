// The Ask view: an answer, and under it the stages the pipeline went through to produce it.
import { el, api, plural, num, truncate, spinner, errorBox, badge, chip, short, titleOf } from "./dom.js";
import { explain } from "./glossary.js";
import { termify, termsIn, glossaryInfo } from "./terms.js";

const SET_NAME = { record_fields: "decision sections", record_whole: "whole decision records", code: "code", readme: "the README" };
const WHY = {
  retrieved: "matched the question", governs: "decision that governs a retrieved file", linked_file: "code file linked to a retrieved decision",
  superseded_by: "newer decision that replaces part of a retrieved one", supersedes: "older decision that a retrieved one partly replaces",
  references: "decision referenced by a retrieved one", blame: "most recent change to this code", supersede_note: "note added to the context",
};
const WARNING = {
  stale_score: ["warn", "Code has changed", "The code this decision governs has changed a lot since it was written."],
  dead_identifier: ["bad", "Name no longer exists", "The record names something that no longer exists in the code."],
  no_linked_code: ["plain", "No staleness score", "This decision has no linked code, so there is no staleness score."],
  superseded_statement: ["warn", "Partly replaced", "A newer decision overrules part of what the answer relied on."],
};

// Text with `code` spans and [citation] chips, built from DOM nodes so model text can't inject markup.
// With terms: true, known codebase terms also carry a tooltip with their definition.
export function inline(text, known, { terms = false } = {}) {
  const seg = (s) => (terms ? termify(s) : [s]);
  const out = [];
  const pattern = /`([^`\n]+)`|\[([^\[\]\n]+)\]/g;
  let last = 0, m;
  while ((m = pattern.exec(text))) {
    out.push(seg(text.slice(last, m.index)));
    if (m[1] !== undefined) out.push(el("code", { text: m[1] }));
    else m[2].split(/[,;]/).map((s) => s.trim().replace(/`/g, "")).filter(Boolean).forEach((c) => out.push(chip(c, { known: known.has(c) })));
    last = m.index + m[0].length;
  }
  out.push(seg(text.slice(last)));
  return out;
}

// A warning says what it means first, and keeps the technical detail underneath.
export function warningList(list) {
  return list.map((w) => {
    const [kind, label, meaning] = WARNING[w.kind] || ["plain", w.kind, ""];
    return el("div", { class: "warn" },
      el("div", {}, badge(label, kind, meaning), " ", el("strong", { text: titleOf(w.record_id) || short(w.record_id) })),
      w.plain ? el("div", { class: "wplain", text: w.plain }) : null,
      el("div", { class: "wtech", text: w.detail }));
  });
}

function answerBody(r, terms) {
  const known = new Set(r.sources_checked);
  if (r.outcome === "abstained") return el("div", { class: "answer" }, "No recorded rationale found.");
  if (r.route === "graph") return el("div", { class: "answer" }, r.text.split("\n")[0], el("div", {}, r.sources_checked.map((s) => el("div", {}, chip(s)))));
  return el("div", { class: "answer" }, inline(r.text, known, { terms }));
}

const outcomeBadge = (r) => (r.outcome === "abstained" ? badge("abstained", "bad") : badge("answered", "ok"));

// The rewrite for a newcomer. It sits above the cited answer and is labelled as a rewrite.
function plainBox(p) {
  const lines = p.text.split(/\n+/).filter(Boolean).map((line) => {
    const m = /^(Short answer|Why|What it means):\s*(.*)$/i.exec(line);
    return m ? el("p", {}, el("strong", { text: m[1] + ": " }), termify(m[2])) : el("p", {}, termify(line));
  });
  return el("div", { class: "plainbox" },
    el("div", { class: "plainhead" }, el("strong", { text: "In plain words" }), el("span", { class: "note", text: "  A rewrite of the answer below for a newcomer. It adds nothing new." })),
    lines,
    p.novel.length ? el("div", { class: "warn" }, el("div", { class: "wplain", text: `Check this summary: it mentions ${p.novel.join(", ")}, which the answer below doesn't.` })) : null);
}

function termsBox(texts) {
  const found = termsIn(texts);
  if (!found.length) return null;
  const info = glossaryInfo();
  return el("details", { class: "explain terms", open: true }, el("summary", { text: `Terms in this answer (${found.length})` }),
    el("dl", {}, found.map((t) => [el("dt", { text: t.term }), el("dd", { text: t.short })])),
    info.reviewed ? null : el("p", { class: "note", text: info.note }));
}

// ---- the stages ------------------------------------------------------------------------------------------
function stage(title, status, kind, ...body) {
  return el("li", { class: "stage" + (kind === "off" ? " off" : "") }, el("div", { class: "snum" }),
    el("div", { class: "sbody" }, el("div", { class: "shead" }, el("strong", { text: title }), badge(status, kind === "off" ? "plain" : kind)), ...body));
}

function numbered(stages) {
  const items = stages.filter(Boolean);
  items.forEach((li, i) => { li.querySelector(".snum").textContent = String(i + 1); });
  return el("ol", { class: "flow" }, items);
}

function highlightWord(text, word) {
  const i = word ? text.toLowerCase().indexOf(word.toLowerCase()) : -1;
  return i < 0 ? [text] : [text.slice(0, i), el("mark", { text: text.slice(i, i + word.length) }), text.slice(i + word.length)];
}

function routeStage(r) {
  const t = r.trace.route;
  if (t.how === "off") return stage("Route", "off", "off", el("p", { text: "This configuration has no router. The question goes straight to a single search pool." }), explain("route"));
  const how = t.how === "rule" ? `Chosen by a rule: ${t.rule}.` : t.how === "fallback" ? `${t.rule}. The LLM replied “${t.llm_reply}”.` : t.rule + ".";
  return stage("Route", t.how === "fallback" ? "LLM chose" : "by rule", "ok",
    el("p", { class: "qline" }, ...highlightWord(r.question, t.matched[0] || ""), "  →  ", badge(t.value, "kind")),
    el("p", { class: "note", text: how }), explain("route"));
}

function retrieveStage(r) {
  const t = r.trace.retrieve;
  if (!t) return null;
  const calls = t.calls.map((c) => el("div", { class: "call" },
    el("div", { class: "note" }, `Searched ${c.sets.map((s) => SET_NAME[s] || s).join(" + ")}, top ${c.top}, `, c.vectors ? "keyword and vector search combined" : "keyword search only",
      c.boost ? [" · ", badge(`rationale ×${c.boost.rationale}`, "kind", "This question is about intent, so rationale text is weighted up")] : null),
    el("div", { class: "scroll" }, el("table", {}, el("tr", {}, ["#", "Result", "Keyword", "Vector", "Score"].map((h) => el("th", { text: h }))),
      c.hits.map((h, i) => el("tr", {}, el("td", { class: "num", text: i + 1 }),
        el("td", {}, chip(h.source_id), " ", h.field && h.field !== "whole" && h.source_type === "record" ? badge(h.field, "kind") : null, el("div", { class: "note", text: truncate(h.preview.replace(/\s+/g, " "), 110) })),
        el("td", { class: "num", text: h.keyword_rank ?? "–" }), el("td", { class: "num", text: h.vector_rank ?? "–" }),
        el("td", { class: "num", text: h.score.toFixed(4) })))))));
  return stage("Retrieve", t.mode, "ok", calls, explain("search"));
}

function expandStage(r) {
  const t = r.trace.expand, cfg = r.trace.config;
  if (!t) return null;
  const why = new Map();
  for (const l of t.log) (why.get(l.source_id) || why.set(l.source_id, []).get(l.source_id)).push(l);
  const used = Math.min(100, (t.tokens.after / t.tokens.limit) * 100);
  const rows = t.blocks.map((b) => el("div", { class: "ctxrow" }, el("div", {}, chip(b.source_id), " ", badge(b.kind, "kind"), b.date ? el("span", { class: "muted", text: " " + b.date }) : null, el("span", { class: "muted", text: ` · ${num(b.tokens)} tokens` })),
    el("ul", { class: "why" }, (why.get(b.source_id) || []).filter((l) => l.step !== "supersede_note").map((l) => el("li", {}, el("em", { text: (WHY[l.step] || l.step) + ": " }), l.detail))),
    b.notes.map((n) => el("blockquote", { text: n }))));
  const off = [];
  if (!cfg.use_links) off.push("links to code");
  if (!cfg.decision_aware) off.push("supersede and reference expansion, and warnings");
  return stage("Expand into context", cfg.decision_aware ? "decision-aware" : cfg.use_links ? "links only" : "basic", cfg.decision_aware ? "ok" : "off",
    el("p", { class: "note", text: `${plural(t.blocks.length, "source")} went to the model.` }), rows,
    t.dropped.length ? el("p", { class: "note" }, "Dropped to fit the size limit: ", t.dropped.map((d) => `${short(d.source_id)} (${num(d.tokens)} tokens)`).join(", ")) : null,
    el("div", { class: "budget", role: "img", "aria-label": `${t.tokens.after} of ${t.tokens.limit} tokens` }, el("i", { style: `width:${used}%` }), el("span", { class: "note", text: `${num(t.tokens.after)} of ${num(t.tokens.limit)} tokens` })),
    off.length ? el("p", { class: "note", text: `Not active in ${cfg.name}: ${off.join("; ")}.` }) : null,
    t.warnings.length ? [el("h4", { text: "Warnings prepared for this context" }), warningList(t.warnings)] : null, explain("expand"));
}

function answerStage(r) {
  const t = r.trace.answer;
  if (!t) return null;
  const known = new Set(r.sources_checked);
  const abstained = t.raw.startsWith("NO_RECORDED_RATIONALE");
  return stage("Answer", abstained ? "no rationale found" : "answered", abstained ? "bad" : "ok",
    el("p", { class: "note", text: `Model: ${t.model}. It saw only the sources below and the question.` }),
    abstained ? el("p", {}, "The model replied with the fixed phrase meaning the sources hold no reason for this. The system turns that into an abstention.") : el("div", { class: "answer" }, inline(t.raw, known)),
    el("details", {}, el("summary", { text: "The exact context sent to the model" }), el("pre", { class: "ctext", text: t.context })),
    el("details", {}, el("summary", { text: "The instructions given to the model" }), el("pre", { class: "ctext", text: t.system_prompt })), explain("answer"));
}

function verifyStage(r) {
  const v = r.trace.verify;
  if (!v) return null;
  if (!v.enabled) return stage("Verify citations", "off", "off", el("p", { text: `Not checked in ${r.config}. Every sentence the model wrote is kept as it came. Only B4 checks sentences.` }), explain("verify"));
  const known = new Set(r.sources_checked);
  const slider = el("input", { type: "range", min: "0", max: "1", step: "0.05", value: String(v.threshold), "aria-label": "Entailment threshold" });
  const readout = el("strong"), summary = el("p"), rows = el("div", { class: "scroll" });
  const draw = () => {
    const t = Number(slider.value);
    readout.textContent = t.toFixed(2);
    const kept = r.claims.filter((c) => c.in_context && c.entailment !== null && c.entailment >= t).length;
    rows.replaceChildren(el("table", {}, el("tr", {}, ["Sentence", "Cites", "Entailment", "Verdict"].map((h) => el("th", { text: h }))),
      r.claims.map((c) => {
        const ok = c.in_context && c.entailment !== null && c.entailment >= t;
        const score = c.entailment === null ? el("span", { class: "note", text: "not checked: bad citation" })
          : el("div", {}, c.entailment.toFixed(2), el("div", { class: "rbar" }, el("i", { class: ok ? "ok" : "bad", style: `width:${c.entailment * 100}%` }), el("b", { style: `left:${t * 100}%` })));
        return el("tr", {}, el("td", {}, inline(c.text, known), c.evidence ? el("details", {}, el("summary", { text: "Closest passage in the cited source" }), el("p", { class: "note", text: c.evidence_source }), el("blockquote", { text: c.evidence })) : null),
          el("td", {}, c.citations.map((i) => chip(i, { known: known.has(i) }))), el("td", {}, score), el("td", {}, badge(ok ? "kept" : c.in_context ? "removed" : "bad citation", ok ? "ok" : "bad")));
      })));
    const removed = r.claims.length - kept;
    summary.textContent = kept === 0 ? "At this threshold every sentence would be removed, so the system would abstain."
      : `At this threshold ${kept} of ${r.claims.length} sentences are kept` + (removed ? ` and ${removed} removed.` : ".");
    summary.className = Math.abs(t - v.threshold) < 1e-9 ? "note" : "note whatif";
    if (Math.abs(t - v.threshold) >= 1e-9) summary.textContent += ` (what-if: the real threshold is ${v.threshold})`;
  };
  slider.addEventListener("input", draw);
  draw();
  return stage("Verify citations", "checked", "ok",
    el("p", { class: "note", text: `A sentence is kept if its citation was in the context and ${v.model.split("/").pop()} finds it supported. Drag the slider to see what a different threshold would do to this answer.` }),
    el("label", { class: "slider" }, "Threshold ", slider, " ", readout), summary, rows, explain("verify"));
}

function plainStage(r) {
  const p = r.trace.plain;
  if (!p) return null;
  return stage("Plain words", "extra step", "ok",
    el("p", { class: "note", text: `After the checks, ${p.model} rewrote the ${plural(p.sentences.length, "sentence")} that passed. It can't see the sources, it is told not to add anything, and it may only explain ${p.terms.length ? p.terms.join(", ") : "no terms"} using the glossary.` }),
    el("details", {}, el("summary", { text: "The sentences it was given" }), p.sentences.map((s) => el("p", { text: s }))),
    p.novel.length ? el("div", { class: "warn" }, el("div", { class: "wplain", text: `A guard found words in the rewrite that the answer doesn't contain: ${p.novel.join(", ")}.` }))
      : el("p", { class: "note", text: "A guard found no number, acronym or name in the rewrite that isn't in the answer." }));
}

function outcomeStage(r) {
  const removed = r.text.match(/\((\d+) unsupported sentences? removed\.\)/);
  return stage("Outcome", r.outcome, r.outcome === "answered" ? "ok" : "bad",
    el("p", { text: r.outcome === "abstained" ? "The system declined to answer, rather than risk inventing a reason." : "The answer above is what the reader sees." + (removed ? ` ${removed[1]} sentence(s) failed the check and were removed.` : "") }),
    r.warnings.length ? warningList(r.warnings) : el("p", { class: "note", text: "No warnings apply to this answer." }), explain("warnings"));
}

export function stageList(r) {
  const t = r.trace;
  if (r.route === "graph") {
    return numbered([routeStage(r),
      stage("Graph lookup", "no LLM", "ok", el("p", { text: `The system looked this up directly in the decision graph (lookup: ${t.graph.lookup}${t.graph.path ? `, path: ${t.graph.path}` : ""}${t.graph.entities && t.graph.entities.record ? `, record: ${t.graph.entities.record}` : ""}). Nothing was retrieved, and no answer model or verifier was involved.` }),
        t.graph.records.map((id) => el("div", {}, chip(id)))), outcomeStage(r)]);
  }
  return numbered([routeStage(r), retrieveStage(r), expandStage(r), answerStage(r), verifyStage(r), plainStage(r), outcomeStage(r)]);
}

function resultCard(r, heading, note, { terms = false } = {}) {
  return el("div", { class: "card" }, heading ? el("div", { class: "cardtitle" }, el("strong", { text: heading }), note ? el("span", { class: "note", text: "  " + note }) : null) : null,
    el("div", {}, outcomeBadge(r), " ", badge("route: " + r.route, "plain")),
    r.plain ? plainBox(r.plain) : null, r.plain ? el("h4", { text: "The answer, with sources" }) : null,
    answerBody(r, terms), terms ? termsBox([r.text, r.plain && r.plain.text]) : null, warningList(r.warnings));
}

// ---- the page --------------------------------------------------------------------------------------------
let page = null;

function build(meta) {
  const q = el("textarea", { id: "q", placeholder: "Why was the Atomikos transaction extension removed?", "aria-label": "Question" });
  const cfg = el("select", { "aria-label": "Configuration" }, meta.configs.map((c) => el("option", { value: c.name, text: `${c.name}: ${c.note}` })));
  cfg.value = "B4";
  const sample = el("select", { "aria-label": "Test questions" }, el("option", { value: "", text: "Choose a test question…" }),
    meta.samples.map((s) => el("option", { value: s.question, text: `${s.id} · ${s.type.replace(/_/g, " ")} · ${s.question}` })));
  sample.addEventListener("change", () => { if (sample.value) q.value = sample.value; });
  const result = el("div");
  const ask = el("button", { class: "btn", text: "Ask" }), compare = el("button", { class: "btn ghost", text: "Compare B0–B4" });
  const busy = (on) => { ask.disabled = on; compare.disabled = on; };

  ask.addEventListener("click", async () => {
    const question = q.value.trim();
    if (!question) return q.focus();
    busy(true);
    result.replaceChildren(spinner("Retrieving, answering and checking citations. The first question takes longer while the models load."));
    try {
      const r = await api("/api/ask", { question, config: cfg.value, plain: true });
      result.replaceChildren(resultCard(r, null, null, { terms: true }), el("h3", { class: "flowhead", text: "How this answer was made" }), stageList(r));
    } catch (e) { result.replaceChildren(errorBox(e.message)); }
    busy(false);
  });
  compare.addEventListener("click", async () => {
    const question = q.value.trim();
    if (!question) return q.focus();
    busy(true);
    const grid = el("div", { class: "grid" });
    result.replaceChildren(el("p", { class: "note", text: "The same question through each configuration. Open “Show the steps” on any card. Comparison skips the plain-words summary." }), grid);
    for (const c of meta.configs) {
      const holder = spinner(`${c.name}: working…`);
      grid.append(holder);
      try {
        const r = await api("/api/ask", { question, config: c.name });
        const card = resultCard(r, c.name, c.note);
        card.append(el("details", {}, el("summary", { text: "Show the steps" }), stageList(r)));
        holder.replaceWith(card);
      } catch (e) { holder.replaceWith(errorBox(`${c.name}: ${e.message}`)); }
    }
    busy(false);
  });
  return el("div", {}, el("p", { class: "lead", text: "Ask a question about the repository's design. You get a plain-words summary, the cited answer, and the stages the pipeline went through to produce it." }),
    el("div", { class: "card" }, el("label", { for: "q", text: "Question" }), q,
      el("div", { class: "row" }, el("div", { class: "grow" }, el("label", { text: "Configuration" }), cfg), ask, compare),
      el("div", { class: "samples" }, el("label", { text: "Or pick a test question" }), sample),
      el("p", { class: "note", text: "New questions call OpenAI twice: once to answer, once for the plain-words summary. Repeated questions come from the cache and are free." })),
    result, explain("configs", "What are B0 to B4?"));
}

export function renderAsk(root, meta) {
  page = page || build(meta);
  root.replaceChildren(page);
}
