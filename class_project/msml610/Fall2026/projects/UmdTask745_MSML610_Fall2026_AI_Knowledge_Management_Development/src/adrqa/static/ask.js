// The Ask view: an answer, and under it the stages the pipeline went through to produce it.
import { el, api, plural, num, truncate, spinner, errorBox, badge, chip, short, titleOf, announce } from "./dom.js";
import { explain } from "./glossary.js";
import { termify } from "./terms.js";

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

export function answerBody(r, terms = false) {
  const known = new Set(r.sources_checked || []);
  if (r.outcome === "abstained") return el("div", {},
    el("p", { class: "answer", text: "No recorded rationale found in the retrieved sources." }),
    el("p", { class: "note", text: "This is not proof that the entire repository lacks a rationale." }),
    known.size ? el("details", {}, el("summary", { text: `Sources checked (${known.size})` }), [...known].map((id) => el("div", {}, chip(id)))) : null);
  if (r.route === "graph") return el("div", {},
    el("div", { class: "answer graph-answer", text: r.text }),
    known.size ? el("div", { class: "source-links" }, [...known].map((id) => el("div", {}, chip(id)))) : null);
  const blocks = r.text.split(/\n\s*\n|(?<=\])\s+(?=[A-Z0-9`])/).filter((line) => line.trim());
  return el("div", { class: "answer cited-prose" }, blocks.map((line) => {
    const text = line.trim();
    if (/^\(\d+ unsupported sentences? removed\.\)$/.test(text))
      return el("p", { class: "screening-note", text });
    return el("p", {}, inline(text, known, { terms }));
  }));
}

export function outcomeBadge(r, config = r.config) {
  if (r.outcome === "abstained") return badge("Abstained", "plain");
  if (r.route === "graph") return badge("Graph lookup", "plain");
  if (config === "B4" && r.claims?.some((c) => c.supported && c.entailment !== null && c.entailment !== undefined))
    return badge("NLI-screened answer", "ok", "Heuristic screening, not a correctness guarantee");
  return badge("Generated answer (not NLI-screened)", "plain");
}

// The rewrite for a newcomer. It sits BELOW the cited answer: it is a second generation pass and
// nothing in it has been checked against a source (UI_REDESIGN.md, audit H6).
function plainBox(p) {
  const lines = p.text.split(/\n+/).filter(Boolean).map((line) => {
    const m = /^(Short answer|Why|What it means):\s*(.*)$/i.exec(line);
    return m ? el("p", {}, el("strong", { text: m[1] + ": " }), termify(m[2])) : el("p", {}, termify(line));
  });
  return el("section", { class: "card plainbox" },
    el("h3", { text: "In plain words" }), el("p", { class: "note", text: "Generated rewrite of the cited answer; not independently checked against the sources." }),
    lines,
    p.novel.length ? el("div", { class: "warn" }, el("div", { class: "wplain", text: `Check this summary: it mentions ${p.novel.join(", ")}, which the answer above doesn't.` })) : null);
}

// ---- the stages ------------------------------------------------------------------------------------------
function stage(title, status, kind, ...body) {
  return el("li", { class: "stage" + (kind === "off" ? " off" : ""), "data-stage-title": title, "data-stage-status": status },
    el("div", { class: "snum" }), el("div", { class: "sbody" },
      el("div", { class: "shead" }, el("strong", { text: title }), badge(status, kind === "off" ? "plain" : kind)), ...body));
}

function numbered(stages) {
  const items = stages.filter(Boolean);
  let selected = 0;
  const buttons = items.map((li, i) => {
    li.querySelector(".snum").textContent = String(i + 1);
    return el("button", { class: "trace-step", "aria-pressed": "false", onclick: () => select(i) },
      el("span", { class: "trace-step-number", text: String(i + 1) }),
      el("span", { class: "trace-step-title", text: li.dataset.stageTitle }),
      el("span", { class: "trace-step-status", text: li.dataset.stageStatus }));
  });
  const back = el("button", { class: "btn ghost small", text: "Previous", onclick: () => select(selected - 1) });
  const next = el("button", { class: "btn small", text: "Next stage", onclick: () => select(selected + 1) });
  const status = el("span", { class: "trace-position", role: "status" });
  const select = (index, scroll = true) => {
    selected = Math.max(0, Math.min(items.length - 1, index));
    items.forEach((li, i) => { li.hidden = i !== selected; });
    buttons.forEach((btn, i) => { btn.classList.toggle("on", i === selected); btn.setAttribute("aria-pressed", String(i === selected)); });
    back.disabled = selected === 0; next.disabled = selected === items.length - 1;
    status.textContent = `Stage ${selected + 1} of ${items.length}`;
    // Keep the selected trace node visible when this strip scrolls locally on a narrow screen.
    if (scroll) buttons[selected].scrollIntoView({ block: "nearest", inline: "nearest" });
  };
  select(0, false);
  return el("div", { class: "trace-walkthrough" },
    el("nav", { class: "trace-nav", "aria-label": "Answer pipeline stages" }, buttons),
    el("ol", { class: "flow trace-content", "aria-label": "Selected pipeline stage" }, items),
    el("div", { class: "trace-footer" }, status, el("div", { class: "stage-actions" }, back, next)));
}


function highlightWord(text, word) {
  const i = word ? text.toLowerCase().indexOf(word.toLowerCase()) : -1;
  return i < 0 ? [text] : [text.slice(0, i), el("mark", { text: text.slice(i, i + word.length) }), text.slice(i + word.length)];
}

function routeStage(r) {
  const t = r.trace.route;
  if (t.how === "off") return stage("Route", "off", "off", el("p", { text: "This configuration has no router. The question goes straight to a single search pool." }), explain("route"));
  const LABEL = { rule: "by rule", model: "model chose", fallback: "model fallback", default: "no rule matched" };
  const how = t.how === "rule" ? `Chosen by a rule: ${t.rule}.`
    : t.how === "fallback" ? `${t.rule}. The model replied “${t.llm_reply}”.`
    : t.how === "model" ? `Chosen by the model: ${t.rule}.${t.lookup ? ` Lookup: ${t.lookup}.` : ""}`
    : t.rule + ".";
  return stage("Route", LABEL[t.how] || t.how, "ok",
    el("p", { class: "qline" }, ...highlightWord(r.question, t.matched[0] || ""), "  →  ", badge(t.value, "kind")),
    el("p", { class: "note", text: how }), explain("route"));
}

function retrieveStage(r) {
  const t = r.trace.retrieve;
  if (!t) return null;
  const calls = t.calls.map((c) => el("div", { class: "call" },
    el("div", { class: "note" }, `Searched ${c.sets.map((s) => SET_NAME[s] || s).join(" + ")}, top ${c.top}, `, c.vectors ? "keyword and vector search combined" : "keyword search only",
      c.boost ? [" · ", badge(`rationale ×${c.boost.rationale}`, "kind", "This question is about intent, so rationale text is weighted up")] : null),
    el("div", { class: "scroll", tabindex: 0, role: "region", "aria-label": "Retrieval results" }, el("table", {}, el("tr", {}, ["#", "Result", "Keyword", "Vector", "Score"].map((h) => el("th", { text: h }))),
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
  return stage("Answer", abstained ? "no rationale found" : "generated", "plain",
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
  const readout = el("strong"), summary = el("p"), rows = el("div", { class: "scroll", tabindex: 0, role: "region", "aria-label": "Citation verification results" });
  const claimRows = r.claims.map((c) => {
    const marker = el("b");
    const bar = el("i", { style: `width:${(c.entailment || 0) * 100}%` });
    const verdict = el("span");
    const score = c.entailment === null ? el("span", { class: "note", text: "not checked: bad citation" })
      : el("div", {}, c.entailment.toFixed(2), el("div", { class: "rbar" }, bar, marker));
    const row = el("tr", {}, el("td", {}, inline(c.text, known), c.evidence ? el("details", {}, el("summary", { text: "Closest passage in the cited source" }), el("p", { class: "note", text: c.evidence_source }), el("blockquote", { text: c.evidence })) : null),
      el("td", {}, c.citations.map((i) => chip(i, { known: known.has(i) }))), el("td", {}, score), el("td", {}, verdict));
    return { c, row, marker, bar, verdict };
  });
  rows.append(el("table", {}, el("tr", {}, ["Sentence", "Cites", "Entailment", "Verdict"].map((h) => el("th", { scope: "col", text: h }))), claimRows.map(({ row }) => row)));
  summary.setAttribute("role", "status");
  const draw = () => {
    const t = Number(slider.value);
    readout.textContent = t.toFixed(2);
    let kept = 0;
    for (const { c, marker, bar, verdict } of claimRows) {
      const ok = c.in_context && c.entailment !== null && c.entailment >= t;
      if (ok) kept++;
      marker.style.left = `${t * 100}%`;
      bar.className = ok ? "ok" : "bad";
      verdict.className = "badge " + (ok ? "ok" : "bad");
      verdict.textContent = ok ? "kept" : c.in_context ? "removed" : "bad citation";
    }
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
    el("p", { class: "note", text: `${p.model} rewrote ${plural(p.sentences.length, "sentence")} from the response. It can't see the sources, it is told not to add anything, and it may only explain ${p.terms.length ? p.terms.join(", ") : "no terms"} using the glossary.` }),
    el("details", {}, el("summary", { text: "The sentences it was given" }), p.sentences.map((s) => el("p", { text: s }))),
    p.novel.length ? el("div", { class: "warn" }, el("div", { class: "wplain", text: `A guard found words in the rewrite that the answer doesn't contain: ${p.novel.join(", ")}.` }))
      : el("p", { class: "note", text: "A guard found no number, acronym or name in the rewrite that isn't in the answer." }));
}

function outcomeStage(r) {
  const removed = r.text.match(/\((\d+) unsupported sentences? removed\.\)/);
  return stage("Outcome", r.outcome, "plain",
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
  return el("div", { class: "card answer-card" }, heading ? el("div", { class: "cardtitle" }, el("strong", { text: heading }), note ? el("span", { class: "note", text: "  " + note }) : null) : null,
    el("div", {}, outcomeBadge(r), " ", badge("route: " + r.route, "plain")),
    answerBody(r, terms), warningList(r.warnings));
}

// ---- the page --------------------------------------------------------------------------------------------
let page = null;

function build(meta) {
  const q = el("textarea", { id: "q", maxlength: 2000, required: true, placeholder: "Why was the Atomikos transaction extension removed?", "aria-label": "Question" });
  const cfg = el("select", { id: "ask-config", "aria-label": "Configuration" }, meta.configs.map((c) => el("option", { value: c.name, text: `${c.name}: ${c.note}` })));
  cfg.value = "B4";
  const sample = el("select", { id: "ask-sample", "aria-label": "Test questions" }, el("option", { value: "", text: "Choose a test question…" }),
    meta.samples.map((s) => el("option", { value: s.question, text: `${s.id} · ${s.type.replace(/_/g, " ")} · ${s.question}` })));
  sample.addEventListener("change", () => { if (sample.value) q.value = sample.value; });
  const result = el("div", { class: "ask-results" });
  const ask = el("button", { class: "btn", text: "Ask" }), compare = el("button", { class: "btn ghost", text: "Compare B0–B4" });
  const busy = (on) => {
    ask.disabled = on; compare.disabled = on;
    q.disabled = on; cfg.disabled = on; sample.disabled = on;
    result.setAttribute("aria-busy", String(on));
  };
  const requestHeading = (question, configuration) => el("div", { class: "result-context" },
    el("h2", { text: question }), el("p", { class: "note", text: configuration }));
  const validate = () => {
    if (q.value.trim() && q.value.trim().length <= 2000) { q.removeAttribute("aria-invalid"); return true; }
    q.setAttribute("aria-invalid", "true");
    result.replaceChildren(errorBox(q.value.trim() ? "Use at most 2,000 characters." : "Enter a question or choose an evaluation example."));
    q.focus(); return false;
  };
  q.addEventListener("input", () => q.removeAttribute("aria-invalid"));

  ask.addEventListener("click", async () => {
    if (!validate()) return;
    const question = q.value.trim();
    busy(true);
    announce("Answer request started.");
    result.replaceChildren(spinner("Retrieving, answering and checking citations. The first question takes longer while the models load."));
    try {
      const configuration = cfg.value;
      const r = await api("/api/ask", { question, config: configuration, plain: true });
      result.replaceChildren(requestHeading(question, configuration),
        el("div", { class: "answer-workspace" },
          el("section", { class: "answer-column", "aria-label": "Cited answer" }, resultCard(r, "Cited answer", null, { terms: true })),
          r.plain ? plainBox(r.plain) : null,
          el("section", { class: "trace-panel", "aria-label": "How this answer was made" }, el("h3", { text: "Answer pipeline trace" }), stageList(r))));
      if (result.isConnected) announce("Answer and pipeline trace loaded.");
    } catch (e) { result.replaceChildren(requestHeading(question, cfg.value), errorBox(e.message, () => ask.click())); }
    finally { busy(false); }
  });
  compare.addEventListener("click", async () => {
    if (!validate()) return;
    const question = q.value.trim();
    busy(true);
    announce("Configuration comparison started.");
    const grid = el("div", { class: "grid" });
    result.replaceChildren(requestHeading(question, "B0 to B4 comparison"), el("p", { class: "note", text: "The same question through each configuration. Open “Show the steps” on any card. Comparison skips the plain-words summary." }), grid);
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
    if (result.isConnected) announce("Configuration comparison complete.");
  });
  q.addEventListener("keydown", (event) => { if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !ask.disabled) { event.preventDefault(); ask.click(); } });
  return el("div", {},
    el("div", { class: "query-flow", "aria-label": "Online question-answering workflow" },
      el("div", { class: "query-source" }, el("a", { href: "#/decisions", text: "Prepared repository evidence" }), el("span", { text: "Search index, decision graph, change signals" })),
      el("div", { class: "query-route" }, el("strong", { text: "Route the question" }), el("span", { text: "Choose a search strategy, where enabled" })),
      el("div", { class: "query-route" }, el("strong", { text: "Resolve from evidence" }), el("span", { text: "Direct graph lookup, or retrieval, generation and optional screening" })),
      el("div", { class: "query-result" }, el("strong", { text: "Return an outcome" }), el("span", { text: "Cited answer or abstention" }))),
    el("div", { class: "card ask-composer" },
      el("div", { class: "ask-layout" },
        el("div", { class: "ask-prompt" }, el("label", { for: "q", text: "Question" }), q),
        el("div", { class: "ask-options" }, el("label", { for: "ask-config", text: "Configuration" }), cfg,
          el("div", { class: "samples" }, el("label", { for: "ask-sample", text: "Or pick an evaluation example" }), sample))),
      el("div", { class: "ask-actions" }, ask, compare)),
    result, explain("configs", "What are B0 to B4?"),
    el("nav", { class: "walkthrough-footer", "aria-label": "Continue walkthrough" }, el("a", { class: "btn ghost", href: "#/decisions", text: "Back to decisions" }),
      el("a", { href: "#/evaluation", class: "btn", text: "Next: Evaluation" })));
}

export function renderAsk(root, meta) {
  page = page || build(meta);
  root.replaceChildren(page);
}
