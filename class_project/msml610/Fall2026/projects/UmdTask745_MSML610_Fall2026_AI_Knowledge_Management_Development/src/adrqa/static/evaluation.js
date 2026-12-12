// The Evaluation view: the findings, then every question with each configuration's answer side by side.
import { el, api, spinner, errorBox, badge, chip, plural } from "./dom.js";
import { renderMarkdown } from "./md.js";
import { inline, warningList } from "./ask.js";
import { explain } from "./glossary.js";

const CONFIGS = ["B0", "B1", "B2", "B3", "B4"];
const gradeBadge = (g) => (g === null || g === undefined ? badge("–", "plain", "not graded") : badge(String(g), g === 2 ? "ok" : g === 1 ? "warn" : "bad", "Draft grade, 0 = wrong, 1 = partial, 2 = correct"));

function detail(q) {
  const known = (r) => new Set(r.sources_checked);
  const cards = CONFIGS.filter((c) => q.results[c]).map((c) => {
    const r = q.results[c];
    return el("div", { class: "card" }, el("div", { class: "cardtitle" }, el("strong", { text: c }), " ", r.outcome === "abstained" ? badge("abstained", "bad") : badge("answered", "ok"), " ", gradeBadge(r.grade), " ", badge("route: " + r.route, "plain")),
      r.outcome === "abstained" ? el("div", { class: "answer", text: "No recorded rationale found." }) : r.route === "graph" ? el("div", { class: "answer" }, r.text.split("\n")[0], r.sources_checked.map((s) => el("div", {}, chip(s))))
        : el("div", { class: "answer" }, inline(r.text, known(r))), warningList(r.warnings));
  });
  return el("div", {}, el("div", { class: "card" }, el("h3", { text: `${q.id} · ${q.type.replace(/_/g, " ")}` }), el("p", { class: "qline", text: q.question }),
    el("p", {}, el("strong", { text: "What a good answer says: " }), q.reference_answer),
    q.must_include.length ? el("div", {}, el("strong", { text: "Must include: " }), q.must_include.map((m) => badge(m, "ok"))) : null,
    q.must_not.length ? el("div", {}, el("strong", { text: "Must not: " }), q.must_not.map((m) => badge(m, "bad"))) : null,
    q.gold_sources.length ? el("div", {}, el("strong", { text: "Gold sources: " }), q.gold_sources.map((s) => chip(s))) : el("div", { class: "note", text: "No source holds the answer, so the right response is to abstain." })),
    el("div", { class: "grid" }, cards));
}

export async function renderEvaluation(root) {
  root.replaceChildren(spinner("Loading the evaluation…"));
  let ev, qs;
  try { [ev, qs] = await Promise.all([api("/api/eval"), api("/api/eval/questions")]); } catch (e) { root.replaceChildren(errorBox(e.message)); return; }
  if (!ev.ready) { root.replaceChildren(el("div", { class: "card" }, el("p", { text: "The evaluation hasn't been run yet. Run `python -m adrqa eval`." }))); return; }

  const findings = el("div", { class: "card md" }, renderMarkdown(ev.notes), renderMarkdown(ev.markdown));
  const out = el("div");
  const table = el("div", { class: "scroll" }, el("table", { class: "qtable" }, el("tr", {}, el("th", { text: "Question" }), el("th", { text: "Type" }), CONFIGS.map((c) => el("th", { text: c }))),
    qs.questions.map((q) => {
      const row = el("tr", { class: "qrow", tabindex: 0, onclick: () => { document.querySelectorAll(".qrow").forEach((x) => x.classList.toggle("on", x === row)); out.replaceChildren(detail(q)); out.scrollIntoView({ behavior: "smooth", block: "start" }); } },
        el("td", {}, el("strong", { text: q.id }), el("div", { class: "note", text: q.question })), el("td", { class: "note", text: q.type.replace(/_/g, " ") }),
        CONFIGS.map((c) => { const r = q.results[c]; return el("td", {}, r ? [gradeBadge(r.grade), r.outcome === "abstained" ? el("span", { class: "note", text: " abstain" }) : null] : "–"); }));
      row.addEventListener("keydown", (ev2) => { if (ev2.key === "Enter") row.click(); });
      return row;
    })));
  const questions = el("div", {}, el("p", { class: "lead", text: "Every test question through each configuration. Pick a row to read the answers side by side. Grades are drafts, and nobody but their author has reviewed them yet." }), el("div", { class: "card" }, table), out, explain("configs", "What are B0 to B4?"));

  const tabs = [["Question by question", questions], ["Findings and tables", findings]];
  const body = el("div");
  const bar = el("div", { class: "subtabs", role: "tablist" }, tabs.map(([label, node], i) => el("button", {
    role: "tab", class: "step" + (i === 0 ? " on" : ""), text: label,
    onclick: (e) => { bar.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b === e.target)); body.replaceChildren(node); }})));
  body.replaceChildren(tabs[0][1]);
  root.replaceChildren(el("p", { class: "note", text: `${plural(qs.questions.length, "question")} · five configurations · single annotator` }), bar, body);
}
