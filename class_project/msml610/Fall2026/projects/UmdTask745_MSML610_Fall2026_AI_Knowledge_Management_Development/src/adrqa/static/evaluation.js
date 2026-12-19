// Evaluation: compact grades and visual summaries of the saved evaluation report.
import { el, api, spinner, errorBox, badge, plural, announce, replaceContent } from "./dom.js";
import { renderMarkdown } from "./md.js";
import { evaluationScope, humanFindings, humanGrades } from "./heldout.js";

const CONFIGS = ["B0", "B1", "B2", "B3", "B4"];
const NAMES = { B0: "Code / README RAG", B1: "Plain ADR RAG", B2: "Links + graph lookup", B3: "Decision-aware retrieval", B4: "Citation screening" };
const gradeBadge = (g) => g === null || g === undefined ? badge("–", "plain", "not graded") : badge(String(g), g === 2 ? "ok" : g === 1 ? "warn" : "bad", "Draft grade, 0 = wrong, 1 = partial, 2 = correct");

// Read the generated report rather than duplicating metric values in frontend code.
function section(md, heading) {
  const lines = (md || "").split(/\r?\n/);
  const start = lines.findIndex((line) => line.startsWith("## ") && line.slice(3).toLowerCase().startsWith(heading.toLowerCase()));
  if (start < 0) return "";
  const end = lines.findIndex((line, i) => i > start && line.startsWith("## "));
  return lines.slice(start + 1, end < 0 ? undefined : end).join("\n");
}

function tables(body) {
  const result = [];
  let rows = [];
  const flush = () => {
    if (rows.length > 2) result.push(rows.slice(2).map((r) => Object.fromEntries(rows[0].map((h, i) => [h, r[i]]))));
    rows = [];
  };
  for (const line of body.split(/\r?\n/)) {
    if (line.trim().startsWith("|")) rows.push(line.trim().slice(1, -1).split("|").map((cell) => cell.trim().replace(/\*\*/g, "")));
    else flush();
  }
  flush();
  return result;
}

const number = (value) => value == null || value === "" ? NaN : Number(value);
const percent = (v) => Math.round(v * 100) + "%";
const score = (v) => v.toFixed(2);
const rowBy = (rows, key, value) => rows?.find((row) => row[key] === value);
const metrics = (rows, columns, key) => (rows || []).map((r) => ({ label: r[key], values: columns.map((column) => number(r[column])) }));
const configMetrics = (rows, columns) => metrics(rows, columns, "Config").map((r) => ({ ...r, label: NAMES[r.label] || r.label }));

// Accessible horizontal bar charts: shared zero-based scale, direct labels and exact values.
function barChart(title, groups, series, { max = 1, format = percent, range = null } = {}) {
  const valid = groups.filter((g) => g.values.some(Number.isFinite));
  if (!valid.length) return el("p", { class: "note", text: "No saved metrics available for this chart." });
  return el("figure", { class: "metric-chart " + (series.length === 1 ? "chart-single" : "chart-multiple"), "aria-label": title },
    el("figcaption", { class: "chart-title", text: title }),
    el("div", { class: "chart-scale" }, el("span", { text: "0" }), el("span", { text: range || format(max) })),
    valid.map((group) => el("div", { class: "chart-group" },
      el("div", { class: "chart-label", text: group.label }),
      el("div", { class: "chart-bars" }, group.values.map((value, i) => Number.isFinite(value) ? el("div", { class: "chart-bar-row" },
        series.length > 1 ? el("span", { class: "chart-series", text: series[i] }) : null,
        el("div", { class: "chart-track", style: `--bar-width:${Math.max(0, Math.min(100, 100 * value / max))}%` }, el("i", { class: `chart-fill tone-${i % 3}`, "aria-hidden": "true" })),
        el("strong", { class: "chart-value", text: format(value) })) : null)))));
}
const panel = (title, ...nodes) => el("section", { class: "card finding-section" + (title.startsWith("RQ") ? " research-section" : title === "Main findings" ? " finding-main" : "") }, el("h3", { text: title }), ...nodes);
const caption = (text) => el("p", { class: "chart-caption", text });
const comparison = (label, before, after, key) => ({ label, values: [number(before?.[key]), number(after?.[key])] });
const notesPanel = (title, body, extra) => panel(title, el("div", { class: "finding-notes" }, renderMarkdown(body)), extra);

export function renderFindings(ev) {
  const [extraction = []] = tables(section(ev.markdown, "RQ1"));
  const [linking = []] = tables(section(ev.markdown, "RQ2"));
  const [answers = [], retrieval = []] = tables(section(ev.markdown, "RQ3"));
  const [grounding = []] = tables(section(ev.markdown, "RQ4"));
  const b0 = rowBy(answers, "Config", "B0"), b1 = rowBy(answers, "Config", "B1");
  const b2 = rowBy(answers, "Config", "B2"), b3 = rowBy(answers, "Config", "B3"), b4 = rowBy(answers, "Config", "B4");
  const r1 = rowBy(retrieval, "Config", "B1"), r3 = rowBy(retrieval, "Config", "B3");
  const explicit = rowBy(linking, "Signal", "explicit"), combined = rowBy(linking, "Signal", "combined");
  const hasAnswers = [b0, b1, b2, b3].every(Boolean);
  const main = panel("Main findings from development",
    el("ul", { class: "finding-list" },
      hasAnswers ? el("li", {}, el("strong", { text: "Decision records improve answers. " }), `Mean draft grade increased from ${b0.all} to ${b1.all} out of 2 when ADRs were added to code/README retrieval.`) : null,
      hasAnswers ? el("li", {}, el("strong", { text: "Graph lookup connects questions about code to decisions. " }), `Code-to-decision grade improved from ${b1.code_to_decision} to ${b2.code_to_decision} out of 2 after adding links and lookup.`) : null,
      r1 && r3 ? el("li", {}, el("strong", { text: "Decision-aware retrieval finds more evidence. " }), `Context recall increased from ${percent(number(r1["Context recall"]))} to ${percent(number(r3["Context recall"]))}.`) : null));
  const rq1 = panel("RQ1 · Decision extraction",
    barChart("Field-level F1 (against draft labels)", metrics(extraction, ["F1"], "Field"), ["F1"]),
    caption("Recognized fields matched the draft labels in the 10 same-template records. Status was absent and not scored."));
  const rq2 = panel("RQ2 · Decision-to-code linking",
    barChart("Reference matching versus commit-only linking", [
      rowBy(linking, "Signal", "adr_commit"), explicit, combined
    ].filter(Boolean).map((r) => ({ label: ({ explicit: "Explicit references", adr_commit: "ADR creation commit", combined: "Combined signals" })[r.Signal] || r.Signal, values: ["Precision", "Recall", "F1"].map((key) => number(r[key])) })), ["Precision", "Recall", "F1"]),
    caption(explicit ? `Matching explicit names and paths recovered ${percent(number(explicit.Recall))} of draft-labeled file links, with ${percent(number(explicit.Precision))} precision.` : "No saved linking summary."));
  const rq3 = panel("RQ3 · Answer quality and retrieval",
    el("div", { class: "chart-grid" },
      barChart("Mean answer grade (out of 2)", configMetrics(answers, ["all"]), ["Grade"], { max: 2, format: score }),
      barChart("Evidence quality: plain ADR RAG vs decision-aware", [
        comparison("Retrieval recall@8", r1, r3, "Retrieval recall@8"),
        comparison("Context recall", r1, r3, "Context recall"),
        comparison("Citation precision", r1, r3, "Citation precision"),
        comparison("Citation recall", r1, r3, "Citation recall")
      ], ["Plain ADR RAG", "Decision-aware"])),
    barChart("Code-to-decision questions (grade out of 2)", configMetrics([b1, b2].filter(Boolean), ["code_to_decision"]), ["Grade"], { max: 2, format: score }),
    caption("Decision awareness improved development-set draft grades and evidence recall over plain-document RAG; graph lookup particularly helped file-to-decision questions."));
  const usable = grounding.map((r) => {
    const match = /^(\d+)\/(\d+)$/.exec(r["False abstentions on answerable"] || "");
    return { label: NAMES[r.Config] || r.Config, values: [match ? Number(match[2]) - Number(match[1]) : NaN], total: match ? Number(match[2]) : 0 };
  });
  const total = Math.max(...usable.map((x) => x.total), 1);
  const rq4 = panel("RQ4 · Grounding and abstention",
    barChart("Answerable questions that received an answer", usable, ["Answered"], { max: total, format: (v) => `${v}/${total}` }),
    caption("Adding decision records reduced false abstentions. All configurations also abstained on all 3 labeled unanswerable questions; this does not isolate a verifier benefit."));
  const heldoutRow = tables(section(ev.heldout, "Result"))[0]?.find((r) => Object.values(r)[0] === "Averaged");
  const caveats = notesPanel("Why to be careful", section(ev.notes, "Why to be careful"),
    el("div", { class: "evaluation-caveat" },
      el("p", { text: "Development results use 10 selected records and 16 questions with model-drafted labels and grades, not independent human ground truth. The comparisons are internal baselines, not a published state-of-the-art benchmark." }),
      b3 && b4 ? el("p", { text: `Citation screening scored ${b4.all} versus ${b3.all} without screening in the saved run. The gains do not establish a verifier benefit.` }) : null,
      heldoutRow && !ev.human_evaluation?.ready ? el("p", { text: `Held-out check: plain ADR RAG ${heldoutRow.B1} vs decision-aware retrieval ${heldoutRow.B3} (out of 2; 20 questions; matching human grade files unavailable). The paired sign test was not significant (p = 0.45).` }) : null));
  return el("div", { class: "findings-dashboard" }, main, humanFindings(ev.human_evaluation, barChart, b1, b3),
    el("h2", { class: "findings-heading", text: "Development experiment findings" }), rq1, rq2, rq3, rq4,
    notesPanel("Predictions that were wrong", section(ev.notes, "Predictions that were wrong")), caveats);
}

export async function renderEvaluation(root) {
  root.replaceChildren(spinner("Loading the evaluation."));
  let ev, qs;
  try { [ev, qs] = await Promise.all([api("/api/eval"), api("/api/eval/questions")]); } catch (e) { root.replaceChildren(errorBox(e.message, () => renderEvaluation(root))); return; }
  if (!ev.ready || !qs.ready) { root.replaceChildren(el("div", { class: "card" }, el("p", { text: "The evaluation hasn't been run yet. Run python -m adrqa eval." }))); return; }

  const table = el("div", { class: "scroll", tabindex: 0, role: "region", "aria-label": "Question results by configuration" },
    el("table", { class: "qtable" },
      el("thead", {}, el("tr", {}, el("th", { scope: "col", text: "Question" }), el("th", { scope: "col", text: "Type" }), CONFIGS.map((c) => el("th", { scope: "col", title: NAMES[c], text: c })))),
      el("tbody", {}, qs.questions.map((q) => el("tr", {},
        el("td", {}, el("strong", { text: q.id }), el("div", { class: "note", text: q.question })),
        el("td", { class: "note", text: q.type.replace(/_/g, " ") }),
        CONFIGS.map((c) => { const r = q.results[c]; return el("td", {}, r ? [gradeBadge(r.grade), r.outcome === "abstained" ? el("span", { class: "note", text: " abstain" }) : null] : "–"); }))))));
  const questions = el("div", {}, el("div", { class: "evaluation-overview" },
    el("div", {}, el("h3", { text: "Compare answers by question" }), el("p", { class: "lead", text: `${plural(qs.questions.length, "question")} · five configurations · draft labels` })),
    el("div", { class: "evaluation-legend" }, el("strong", { text: "Development draft grading" }), badge("2 Correct", "ok"), badge("1 Partial", "warn"), badge("0 Wrong", "bad"), badge("Unmarked", "plain"))),
    el("div", { class: "config-key" }, CONFIGS.map((c) => el("span", {}, el("strong", { text: c }), " ", NAMES[c]))),
    el("div", { class: "card" }, table));
  const tabs = [["Findings and charts", renderFindings(ev)], ["Question by question", questions]];
  if (ev.human_evaluation?.ready) tabs.push(["Human grading", humanGrades(ev.human_evaluation)]);
  const body = el("div");
  const bar = el("div", { class: "subtabs", role: "group", "aria-label": "Evaluation view" }, tabs.map(([label, node], i) => el("button", {
    class: "step" + (i === 0 ? " on" : ""), "aria-pressed": String(i === 0), text: label,
    onclick: (e) => { bar.querySelectorAll("button").forEach((b) => { b.classList.toggle("on", b === e.currentTarget); b.setAttribute("aria-pressed", String(b === e.currentTarget)); }); body.replaceChildren(node); announce(label + " loaded."); }})));
  body.replaceChildren(tabs[0][1]);
  replaceContent(root, evaluationScope(ev), bar, body, el("nav", { class: "walkthrough-footer", "aria-label": "Continue walkthrough" },
    el("a", { href: "#/ask", class: "btn ghost", text: "Back: Ask" }),
    el("a", { href: "#/gaps", class: "btn", text: "Next: Documentation gaps" })));
}
