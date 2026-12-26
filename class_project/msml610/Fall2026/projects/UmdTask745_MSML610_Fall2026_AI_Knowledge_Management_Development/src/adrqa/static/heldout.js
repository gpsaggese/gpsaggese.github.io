// Read-only presentation of the saved corpus and hash-verified human evaluation.
import { el, badge } from "./dom.js";

const count = v => Number.isFinite(v) ? v.toLocaleString("en-US") : "—";
const score = v => Number.isFinite(v) ? v.toFixed(2) : "—";
const pct = v => Number.isFinite(v) ? Math.round(v * 100) + "%" : "—";
const caption = text => el("p", { class: "chart-caption", text });
const stat = (value, label, detail) => el("div", { class: "eval-stat" },
  el("strong", { class: "eval-stat-value", text: value }),
  el("div", { class: "eval-stat-label", text: label }),
  detail ? el("div", { class: "note", text: detail }) : null);

export function evaluationScope(ev) {
  const dev = ev.development, human = ev.human_evaluation, corpus = ev.corpus;
  if (!dev && !human?.ready && !corpus) return null;
  return el("section", { class: "evaluation-scope", "aria-label": "Experimental scope" },
    el("div", { class: "eval-stat-grid" },
      dev ? stat(count(dev.adrs), "Development ADRs",
        count(dev.questions) + " questions · " + count(dev.answers) + " draft-graded answers") : null,
      human?.ready ? stat(count(human.questions), "Held-out questions",
        count(human.answers) + " answers · " + human.annotators + " human annotators") : null,
      corpus ? stat(count(corpus.indexed_adrs), "ADRs indexed in final corpus",
        count(corpus.graph_nodes_total) + " graph nodes · " + count(corpus.graph_edges_total) + " edges") : null),
    caption("Architecture development used the original 10 ADRs to limit repository-specific tuning. Twenty additional records were reserved for held-out questions and indexed with the original records. The 30-record corpus is not the denominator of the development metrics; generalization to other repositories remains untested."));
}

export function humanFindings(h, barChart, b1, b3) {
  if (!h?.ready) return [];
  const means = h.means, a = h.agreement;
  const groups = [];
  if (b1 && b3) groups.push({ label: "Development (draft grades)", values: [Number(b1.all), Number(b3.all)] });
  groups.push({ label: "Held-out (human grades)", values: [means.B1.mean, means.B3.mean] });
  const comparison = el("section", { class: "card finding-section" },
    el("h3", { text: "Held-out question answering" }),
    el("div", { class: "eval-stat-grid" },
      stat(score(means.B1.mean), "Plain document search", "Mean grade / 2"),
      stat(score(means.B3.mean), "Decision-aware retrieval", "Mean grade / 2"),
      stat((h.difference >= 0 ? "+" : "") + score(h.difference), "Held-out difference",
        "Paired sign test: p = " + score(h.p_value))),
    barChart("Development versus held-out mean grade (out of 2)", groups,
      ["Plain documents", "Decision aware"], { max: 2, format: score }),
    el("div", { class: "paired-outcomes", "aria-label": "Paired question outcomes" },
      el("div", { class: "chart-title", text: "Paired outcomes across " + h.questions + " questions" }),
      el("div", { class: "outcome-track" }, [
        [h.wins, "Decision-aware wins", "wins"], [h.ties, "Ties", "ties"], [h.losses, "Plain search wins", "losses"]
      ].filter(([n]) => n > 0).map(([n, label, cls]) => el("div", {
        class: "outcome-segment " + cls, style: "flex:" + n, title: n + " " + label, text: String(n)
      }))),
      el("div", { class: "outcome-legend" },
        el("span", { text: h.wins + " decision-aware wins" }),
        el("span", { text: h.ties + " ties" }),
        el("span", { text: h.losses + " plain search wins" }))),
    caption("Both human annotators graded " + h.answers + " answers. The paired difference " + (h.p_value < 0.05 ? "was statistically significant" : "was not statistically significant") + " at the 5% level (p = " + score(h.p_value) + ")."));
  const table = el("table", { class: "agreement-matrix", "aria-label": "Human annotator grade agreement matrix" },
    el("caption", { text: "Exact grades on " + h.answers + " answer outputs" }),
    el("thead", {}, el("tr", {}, el("th", { scope: "col", text: "Annotator 1 ↓ / 2 →" }),
      [0, 1, 2].map(g => el("th", { scope: "col", text: String(g) })))),
    el("tbody", {}, a.matrix.map((row, i) => el("tr", {},
      el("th", { scope: "row", text: String(i) }),
      row.map((value, j) => el("td", { class: i === j ? "agreement-match" : "agreement-other",
        text: String(value), title: i === j ? "Exact agreement" : "Different grades" }))))));
  const agreement = el("section", { class: "card finding-section" },
    el("h3", { text: "Human annotation agreement" }),
    el("div", { class: "eval-stat-grid" },
      stat(count(a.matches) + "/" + count(h.answers), "Exact agreements", pct(a.observed)),
      stat((100 * a.expected).toFixed(2) + "%", "Expected chance agreement"),
      stat(score(a.kappa), "Cohen's kappa", a.kappa == null ? "Undefined" : "Chance-corrected agreement")),
    el("div", { class: "agreement-layout" }, table,
      el("div", { class: "agreement-explanation" },
        el("p", { text: "Two independent human annotators scored shuffled answers: 0 incorrect, 1 partial, 2 correct. Configuration labels were kept separate." }),
        el("p", { text: "Cohen's kappa adjusts for the agreement expected by chance given the distribution of grades." + (a.kappa >= 0.41 && a.kappa <= 0.60 ? " Here, kappa indicates moderate agreement, not perfect reliability or objective answer accuracy." : " Agreement is not the same as objective answer accuracy.") }))),
    caption("Calculated from the archived human grade CSVs and verified against the frozen answer hashes."));
  return [comparison, agreement];
}

export function humanGrades(human) {
  const table = el("table", { class: "human-grades qtable", "aria-label": "Archived human grades by answer" },
    el("thead", {}, el("tr", {}, ["Answer and question", "Configuration", "Annotator 1", "Annotator 2", "Agreement"]
      .map(label => el("th", { scope: "col", text: label })))),
    el("tbody", {}, human.rows.map(r => el("tr", {},
      el("td", {}, el("strong", { text: "Answer " + r.answer_id + " · " + r.question_id }),
        el("div", { class: "note", text: r.question }),
        el("details", { class: "archived-answer" }, el("summary", { text: "Read archived answer" }),
          el("p", { class: "note", text: r.record }), el("div", { class: "archived-answer-text", text: r.answer }))),
      el("td", { text: r.config === "B1" ? "Plain documents" : "Decision aware" }),
      el("td", {}, badge(String(r.grade1), r.grade1 === 2 ? "ok" : r.grade1 === 1 ? "warn" : "bad")),
      el("td", {}, badge(String(r.grade2), r.grade2 === 2 ? "ok" : r.grade2 === 1 ? "warn" : "bad")),
      el("td", {}, badge(r.agreed ? "Agreed" : "Disagreed", r.agreed ? "ok" : "warn"))))));
  return el("div", {}, el("div", { class: "evaluation-overview" },
    el("div", {}, el("h3", { text: "Archived human grades" }),
      el("p", { class: "lead", text: human.answers + " shuffled held-out answers · two human annotators" })),
    el("div", { class: "evaluation-legend" }, badge("2 Correct", "ok"), badge("1 Partial", "warn"), badge("0 Incorrect", "bad"))),
    caption("Configuration labels are revealed here for analysis; they were separate from the blind grading sheet during annotation."),
    el("div", { class: "card" }, el("div", { class: "scroll", tabindex: 0, role: "region", "aria-label": "Archived human grades table" }, table)));
}
