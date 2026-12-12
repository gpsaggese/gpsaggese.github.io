// The Decisions view: pick one record, then step through what each pipeline step did with it.
import { el, svg, api, short, plural, num, pct, truncate, spinner, errorBox, badge, callout, goto, recordLink, chip } from "./dom.js";
import { renderRecordText, flash } from "./textview.js";
import { renderGraph } from "./graph.js";
import { explain } from "./glossary.js";

const STEPS = [["parse", "1 · Parse"], ["link", "2 · Link to code"], ["graph", "3 · Graph"], ["staleness", "4 · Staleness"], ["index", "5 · Index"]];
const INTROS = {
  parse: "The parser reads the Markdown and splits it at its headings into the three sections these records use. Colours show which section each line belongs to.",
  link: "The linker looks up every class, module and path the record names in the real code, at the pinned commit. Highlighted names are what it found.",
  graph: "Decisions and files form a graph. This is the neighbourhood of the selected decision: the decisions related to it, and the code it governs.",
  staleness: "How much has the code this decision governs changed since the decision was written? This step turns that into a score.",
  index: "To answer questions, the record is cut into pieces and indexed for search. These are the pieces, and you can try the search.",
};
const FIELD = { decision: "Decision", rationale: "Rationale", approach: "Approach" };
const SIGNAL = { explicit_class: "class", explicit_module: "module", explicit_path: "path", explicit_file: "file", adr_commit: "commit" };
const cache = new Map();
let renderToken = 0;

const stat = (value, label) => el("div", { class: "stat" }, el("div", { class: "num", text: value }), el("div", { class: "lbl", text: label }));
const swatch = (field, label) => el("span", { class: "legend-item" }, el("i", { class: `sw f-${field}` }), label);
const days = (a, b) => Math.round((new Date(b) - new Date(a)) / 86400000);

async function getExplanation(id) {
  if (!cache.has(id)) cache.set(id, await api("/api/record?id=" + encodeURIComponent(id)));
  return cache.get(id);
}

export async function renderDecisions(root, { id, step }) {
  const token = ++renderToken;
  root.replaceChildren(spinner("Loading decisions…"));
  let records;
  try { records = await api("/api/records"); } catch (e) { root.replaceChildren(errorBox(e.message)); return; }
  const titles = new Map(records.map((r) => [r.id, r.title]));
  const current = records.find((r) => r.id === id) || records.find((r) => r.id.includes("per-participant")) || records[0];
  const stepKey = STEPS.some((s) => s[0] === step) ? step : "parse";
  if (current.id !== id) history.replaceState(null, "", `#/decisions/${current.id}/${stepKey}`);

  const list = el("nav", { class: "reclist", "aria-label": "Decisions" }, records.map((r) => el("button", {
    class: "recitem" + (r.id === current.id ? " on" : ""), "aria-current": r.id === current.id ? "true" : null,
    onclick: () => goto(`#/decisions/${r.id}/${stepKey}`)},
    el("span", { class: "rt", text: r.title }),
    el("span", { class: "rm" }, r.date, " ", r.stale === null ? badge("no linked code", "plain") : badge("staleness " + r.stale.toFixed(1), r.stale >= 15 ? "warn" : "ok"),
      " ", el("span", { class: "muted", text: plural(r.n_linked_files, "file") })))));
  const picker = el("select", { class: "recpick", "aria-label": "Choose a decision", onchange: (ev) => goto(`#/decisions/${ev.target.value}/${stepKey}`) },
    records.map((r) => el("option", { value: r.id, text: `${r.date} · ${r.title}`, selected: r.id === current.id })));
  const stepper = el("div", { class: "stepper", role: "tablist" }, STEPS.map(([key, label]) => el("button", {
    role: "tab", class: "step" + (key === stepKey ? " on" : ""), "aria-selected": String(key === stepKey), text: label,
    onclick: () => goto(`#/decisions/${current.id}/${key}`)})));
  const content = el("div", { class: "stepbody" }, spinner("Loading this decision…"));
  root.replaceChildren(el("div", { class: "decisions" },
    el("aside", { class: "side" }, el("h2", { text: "Decisions" }), el("p", { class: "note", text: "Pick one to see what each pipeline step did with it." }), picker, list),
    el("section", { class: "main" },
      el("div", { class: "rechead" }, el("h2", { text: current.title }), el("div", { class: "note", text: `${current.id} · written ${current.date}` })),
      stepper, content)));

  try {
    const e = await getExplanation(current.id);
    if (token !== renderToken) return;
    const steps = { parse: parseStep, link: linkStep, graph: graphStep, staleness: stalenessStep, index: indexStep };
    content.replaceChildren(el("p", { class: "lead", text: INTROS[stepKey] }), steps[stepKey](e, { titles }));
  } catch (err) {
    if (token === renderToken) content.replaceChildren(errorBox(err.message));
  }
}

// ---- 1 · parse -------------------------------------------------------------------------------------------
function parseStep(e, { titles }) {
  const P = e.parse;
  const view = renderRecordText({ lines: P.lines, sections: P.sections, marks: e.link.marks.filter((m) => m.kind === "reference") },
    { onMark: (m) => goto(`#/decisions/${m.token}/parse`) });
  const left = el("div", { class: "card" }, el("h3", { text: "The record, as written" }),
    el("div", { class: "legend" }, swatch("title", "Title"), swatch("decision", "Decision"), swatch("rationale", "Rationale"), swatch("approach", "Approach"), swatch("other", "Other")), view.root);

  const sections = P.sections.filter((s) => s.level === 2 && s.field);
  const cards = ["decision", "rationale", "approach"].map((name) => {
    const s = sections.find((x) => x.field === name);
    if (!s) return el("div", { class: `fcard f-${name} missing` }, el("strong", { text: FIELD[name] }), " was not found in this record.");
    const body = P.lines.slice(s.start + 1, s.end).filter((l) => l.trim() && !/^#{1,6} /.test(l) && !l.startsWith("```")).join(" ");
    const subs = P.sections.filter((x) => x.level === 3 && x.start > s.start && x.end <= s.end);
    return el("button", { class: `fcard f-${name}`, title: "Show this section in the record", onclick: () => flash(view.lineEls[s.start]) },
      el("div", { class: "fhead" }, el("strong", { text: FIELD[name] }), el("span", { class: "muted", text: `${num(P.fields[name])} characters · lines ${s.start + 1}–${s.end}` })),
      el("p", { text: truncate(body, 210) }),
      subs.length ? el("div", { class: "note", text: `${plural(subs.length, "sub-section")}: ${truncate(subs.map((x) => x.name).join(", "), 120)}` }) : null);
  });
  const facts = el("table", { class: "facts" },
    el("tr", {}, el("th", { text: "Title" }), el("td", { text: P.title })),
    el("tr", {}, el("th", { text: "Date" }), el("td", {}, P.date, el("span", { class: "note", text: "  taken from the folder name" }))),
    el("tr", {}, el("th", { text: "Status" }), el("td", {}, P.status ? badge(P.status, "ok") : badge("none", "plain"),
      el("span", { class: "note", text: P.status ? "" : "  these records have no status line, so it stays empty rather than guessed" }))),
    el("tr", {}, el("th", { text: "Missing sections" }), el("td", { text: P.missing_fields.length ? P.missing_fields.join(", ") : "none: all three found" })));
  const links = el("div", { class: "card" }, el("h3", { text: "Links to other decisions" }),
    P.references.length ? el("div", {}, P.references.map((r) => el("div", {}, recordLink(r.id, r.title)))) : el("p", { class: "note", text: "This record doesn't link to another decision." }),
    P.supersedes.map((s) => el("div", { class: "supersede" },
      badge(s.scope === "partial" ? "partly replaces" : "replaces", "warn"), " ", recordLink(s.id, s.title),
      s.statement ? el("blockquote", { text: `“${s.statement}”` }) : null,
      el("p", { class: "note", text: s.scope === "partial" ? "Only this sentence is overruled. The older record still stands for everything else, so both stay searchable." : "The whole older record is replaced." }))));
  const right = el("div", {}, el("div", { class: "card" }, el("h3", { text: "What the parser extracted" }), facts, cards), links);
  return el("div", {}, el("div", { class: "two" }, left, right), explain("parse"));
}

// ---- 2 · link to code ------------------------------------------------------------------------------------
function linkStep(e, { titles }) {
  const L = e.link;
  const rows = new Map();
  const highlight = (token) => view.markEls.forEach((m) => m.classList.toggle("hl", m.dataset.token === token && !m.classList.contains("hl")));
  const view = renderRecordText({ lines: e.parse.lines, sections: e.parse.sections, marks: L.marks }, {
    onMark: (m) => { const row = rows.get(m.token); if (row) { flash(row); } highlight(m.token); }});

  const linked = L.tokens.filter((t) => t.status === "linked"), dead = L.tokens.filter((t) => t.status === "dead"), external = L.tokens.filter((t) => t.status === "external");
  const mod = new Set(L.files.map((f) => f.module));
  const strip = el("div", { class: "stats" },
    stat(linked.length, "names matched code"), stat(L.files.length, "files linked"), stat(mod.size, mod.size === 1 ? "module" : "modules"),
    stat(L.gold ? pct(L.gold.precision) : "–", "precision (draft labels)"), stat(L.gold ? pct(L.gold.recall) : "–", "recall (draft labels)"));

  const tokenRow = (t) => {
    const files = el("div", { class: "tfiles", hidden: true }, t.files.map((f) => el("div", {}, chip(f, { find: t.kind === "class" ? t.token : "" }), el("span", { class: "muted", text: "  " + module_(f) }))));
    const toggle = t.n_files ? el("button", { class: "btn small ghost", text: `→ ${plural(t.n_files, "file")} ▾`, onclick: (ev) => { ev.stopPropagation(); files.hidden = !files.hidden; } }) : null;
    const note = t.status === "dead"
      ? el("span", { class: "note", text: t.last_seen ? `existed, last touched ${t.last_seen.date} (${t.last_seen.commit}), gone now` : "existed once, gone now" })
      : t.status === "external" ? el("span", { class: "note", text: "not in this repository's code" }) : null;
    const row = el("div", { class: `trow s-${t.status}`, onclick: () => highlight(t.token) },
      el("div", { class: "thead" }, el("code", { text: t.token }), badge(t.kind, "kind"), el("span", { class: "muted", text: `×${t.count}` }), toggle, note,
        t.stays ? badge("⚠ the sentence says it stays unchanged", "warn", "The linker can't read this, and links the code anyway") : null),
      files);
    rows.set(t.token, row);
    return row;
  };
  const names = el("div", { class: "card" }, el("h3", { text: "Names in the record" }),
    el("div", { class: "legend" }, el("span", { class: "legend-item" }, el("i", { class: "sw s-linked" }), "matched code"),
      el("span", { class: "legend-item" }, el("i", { class: "sw s-dead" }), "gone from the code"), el("span", { class: "legend-item" }, el("i", { class: "sw s-external" }), "not in this repo"),
      el("span", { class: "legend-item" }, el("i", { class: "sw stays" }), "sentence says unchanged")),
    linked.length ? linked.map(tokenRow) : el("p", { class: "note", text: "No name in this record matches code that exists now." }),
    dead.length ? [el("h4", { text: "Names that existed but are gone" }), dead.map(tokenRow), explain("dead", "Why does this matter?")] : null,
    external.length ? [el("h4", { text: "Names that are not in this repository" }), external.map(tokenRow)] : null);

  const byModule = new Map();
  L.files.forEach((f) => (byModule.get(f.module) || byModule.set(f.module, []).get(f.module)).push(f));
  const fileCard = el("div", { class: "card" }, el("h3", { text: `Linked files by module (${L.files.length})` }),
    L.files.length ? [...byModule].map(([m, fs], i) => el("details", { class: "mod", open: i < 2 }, el("summary", {}, el("code", { text: m }), el("span", { class: "muted", text: `  ${plural(fs.length, "file")}` })),
      fs.map((f) => el("div", { class: "frow" }, chip(f.file, { find: f.evidence.find((x) => /^[A-Z]/.test(x)) || "" }),
        f.signals.map((s) => badge(SIGNAL[s] || s, "kind")),
        el("span", { class: "muted", text: "via " }), f.evidence.map((x) => el("code", { class: "ev", text: x })),
        f.in_gold === true ? badge("in the labels", "ok") : f.in_gold === false ? badge("not in the labels", "warn", "The draft labels say this decision doesn't govern this file") : null,
        f.shared_config ? badge("shared build file", "plain") : null,
        f.also_governed_by.length ? el("span", {}, el("span", { class: "muted", text: " also governed by " }), f.also_governed_by.map((r) => recordLink(r, truncate(titles.get(r) || r, 28)))) : null))))
      : el("p", { class: "note", text: "None. Every name this record mentions is gone from the code, so there's nothing to link." }));

  const g = L.gold;
  const accuracy = g ? el("div", { class: "card" }, el("h3", { text: "How accurate is this?" }),
    el("p", {}, `Of ${plural(g.n_linked, "linked file")}, ${plural(g.n_linked - g.false_positives.length, "file")} are in the draft labels (precision ${pct(g.precision)}). `,
      `Of the ${plural(g.n_gold, "labelled file")}, ${g.n_gold - g.misses.length} were found (recall ${pct(g.recall)}).`),
    g.false_positives.length ? el("details", {}, el("summary", { text: `Linked, but not in the labels (${g.false_positives.length})` }), g.false_positives.map((f) => el("div", {}, chip(f)))) : null,
    g.misses.length ? el("details", {}, el("summary", { text: `In the labels, but not linked (${g.misses.length})` }), g.misses.map((f) => el("div", {}, chip(f)))) : null,
    explain("accuracy")) : null;

  const A = L.adr_commit;
  const commit = el("div", { class: "card" }, el("h3", { text: "The commit that added this record" }),
    el("p", {}, `Commit ${A.commit} on ${A.date} changed ${plural(A.files.length, "file")}`,
      A.code_files ? `, ${A.code_files} of them code, and ${A.code_files_still_present} of those still exist.` : ", none of them code."),
    A.files.map((f) => el("div", { class: "frow" }, el("code", { text: f.file }), badge(f.is_code ? "code" : "documentation", f.is_code ? "kind" : "plain"), f.is_code ? badge(f.exists_now ? "still exists" : "deleted since", f.exists_now ? "ok" : "bad") : null)),
    el("p", { class: "note", text: A.code_files_still_present ? "" : "So this second signal adds no links here." }), explain("adrcommit", "Why look at this commit?"));

  return el("div", {}, strip, el("div", { class: "two" }, el("div", { class: "card" }, el("h3", { text: "The record, with matched names highlighted" }), view.root), el("div", {}, names, fileCard)),
    el("div", { class: "two" }, accuracy, commit), explain("link"));
}
const module_ = (f) => f.split("/src/")[0].split("/").slice(-2).join("/");

// ---- 3 · graph -------------------------------------------------------------------------------------------
function graphStep(e, { titles }) {
  const L = e.link;
  const shared = {};
  for (const f of L.files) for (const other of f.also_governed_by) {
    shared[other] = shared[other] || {};
    shared[other][f.module] = (shared[other][f.module] || 0) + 1;
  }
  const related = e.graph.related.map((r) => ({ ...r, shared: shared[r.id] || {} }));
  const detail = el("div", { class: "card" }, el("p", { class: "note", text: "Click a decision or a module in the graph to see what connects them." }));
  const show = (...kids) => detail.replaceChildren(...kids);
  const chart = renderGraph({ center: { id: e.id, title: e.parse.title, date: e.parse.date }, related, modules: e.graph.modules }, {
    onRecord: (id, isCenter) => {
      if (isCenter) return show(el("h3", { text: e.parse.title }), el("p", { text: `This decision links to ${plural(L.files.length, "file")} in ${plural(e.graph.modules.length, "module")}.` }));
      const r = related.find((x) => x.id === id);
      show(el("h3", { text: r.title }), el("p", { class: "note", text: r.date }),
        el("div", {}, r.relations.map((x) => badge(x, x.startsWith("shares") ? "kind" : "warn"))),
        r.statement ? el("blockquote", { text: `“${r.statement}”` }) : null,
        el("button", { class: "btn small", text: "Open this decision", onclick: () => goto(`#/decisions/${r.id}/graph`) }));
    },
    onModule: (m) => show(el("h3", { text: m.name }), el("p", { class: "note", text: plural(m.files.length, "file") }),
      m.files.map((f) => { const row = L.files.find((x) => x.file === f); return el("div", { class: "frow" }, chip(f),
        row && row.also_governed_by.length ? el("span", {}, el("span", { class: "muted", text: " also governed by " }), row.also_governed_by.map((r) => recordLink(r, truncate(titles.get(r) || r, 26)))) : null); }))});
  const legend = el("div", { class: "legend" }, el("span", { class: "legend-item" }, el("i", { class: "sw g-center" }), "this decision"), el("span", { class: "legend-item" }, el("i", { class: "sw g-record" }), "related decision"),
    el("span", { class: "legend-item" }, el("i", { class: "sw g-module" }), "code module (file count)"), el("span", { class: "legend-item" }, el("i", { class: "sw g-line" }), "line: this decision governs the module"),
    el("span", { class: "legend-item" }, el("i", { class: "sw g-dash" }), "dashed: the other decision governs files there too"));
  const empty = !L.files.length && !related.length ? el("p", { class: "note", text: "This decision has no links: it names no code that exists now, and no other decision refers to it." }) : null;
  return el("div", {}, el("div", { class: "card" }, legend, empty, chart), detail, explain("graph"));
}

// ---- 4 · staleness ---------------------------------------------------------------------------------------
function stalenessStep(e) {
  const S = e.staleness;
  const parts = [];
  if (S.stale === null) {
    parts.push(el("div", { class: "card" }, el("h3", { text: "No staleness score" }),
      el("p", { class: "bignote", text: "This decision has no linked code, so there is nothing to measure." }),
      el("p", {}, "A score of 0.0 would say “the code hasn't changed”. Here there is no code to say that about: every name this record mentions is gone from the repository. For a decision to remove or deprecate something, that is the expected outcome."),
      S.dead.length ? el("div", {}, S.dead.map((d) => el("div", { class: "frow" }, el("code", { text: d.token }), el("span", { class: "muted", text: d.last_seen ? `last touched ${d.last_seen.date} (${d.last_seen.commit})` : "" })))) : null));
  } else {
    const top = Math.max(S.threshold * 1.6, S.stale * 1.15);
    const over = S.stale >= S.threshold;
    parts.push(el("div", { class: "card" },
      el("div", { class: "scorehead" }, el("div", { class: "bigscore" + (over ? " warn" : ""), text: S.stale.toFixed(1) }),
        el("div", {}, el("strong", { text: over ? "Above the warning line" : "Below the warning line" }),
          el("div", { class: "note", text: over ? `Answers that rely on this decision will carry a staleness warning.` : `Answers only warn at ${S.threshold} or more.` }))),
      el("div", { class: "gauge", role: "img", "aria-label": `Score ${S.stale} against warning line ${S.threshold}` }, el("i", { style: `width:${Math.min(100, (S.stale / top) * 100)}%`, class: over ? "bad" : "" }),
        el("b", { style: `left:${(S.threshold / top) * 100}%`, title: "warning line" }), el("span", { style: `left:${(S.threshold / top) * 100}%`, text: `warn at ${S.threshold}` })),
      el("div", { class: "formula" },
        el("div", { class: "fbox" }, el("div", { class: "num", text: S.churn_code }), el("div", { class: "lbl", text: `commits touched its ${plural(S.n_files, "linked file")} since ${S.written}` })),
        el("div", { class: "fop", text: "÷" }),
        el("div", { class: "fbox" }, el("div", { class: "num", text: `1 + ${S.edits_after_first}` }), el("div", { class: "lbl", text: `1, plus the ${plural(S.edits_after_first, "edit")} to the record itself since` })),
        el("div", { class: "fop", text: "=" }), el("div", { class: "fbox out" }, el("div", { class: "num", text: S.stale.toFixed(1) }), el("div", { class: "lbl", text: "staleness" }))),
      el("p", { class: "note", text: `Window: written ${S.written}, pinned commit ${S.pinned} (${days(S.written, S.pinned)} days).` })));
    parts.push(el("div", { class: "card" }, el("h3", { text: "When the code changed" }), timeline(S),
      el("div", { class: "legend" }, el("span", { class: "legend-item" }, el("i", { class: "sw t-written" }), "record written"), el("span", { class: "legend-item" }, el("i", { class: "sw t-edit" }), "record edited"),
        el("span", { class: "legend-item" }, el("i", { class: "sw t-commit" }), "a commit touching linked code (taller = more files)")),
      S.commits.length ? el("details", {}, el("summary", { text: `All ${S.commits.length} commits` }), el("div", { class: "scroll" }, el("table", {}, el("tr", {}, ["Date", "Commit", "What changed", "Files"].map((h) => el("th", { text: h }))),
        S.commits.map((c) => el("tr", {}, el("td", { text: c.date, class: "nowrap" }), el("td", {}, el("code", { text: c.sha })), el("td", { text: c.subject }), el("td", { class: "num", title: c.files.join("\n"), text: c.files.length })))))) : el("p", { class: "note", text: "No commit has touched the linked code since this record was written." })));
    if (S.excluded_shared.length) parts.push(callout(el("strong", { text: "Shared build files are left out. " }),
      S.excluded_shared.map((x) => `${x.file} (${plural(x.commits, "commit")})`).join(", "), ". Nearly every change touches these, so counting them would say nothing about this decision.",
      S.churn_code === 0 ? " Here that is everything: this decision's real code hasn't changed since it was written." : ""));
    if (S.top_files.length) parts.push(el("div", { class: "card" }, el("h3", { text: "Most-changed linked files" }), S.top_files.map((f) => el("div", { class: "frow" }, chip(f.file), el("span", { class: "muted", text: plural(f.commits, "commit") })))));
    if (S.dead.length) parts.push(el("div", { class: "card" }, el("h3", { text: "Names the record mentions that no longer exist" }),
      S.dead.map((d) => el("div", { class: "frow" }, el("code", { text: d.token }), el("span", { class: "muted", text: d.last_seen ? `last touched ${d.last_seen.date} (${d.last_seen.commit})` : "" }))), explain("dead", "Why does this matter?")));
    parts.push(callout(el("strong", { text: "What this score does not mean. " }),
      "It is a ranking, not proof that the decision is out of date. Commits after a decision are often the decision being carried out. Records with more linked files, and older records, collect more commits. The warning line of ",
      String(S.threshold), " is a starting value that nobody has validated yet."));
  }
  const rank = S.rank, max = Math.max(...rank.map((r) => r.stale), 1);
  parts.push(el("div", { class: "card" }, el("h3", { text: "Compared with the other decisions" }),
    rank.map((r) => el("div", { class: "rankrow" + (r.id === e.id ? " me" : "") }, recordLink(r.id, truncate(r.title, 44)),
      el("div", { class: "rbar" }, el("i", { style: `width:${(r.stale / max) * 100}%`, class: r.stale >= S.threshold ? "bad" : "" })), el("span", { class: "num", text: r.stale.toFixed(1) }))),
    el("p", { class: "note", text: "Decisions with no linked code have no score and are not shown." })));
  parts.push(explain("staleness"));
  return el("div", {}, parts);
}

function timeline(S) {
  const W = 1000, H = 210, L = 34, R = 34, base = 150;
  const t0 = new Date(S.written).getTime(), t1 = Math.max(new Date(S.pinned).getTime(), t0 + 30 * 86400000);
  const x = (d) => L + ((new Date(d).getTime() - t0) / (t1 - t0)) * (W - L - R);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "timeline", role: "img", "aria-label": "Timeline of commits to the linked code" });
  root.append(svg("line", { class: "axis", x1: L, x2: W - R, y1: base, y2: base }));
  const spanDays = (t1 - t0) / 86400000, every = spanDays <= 120 ? 1 : spanDays <= 400 ? 3 : 6;
  for (const d = new Date(new Date(t0).getFullYear(), new Date(t0).getMonth() + 1, 1); d.getTime() <= t1; d.setMonth(d.getMonth() + 1)) {
    if (d.getMonth() % every) continue;
    const px = x(d);
    root.append(svg("line", { class: "tick", x1: px, x2: px, y1: base, y2: base + 6 }), svg("text", { class: "tl", x: px, y: base + 22, "text-anchor": "middle", text: d.toLocaleDateString("en-US", { month: "short", year: "2-digit" }) }));
  }
  for (const c of S.commits) {
    const px = x(c.date), h = 12 + 13 * Math.min(c.files.length, 6);
    root.append(svg("line", { class: "t-commit", x1: px, x2: px, y1: base, y2: base - h }, svg("title", { text: `${c.date} ${c.sha}\n${c.subject}\n${plural(c.files.length, "linked file")}` })));
  }
  const diamond = (px, cls, label, dy, anchor) => {
    root.append(svg("path", { class: cls, d: `M ${px} ${base - 9} l 8 9 l -8 9 l -8 -9 z` }), svg("text", { class: "tl", x: px - (anchor === "start" ? 8 : 0), y: base + dy, "text-anchor": anchor, text: label }));
  };
  S.edits.forEach((ed) => diamond(x(ed.date), "t-edit", "edited " + ed.date, 40, "middle"));
  diamond(x(S.written), "t-written", "written " + S.written, 40, "start");
  root.append(svg("text", { class: "tl", x: W - R, y: 20, "text-anchor": "end", text: `pinned commit ${S.pinned}` }));
  return root;
}

// ---- 5 · index -------------------------------------------------------------------------------------------
function indexStep(e) {
  const I = e.index;
  const setLabel = { record_fields: "By section (used by B3, B4)", record_whole: "Whole record, fixed windows (used by B1, B2)" };
  const bySet = (name) => I.chunks.filter((c) => c.set === name);
  const chunkCard = (c) => el("div", { class: "chunk" },
    el("div", { class: "fhead" }, c.set === "record_fields" ? badge(c.field, "kind") : badge(`lines ${c.start_line}–${c.end_line}`, "kind"), el("span", { class: "muted", text: plural(c.tokens, "token") })),
    el("pre", { class: "ctext", text: truncate(c.text, 420) }),
    el("details", {}, el("summary", { text: "The text that is actually indexed" }), el("pre", { class: "ctext", text: c.embedded })));
  const sets = ["record_fields", "record_whole"].map((name) => el("div", { class: "card" }, el("h3", { text: `${setLabel[name]}: ${bySet(name).length} pieces` }), bySet(name).map(chunkCard)));

  const input = el("input", { type: "text", class: "input", placeholder: "Try a search, e.g. why was atomikos removed", "aria-label": "Search query" });
  const which = el("select", { "aria-label": "What to search" }, [["records", "Decision records (by section)"], ["code", "Code"], ["everything", "README, code and whole records"]].map(([v, t]) => el("option", { value: v, text: t })));
  const out = el("div");
  const run = async () => {
    const q = input.value.trim();
    if (!q) return input.focus();
    out.replaceChildren(spinner("Searching…"));
    try {
      const r = await api(`/api/search?q=${encodeURIComponent(q)}&set=${which.value}`);
      const top = Math.max(...r.hits.map((h) => h.score), 1e-9);
      out.replaceChildren(...(r.vectors ? [] : [el("p", { class: "note", text: "Keyword search only: vector search is unavailable." })]),
        el("div", { class: "scroll" }, el("table", {}, el("tr", {}, ["#", "Result", "Keyword rank", "Vector rank", "Combined score"].map((h) => el("th", { text: h }))),
          r.hits.map((h, i) => el("tr", {}, el("td", { class: "num", text: i + 1 }),
            el("td", {}, chip(h.source_id), " ", h.field && h.field !== "whole" ? badge(h.field, "kind") : null, el("div", { class: "note", text: truncate(h.preview.replace(/\s+/g, " "), 130) })),
            el("td", { class: "num", text: h.keyword_rank ?? "–" }), el("td", { class: "num", text: h.vector_rank ?? "–" }),
            el("td", {}, el("div", { class: "rbar" }, el("i", { style: `width:${(h.score / top) * 100}%` })), el("span", { class: "note", text: h.score.toFixed(4) })))))));
    } catch (err) { out.replaceChildren(errorBox(err.message)); }
  };
  input.addEventListener("keydown", (ev) => { if (ev.key === "Enter") run(); });
  const playground = el("div", { class: "card" }, el("h3", { text: "Search playground" }),
    el("p", { class: "note", text: "A new query makes one embedding call to OpenAI (a fraction of a cent). Repeated queries are cached and free." }),
    el("div", { class: "row" }, el("div", { class: "grow" }, input), which, el("button", { class: "btn", text: "Search", onclick: run })), out, explain("search"));
  return el("div", {}, ...sets, playground, explain("chunk"));
}
