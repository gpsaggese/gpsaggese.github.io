// The Decisions view: pick one record, then step through what each pipeline step did with it.
import { el, svg, api, short, plural, num, truncate, recordTitle, spinner, errorBox, badge, goto, recordLink, chip, latestRequest, announce, scrollToElement, replaceContent } from "./dom.js";
import { renderRecordText, flash } from "./textview.js";
import { renderGraph } from "./graph.js";
import { explain } from "./glossary.js";

const STEPS = [["parse", "Parse"], ["link", "Link to code"], ["graph", "Graph"], ["staleness", "Staleness"], ["index", "Index"]];
const ARTIFACTS = { parse: "Structured decisions", link: "Detected file links", graph: "Record relationships", staleness: "Change signals", index: "Searchable evidence" };
const STAGE_GUIDE = {
  parse: { title: "Read the decision", summary: "Extract the decision, rationale and approach from the original Markdown.", input: "Original Markdown", output: (e) => plural(e.parse.sections.filter((s) => s.level === 2 && s.field).length, "recognized section") },
  link: { title: "Connect records to code", summary: "Match named classes, paths and modules to files at the pinned repository revision.", input: "Parsed decision and repository files", output: () => "Record names and linked modules" },
  graph: { title: "Explore relationships", summary: "Find related decisions and shared implementation evidence. Select a node to inspect its connections.", input: "Detected file links and ADR references", output: (e) => plural(e.graph.related.length, "related decision") + " / " + plural(e.graph.modules.length, "linked module") },
  staleness: { title: "Measure code change", summary: "Compare commits touching the linked code with edits to the decision itself. This is a change-exposure heuristic, not a correctness verdict.", input: "Linked files and Git history", output: (e) => e.staleness.stale === null ? "Not measurable: no linked code" : "Change signal " + e.staleness.stale.toFixed(1) },
  index: { title: "Prepare evidence for retrieval", summary: "Split the record into searchable chunks and try a hybrid search before asking a question.", input: "Decision text and extracted sections", output: (e) => plural(e.index.chunks.length, "indexed chunk") },
};
const FIELD = { decision: "Decision", rationale: "Rationale", approach: "Approach" };
const SIGNAL = { explicit_class: "class", explicit_module: "module", explicit_path: "path", explicit_file: "file", adr_commit: "commit" };
const cache = new Map();
let renderToken = 0;

const swatch = (field, label) => el("span", { class: "legend-item" }, el("i", { class: `sw f-${field}` }), label);
const days = (a, b) => Math.round((new Date(b) - new Date(a)) / 86400000);

async function getExplanation(id) {
  if (!cache.has(id)) cache.set(id, api("/api/record?id=" + encodeURIComponent(id)).catch((err) => { cache.delete(id); throw err; }));
  return cache.get(id);
}

export async function renderDecisions(root, { id, step }, meta = {}, initialRecords) {
  const token = ++renderToken;
  root.replaceChildren(spinner("Loading decisions…"));
  let records;
  try { records = initialRecords ?? await api("/api/records"); } catch (e) { root.replaceChildren(errorBox(e.message)); return; }
  if (token !== renderToken || !root.isConnected) return;
  if (!records.length) { root.replaceChildren(errorBox("No decision records are available. Run python -m adrqa build and reload.")); return; }
  const titles = new Map(records.map((r) => [r.id, r.title]));
  const current = records.find((r) => r.id === id) || records.find((r) => r.id.includes("per-participant")) || records[0];
  const stepKey = STEPS.some((s) => s[0] === step) ? step : "parse";
  const stepIndex = STEPS.findIndex(([key]) => key === stepKey);
  if (current.id !== id) history.replaceState(null, "", `#/decisions/${current.id}/${stepKey}`);

  const threshold = meta.threshold ?? 15;
  // Some records have no H1 at all. Show the folder name and say the title is missing,
  // rather than rendering a blank row or inventing one.
  const label = (r) => recordTitle(r.id, r.title);
  const untitled = (r) => !r.title;
  const list = el("nav", { class: "reclist", "aria-label": "Decisions" }, records.map((r) => el("button", {
    class: "recitem" + (r.id === current.id ? " on" : ""), "aria-current": r.id === current.id ? "true" : null, "data-focus-key": `record-${r.id}`,
    onclick: () => goto(`#/decisions/${r.id}/${stepKey}`)},
    el("span", { class: "rt" + (untitled(r) ? " untitled" : ""), title: untitled(r) ? "This record has no title heading; showing its folder name." : null, text: label(r) }),
    el("span", { class: "rm" },
      el("span", {}, r.date, " · ", plural(r.n_linked_files, "file")),
      r.stale === null
        ? el("span", { class: "muted", title: "No code links were detected for this record, so no change signal can be measured.", text: "no links" })
        : el("span", { class: "num", title: `Change signal ${r.stale.toFixed(1)}; review at ${threshold} or more.`,
            text: r.stale.toFixed(1) + (r.stale >= threshold ? "  review" : "") })))));
  const picker = el("select", { class: "recpick", "aria-label": "Choose a decision", "data-focus-key": "decision-picker", onchange: (ev) => goto(`#/decisions/${ev.target.value}/${stepKey}`) },
    records.map((r) => el("option", { value: r.id, text: `${r.date} · ${label(r)}`, selected: r.id === current.id })));
  const search = el("input", { class: "input record-search", type: "search", placeholder: "Find a decision…", "aria-label": "Filter decision records" });
  const count = el("span", { class: "catalog-count", text: records.length + " records" });
  const empty = el("p", { class: "catalog-empty", hidden: true, text: "No matching decisions." });
  search.addEventListener("input", () => {
    const query = search.value.trim().toLowerCase();
    let visible = 0;
    [...list.children].forEach((button, i) => {
      const r = records[i];
      const match = [r.id, r.title, r.date].join(" ").toLowerCase().includes(query);
      button.hidden = !match;
      if (match) visible++;
    });
    count.textContent = visible + " of " + records.length + " records";
    empty.hidden = visible > 0;
  });
  const node = ([key, label], index) => el("button", {
    class: `step workflow-node workflow-${key}` + (key === stepKey ? " on" : ""), "aria-current": key === stepKey ? "step" : null, "data-focus-key": `step-${key}`,
    onclick: () => { goto(`#/decisions/${current.id}/${key}`); window.scrollTo(0, 0); }},
    el("span", { class: "step-name" }, el("span", { class: "step-number", text: String(index + 1) }), " ", label),
    el("span", { class: "step-caption", text: ARTIFACTS[key] }));
  // These connectors describe dependency flow, not the order of the guided walkthrough:
  // parsed records feed linking AND indexing; linked files feed graph and change analysis.
  const connector = (name, lines) => el("div", { class: `workflow-wire wire-${name}`, "aria-hidden": "true" },
    lines.map(([side, at]) => el("i", { class: `wire-line ${side}`, style: `--at:${at}%` })));
  const stepper = el("section", { class: "workflow", "aria-label": "Evidence preparation and question answering" },
    el("div", { class: "workflow-header" }, el("h3", { text: "From decision to answer" }), el("span", { class: "workflow-hint", text: "Select a stage to inspect its evidence" })),
    el("nav", { class: "stepper workflow-map", "aria-label": "Decision pipeline stages", "aria-describedby": "workflow-dependencies" },
      el("div", { class: "workflow-lane offline-lane", text: "Offline / Prepare evidence" }),
      ...STEPS.map(node),
      el("div", { class: "workflow-lane online-lane", text: "Online / Query" }),
      el("a", { class: "workflow-node workflow-ask", href: "#/ask" }, el("span", { class: "step-name", text: "Ask a question" }), el("span", { class: "step-caption", text: "Cited answer or abstention" })),
      connector("split", [["from", 50], ["to", 100/3], ["to", 250/3]]),
      connector("enrich", [["from", 50], ["to", 25], ["to", 75]]),
      connector("merge", [["from", 100/6], ["from", 50], ["from", 500/6], ["to", 50]])),
    el("p", { class: "workflow-dependencies", id: "workflow-dependencies", text: "Parsed records feed linking and indexing. File links feed the graph and change analysis. Ask uses these artifacts according to the selected configuration." }));
  const content = el("div", { class: "stepbody" }, spinner("Loading this decision…"));
  const catalog = el("details", { class: "record-catalog" },
    el("summary", { text: "Browse all decisions" }),
    el("div", { class: "catalog-head" }, search, count), list, empty);
  const controls = el("div", { class: "record-controls" },
    el("label", { for: "record-select", text: "Choose a decision record" }), picker, catalog);
  picker.id = "record-select";
  const dossier = el("div", { class: "rechead" }, el("div", { class: "record-title" },
    el("h2", { text: label(current) }),
    el("div", { class: "record-meta" },
      el("span", { text: current.date }),
      el("span", { text: plural(current.n_linked_files, "linked file") }),
      current.stale === null ? el("span", { text: "No change score" }) : el("span", { text: "Change signal " + current.stale.toFixed(1) }),
      untitled(current) ? el("span", { text: "Title missing; showing folder name" }) : null)),
    controls);
  root.replaceChildren(el("div", { class: "decisions" }, dossier,
    el("section", { class: "main", "aria-label": "Decision walkthrough" }, stepper, content)));

  try {
    const e = await getExplanation(current.id);
    if (token !== renderToken || !root.isConnected) return;
    const steps = { parse: parseStep, link: linkStep, graph: graphStep, staleness: stalenessStep, index: indexStep };
    const guide = STAGE_GUIDE[stepKey];
    const goStage = (index) => { goto(`#/decisions/${current.id}/${STEPS[index][0]}`); window.scrollTo(0, 0); };
    const previous = () => el("button", { class: "btn ghost", text: "Back: " + STEPS[stepIndex - 1][1], onclick: () => goStage(stepIndex - 1) });
    const next = () => stepIndex === STEPS.length - 1
      ? el("a", { class: "btn", href: "#/ask", text: "Next: Ask a question" })
      : el("button", { class: "btn", text: "Next: " + STEPS[stepIndex + 1][1], onclick: () => goStage(stepIndex + 1) });
    content.replaceChildren(
      el("div", { class: "stage-overview" }, el("div", { class: "stage-copy" },
        el("h3", {}, el("span", { class: "active-stage-number", text: `${stepIndex + 1} / ${STEPS.length}` }), guide.title), el("p", { text: guide.summary })),
        el("dl", { class: "stage-io" },
          el("div", { class: "io-input" }, el("dt", { text: "Input" }), el("dd", { text: guide.input })),
          el("div", { class: "io-output" }, el("dt", { text: "Output" }), el("dd", { text: guide.output(e) }))),
        el("div", { class: "stage-actions" }, stepIndex ? previous() : null, next())),
      steps[stepKey](e, { titles }),
      el("nav", { class: "walkthrough-footer", "aria-label": "Walkthrough continuation" },
        el("span", { text: `Stage ${stepIndex + 1} of ${STEPS.length}` }),
        el("div", { class: "stage-actions" }, stepIndex ? previous() : null, next())));
  } catch (err) {
    if (token === renderToken && root.isConnected) content.replaceChildren(errorBox(err.message, () => renderDecisions(root, { id: current.id, step: stepKey }, meta, records)));
  }
}

// ---- 1 · parse -------------------------------------------------------------------------------------------
function parseStep(e, { titles }) {
  const P = e.parse;
  const view = renderRecordText({ lines: P.lines, sections: P.sections, marks: e.link.marks.filter((m) => m.kind === "reference") },
    { onMark: (m) => goto(`#/decisions/${m.token}/parse`) });
  const left = el("div", { class: "card source-sheet" }, el("h3", { text: "Source record" }),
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
  const right = el("div", { class: "card extract-sheet" }, el("h3", { text: "Extracted evidence" }), facts, cards);
  return el("div", {}, el("div", { class: "two evidence-layout" }, left, right), explain("parse"));
}

// ---- 2 · link to code ------------------------------------------------------------------------------------
function linkStep(e) {
  const L = e.link;
  const rows = new Map();
  let highlightedToken = null;
  const remember = (token, button, row) => {
    if (!rows.has(token)) rows.set(token, []);
    rows.get(token).push({ button, row });
  };
  const highlight = (token, fromRecord = false) => {
    highlightedToken = highlightedToken === token && !fromRecord ? null : token;
    view.markEls.forEach((m) => m.classList.toggle("hl", m.dataset.token === highlightedToken));
    for (const [key, entries] of rows) for (const { button } of entries)
      button.setAttribute("aria-pressed", String(key === highlightedToken));
    if (fromRecord && rows.has(token)) {
      const { row } = rows.get(token)[0];
      const group = row.closest("details");
      if (group) group.open = true;
      flash(row);
    }
    announce(highlightedToken ? `Highlighted ${highlightedToken}.` : "Highlight cleared.");
  };
  const view = renderRecordText({ lines: e.parse.lines, sections: e.parse.sections, marks: L.marks }, {
    onMark: (m) => highlight(m.token, true) });
  const tokenButton = (token, row) => {
    const button = el("button", { type: "button", class: "token-action", "aria-pressed": "false",
      "aria-label": `Highlight ${token} in record`, onclick: () => {
        highlight(token);
        if (highlightedToken) {
          const mark = view.markEls.find((m) => m.dataset.token === token);
          if (mark) flash(mark);
        }
      } }, el("code", { text: token }));
    remember(token, button, row);
    return button;
  };
  const tokens = new Map(L.tokens.map((t) => [t.token, t]));
  const byModule = new Map();
  L.files.forEach((f) => (byModule.get(f.module) || byModule.set(f.module, []).get(f.module)).push(f));
  const groups = [...byModule].map(([module, files], i) => el("details", { class: "mod linked-module", open: i < 2 },
    el("summary", {}, el("code", { text: module })),
    files.map((f) => {
      const row = el("div", { class: "linked-file" });
      // Include the reverse token-to-file mapping as well as explicit file evidence.
      const matched = [...new Set([...f.evidence.filter((x) => tokens.has(x)), ...L.tokens.filter((t) => t.files.includes(f.file)).map((t) => t.token)])];
      row.append(el("div", { class: "linked-file-name" }, chip(f.file, { find: matched.find((x) => tokens.get(x)?.kind === "class") || "" }),
        f.shared_config ? badge("shared build file", "plain") : null),
        el("div", { class: "link-evidence" }, matched.length
          ? [el("span", { class: "note", text: "Mentioned as" }), ...matched.map((token) => tokenButton(token, row))]
          : el("span", { class: "note", text: "Linked by " + f.signals.map((signal) => SIGNAL[signal] || signal).join(", ") })));
      return row;
    })));
  const unmatched = L.tokens.filter((t) => t.status !== "linked" || !rows.has(t.token));
  const unlinked = unmatched.length ? el("div", { class: "unlinked-names" }, el("h4", { text: "Other names in the record" }), unmatched.map((t) => {
    const row = el("div", { class: `trow s-${t.status}` });
    row.append(el("div", { class: "thead" }, tokenButton(t.token, row), badge(t.kind, "kind"),
      el("span", { class: "note", text: t.status === "dead" ? "No longer in the repository" : t.status === "external" ? "External to this repository" : "No file match shown" })));
    return row;
  })) : null;
  const combined = el("section", { class: "card link-matches" }, el("h3", { text: "Record names and linked files by module" }),
    el("p", { class: "note", text: "Select a name to highlight its mention in the source. Select a linked file to inspect the code." }),
    groups.length ? groups : el("p", { class: "note", text: "No linked files were detected at this revision." }), unlinked);

  const A = L.adr_commit;
  const commit = el("section", { class: "card" }, el("h3", { text: "The commit that added this record" }),
    el("p", {}, el("code", { text: A.commit }), " · ", A.date),
    A.files.length ? A.files.map((f) => el("div", { class: "frow" }, el("code", { text: f.file }), badge(f.is_code ? "code" : "documentation", f.is_code ? "kind" : "plain"), f.is_code ? badge(f.exists_now ? "still exists" : "deleted since", f.exists_now ? "ok" : "plain") : null)) : el("p", { class: "note", text: "No changed files recorded." }),
    explain("adrcommit", "Why look at this commit?"));
  return el("div", { class: "two link-workspace" },
    el("section", { class: "card source-sheet" }, el("h3", { text: "Source record with matched names" }), view.root),
    el("div", {}, combined, commit));
}

// ---- 3 · graph -------------------------------------------------------------------------------------------
// Relationship entries without a statement are valid (e.g. shared files).
// Render only evidence that exists, with an explicit action row.
export function relationshipDetail(r, files) {
  const shared = files.filter((f) => f.also_governed_by.includes(r.id));
  const statement = typeof r.statement === "string" ? r.statement.trim() : "";
  return el("div", { class: "relationship-content" },
    el("h3", { text: recordTitle(r.id, r.title) }),
    el("p", { class: "note", text: r.date }),
    el("div", { class: "relationship-types" }, r.relations.map((x) => badge(x, x.startsWith("shares") ? "kind" : "warn"))),
    statement ? el("blockquote", { text: `"${statement}"` }) : null,
    shared.length ? el("div", { class: "shared-evidence" },
      el("h4", { text: "Shared implementation files" }),
      shared.map((f) => el("div", { class: "relationship-file" }, chip(f.file)))) : null,
    !statement && !shared.length ? el("p", { class: "note", text: "The recorded reference connects these decisions. No shared implementation files were detected." }) : null,
    el("div", { class: "relationship-actions" }, el("button", { class: "btn", text: "Open this decision", onclick: () => { goto(`#/decisions/${r.id}/graph`); window.scrollTo(0, 0); } })));
}

export function moduleDetail(m, files, titles) {
  return el("div", { class: "relationship-content" }, el("h3", { text: m.name }),
    el("p", { class: "note", text: plural(m.files.length, "linked file") }),
    m.files.map((f) => {
      const row = files.find((x) => x.file === f);
      return el("div", { class: "relationship-file" }, chip(f),
        row?.also_governed_by.length ? el("div", { class: "note" }, "Also linked to: ", row.also_governed_by.map((r) => recordLink(r, recordTitle(r, titles.get(r))))) : null);
    }));
}

function graphStep(e, { titles }) {
  const L = e.link;
  const shared = {};
  for (const f of L.files) for (const other of f.also_governed_by) {
    shared[other] = shared[other] || {};
    shared[other][f.module] = (shared[other][f.module] || 0) + 1;
  }
  const related = e.graph.related.map((r) => ({ ...r, shared: shared[r.id] || {} }));
  const graphData = { center: { id: e.id, title: recordTitle(e.id, e.parse.title), date: e.parse.date }, related, modules: e.graph.modules };
  const detailBody = el("div", { class: "relationship-body" });
  const detail = el("section", { class: "relationship-inspector", tabindex: -1, "aria-label": "Selected relationship" },
    el("div", { class: "inspector-head" }, el("h3", { text: "Selected relationship" }), el("span", { class: "note", text: "Evidence and navigation" })), detailBody);
  let chart, list;
  const show = (key, content, focus = true) => {
    replaceContent(detailBody, content);
    for (const n of [chart, list].filter(Boolean).flatMap((parent) => [...parent.querySelectorAll("[data-relationship-key]")])) {
      const selected = n.dataset.relationshipKey === key;
      n.classList.toggle("selected", selected);
      n.setAttribute("aria-pressed", String(selected));
    }
    if (focus) {
      detail.focus({ preventScroll: true });
      if (matchMedia("(max-width: 1280px)").matches) scrollToElement(detail, "nearest");
      announce("Relationship details updated.");
    }
  };
  const centerDetails = () => el("div", { class: "relationship-content" },
    el("h3", { text: graphData.center.title }),
    el("p", { class: "note", text: e.parse.date }),
    el("p", { text: `This decision has ${plural(L.files.length, "detected file link")} across ${plural(e.graph.modules.length, "module")}.` }),
    el("p", { class: "note", text: "Choose a related decision or module to inspect the evidence connecting it." }));
  const actions = {
    onRecord: (id, isCenter) => {
      if (isCenter) return show("record:" + id, centerDetails());
      const r = related.find((x) => x.id === id);
      if (r) show("record:" + id, relationshipDetail(r, L.files));
    },
    onModule: (m) => show("module:" + m.name, moduleDetail(m, L.files, titles)),
  };
  chart = renderGraph(graphData, actions);
  const action = (key, handler, ...kids) => el("button", { class: "relationship-action", "data-relationship-key": key, "aria-pressed": "false", onclick: handler }, ...kids);
  list = el("div", { class: "relationship-list" },
    action("record:" + e.id, () => actions.onRecord(e.id, true), el("strong", { text: "Current decision" }), el("span", { class: "note", text: graphData.center.title })),
    el("h4", { text: `Related decisions (${related.length})` }),
    related.length ? related.map((r) => action("record:" + r.id, () => actions.onRecord(r.id, false),
      el("strong", { text: recordTitle(r.id, r.title) }), el("span", { class: "note", text: r.relations.join(", ") }))) : el("p", { class: "note", text: "No related decisions detected." }),
    el("h4", { text: `Linked code modules (${e.graph.modules.length})` }),
    e.graph.modules.length ? e.graph.modules.map((m) => action("module:" + m.name, () => actions.onModule(m),
      el("strong", { text: m.name }), el("span", { class: "note", text: plural(m.files.length, "linked file") }))) : el("p", { class: "note", text: "No linked modules detected." }));
  const legend = el("div", { class: "legend" }, el("span", { class: "legend-item" }, el("i", { class: "sw g-center" }), "Current decision"), el("span", { class: "legend-item" }, el("i", { class: "sw g-record" }), "Related decision"),
    el("span", { class: "legend-item" }, el("i", { class: "sw g-module" }), "Linked code module"), el("span", { class: "legend-item" }, el("i", { class: "sw g-line" }), "Detected link"),
    el("span", { class: "legend-item" }, el("i", { class: "sw g-dash" }), "Shared implementation"));
  const diagram = el("div", { class: "graph-diagram" }, legend,
    el("div", { class: "diagram-scroll", tabindex: 0, role: "region", "aria-label": "Scrollable relationship graph" },
      el("div", { class: "graph-column-labels", "aria-hidden": "true" }, el("span", { text: "Related decisions" }), el("span", { text: "Current decision" }), el("span", { text: "Code modules" })), chart));
  const display = el("div", { class: "graph-display" });
  const graphBtn = el("button", { class: "step", text: "Graph", "aria-pressed": "false" });
  const listBtn = el("button", { class: "step", text: "List", "aria-pressed": "false" });
  const switchView = (graph) => {
    graphBtn.classList.toggle("on", graph); listBtn.classList.toggle("on", !graph);
    graphBtn.setAttribute("aria-pressed", String(graph)); listBtn.setAttribute("aria-pressed", String(!graph));
    display.replaceChildren(graph ? diagram : list);
  };
  graphBtn.addEventListener("click", () => switchView(true)); listBtn.addEventListener("click", () => switchView(false));
  switchView(!matchMedia("(max-width: 720px)").matches);
  show("record:" + e.id, centerDetails(), false);
  return el("div", {}, el("div", { class: "graph-workspace" },
    el("section", { class: "card graph-canvas" }, el("div", { class: "graph-toolbar" }, el("h3", { text: "Relationship map" }),
      el("div", { class: "subtabs graph-switch", role: "group", "aria-label": "Relationship visualization" }, graphBtn, listBtn)), display), detail), explain("graph"));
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
    parts.push(el("div", { class: "card" }, el("h3", { text: "Warning line" }),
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
      el("p", { class: "note", text: `Window: written ${S.written}, pinned commit ${S.pinned} (${days(S.written, S.pinned)} days).` }),
      el("p", { class: "note", text: "Change exposure is a review signal, not proof that a decision is outdated. The warning threshold is not validated." })));
    parts.push(el("div", { class: "card" }, el("h3", { text: "When the code changed" }), el("div", { class: "diagram-scroll", tabindex: 0, role: "region", "aria-label": "Scrollable commit timeline" }, timeline(S)),
      el("div", { class: "legend" }, el("span", { class: "legend-item" }, el("i", { class: "sw t-written" }), "record written"), el("span", { class: "legend-item" }, el("i", { class: "sw t-edit" }), "record edited"),
        el("span", { class: "legend-item" }, el("i", { class: "sw t-commit" }), "a commit touching linked code (taller = more files)")),
      S.commits.length ? el("details", {}, el("summary", { text: `All ${S.commits.length} commits` }), el("div", { class: "scroll", tabindex: 0, role: "region", "aria-label": "Commit history" }, el("table", {}, el("tr", {}, ["Date", "Commit", "What changed", "Files"].map((h) => el("th", { text: h }))),
        S.commits.map((c) => el("tr", {}, el("td", { text: c.date, class: "nowrap" }), el("td", {}, el("code", { text: c.sha })), el("td", { text: c.subject }), el("td", { class: "num", title: c.files.join("\n"), text: c.files.length })))))) : el("p", { class: "note", text: "No commit has touched the linked code since this record was written." })));
    parts.push(el("div", { class: "card" }, el("h3", { text: "Most-changed linked files" }),
      S.top_files.length ? S.top_files.map((f) => el("div", { class: "frow" }, chip(f.file), el("span", { class: "muted", text: plural(f.commits, "commit") }))) : el("p", { class: "note", text: "No eligible linked-code changes." }),
      S.excluded_shared.length ? el("details", {}, el("summary", { text: "Excluded shared build files" }), S.excluded_shared.map((x) => el("div", { class: "frow" }, chip(x.file), el("span", { class: "note", text: plural(x.commits, "commit") })))) : null,
      S.dead.length ? el("details", {}, el("summary", { text: "Names no longer in the code" }), S.dead.map((d) => el("div", { class: "frow" }, el("code", { text: d.token }), el("span", { class: "muted", text: d.last_seen ? `last touched ${d.last_seen.date} (${d.last_seen.commit})` : "" })))) : null));

  }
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
  const input = el("input", { type: "text", class: "input", maxlength: 300, placeholder: "Try a search, e.g. why was atomikos removed", "aria-label": "Search query" });
  const which = el("select", { "aria-label": "What to search" }, [["records", "Decision records (by section)"], ["code", "Code"], ["everything", "README, code and whole records"]].map(([v, t]) => el("option", { value: v, text: t })));
  const out = el("div");
  const nextSearch = latestRequest();
  const run = async () => {
    const q = input.value.trim();
    if (!q) return input.focus();
    const current = nextSearch();
    out.replaceChildren(spinner("Searching…"));
    try {
      const r = await api(`/api/search?q=${encodeURIComponent(q)}&set=${which.value}`);
      if (!current() || !out.isConnected) return;
      if (!r.hits.length) { out.replaceChildren(el("p", { role: "status", text: "No matching indexed sources. Try a broader query." })); return; }
      const top = Math.max(...r.hits.map((h) => h.score), 1e-9);
      out.replaceChildren(...(r.vectors ? [] : [el("p", { class: "note", text: "Keyword search only: vector search is unavailable." })]),
        el("div", { class: "scroll", tabindex: 0, role: "region", "aria-label": "Search results" }, el("table", {}, el("tr", {}, ["#", "Result", "Keyword rank", "Vector rank", "Combined score"].map((h) => el("th", { text: h }))),
          r.hits.map((h, i) => el("tr", {}, el("td", { class: "num", text: i + 1 }),
            el("td", {}, chip(h.source_id), " ", h.field && h.field !== "whole" ? badge(h.field, "kind") : null, el("div", { class: "note", text: truncate(h.preview.replace(/\s+/g, " "), 130) })),
            el("td", { class: "num", text: h.keyword_rank ?? "–" }), el("td", { class: "num", text: h.vector_rank ?? "–" }),
            el("td", {}, el("div", { class: "rbar" }, el("i", { style: `width:${(h.score / top) * 100}%` })), el("span", { class: "note", text: h.score.toFixed(4) })))))));
      announce(`${plural(r.hits.length, "search result")} loaded.`);
    } catch (err) { if (current() && out.isConnected) out.replaceChildren(errorBox(err.message, run)); }
  };
  input.addEventListener("keydown", (ev) => { if (ev.key === "Enter") run(); });
  const playground = el("div", { class: "card" }, el("h3", { text: "Search playground" }),
    el("div", { class: "row" }, el("div", { class: "grow" }, input), which, el("button", { class: "btn", text: "Search", onclick: run })), out, explain("search"));
  return playground;
}
