// Run with: node --test tests/test_ui_interactions.mjs
// A minimal DOM double verifies render and request logic without a browser or API key.
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";
import { closeDrawer, initDrawer, latestRequest, openSource, replaceContent } from "../src/adrqa/static/dom.js";
import { answerBody, outcomeBadge, stageList, renderAsk } from "../src/adrqa/static/ask.js";

import { relationshipDetail, moduleDetail, renderDecisions } from "../src/adrqa/static/record.js";
import { renderEvaluation } from "../src/adrqa/static/evaluation.js";
import { renderGaps } from "../src/adrqa/static/gaps.js";

class Node {
  constructor(tag) {
    this.tag = tag; this.children = []; this.attrs = {}; this.isConnected = true; this.dataset = {}; this.events = {};
    this.className = ""; this.style = {};
    this.classList = { toggle: (name, force) => {
      const names = new Set(this.className.split(/\s+/).filter(Boolean));
      if (force ?? !names.has(name)) names.add(name); else names.delete(name);
      this.className = [...names].join(" ");
    } };
  }
  setAttribute(key, value) {
    this.attrs[key] = String(value);
    if (key === "class") this.className = String(value);
    if (key.startsWith("data-")) this.dataset[key.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = String(value);
  }
  removeAttribute(key) { delete this.attrs[key]; }
  addEventListener(name, fn) { this.events[name] = fn; }
  click() { if (!this.disabled) this.events.click?.({ currentTarget: this, target: this, preventDefault() {}, stopPropagation() {} }); }
  querySelectorAll(selector) {
    const matches = node => selector.startsWith(".") ? node.className.split(/\s+/).includes(selector.slice(1)) : selector.startsWith("[") ? node.attrs[selector.slice(1, -1)] !== undefined : node.tag === selector;
    return this.children.flatMap(child => child instanceof Node ? [...(matches(child) ? [child] : []), ...child.querySelectorAll(selector)] : []);
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; this.text = ""; }
  set textContent(text) { this.text = String(text); this.children = []; }
  get textContent() { return (this.text || "") + this.children.map((child) => child instanceof Node ? child.textContent : String(child)).join(""); }
  focus() { document.activeElement = this; }
  scrollIntoView() {}
  showModal() { this.open = true; }
  close() { this.open = false; }
}

const nodes = Object.fromEntries(["drawer", "dtitle", "dbody", "dclose", "view", "announcement"].map((id) => [id, new Node(id)]));
globalThis.document = {
  createElement: (tag) => new Node(tag),
  createElementNS: (_, tag) => new Node(tag),
  getElementById: (id) => nodes[id],
  activeElement: nodes.view,
};

test("latest request guard invalidates previous requests but not independent views", () => {
  const next = latestRequest(), other = latestRequest();
  const first = next(), independent = other(), second = next();
  assert.equal(first(), false);
  assert.equal(second(), true);
  assert.equal(independent(), true);
});

test("graph answers preserve every line and abstention exposes sources and scope", () => {
  const result = { route: "graph", outcome: "answered", text: "Linked files (2):\n- a.java\n- b.java", sources_checked: ["2026-01-01-example"] };
  assert.ok(answerBody(result).textContent.includes(result.text));
  assert.ok(answerBody({ ...result, outcome: "abstained" }).textContent.includes("retrieved sources"));
  assert.ok(answerBody({ ...result, outcome: "abstained" }).textContent.includes("Sources checked (1)"));
});

test("outcome badge distinguishes graph, generated and NLI-screened output", () => {
  assert.equal(outcomeBadge({ route: "graph", outcome: "answered", config: "B4" }).textContent, "Graph lookup");
  assert.match(outcomeBadge({ route: "adr", outcome: "answered", config: "B3" }).textContent, /not NLI-screened/);
  assert.match(outcomeBadge({ route: "adr", outcome: "answered", config: "B4", claims: [{ supported: true, entailment: 0.95 }] }).textContent, /NLI-screened/);
  assert.equal(outcomeBadge({ route: "adr", outcome: "abstained", config: "B4" }).textContent, "Abstained");
});

test("late source responses cannot overwrite newer evidence or a closed dialog", async () => {
  const pending = new Map();
  globalThis.fetch = (url) => new Promise((resolve) => pending.set(new URL(url, "http://localhost").searchParams.get("id"), resolve));
  const respond = (id, title) => pending.get(id)({ ok: true, json: async () => ({ type: "record", id, title, date: "2026-01-01", score: { stale: null }, fields: { decision: title } }) });
  initDrawer();
  const opener = new Node("button"); opener.focus();
  const older = openSource("2026-01-01-old"), newer = openSource("2026-01-01-new");
  respond("2026-01-01-new", "New decision"); await newer;
  respond("2026-01-01-old", "Old decision"); await older;
  assert.equal(nodes.dtitle.textContent, "New decision");
  assert.ok(nodes.dbody.textContent.includes("New decision"));
  assert.ok(!nodes.dbody.textContent.includes("Old decision"));
  const late = openSource("2026-01-01-late");
  closeDrawer();
  respond("2026-01-01-late", "Late decision"); await late;
  assert.equal(nodes.drawer.open, false);
  assert.equal(document.activeElement, opener);
  assert.ok(!nodes.dbody.textContent.includes("Late decision"));
});

test("dynamic evidence replacement omits optional values and flattens nested file nodes", () => {
  const panel = new Node("section"), fileA = new Node("button"), fileB = new Node("button");
  fileA.textContent = "A.java"; fileB.textContent = "B.java";
  replaceContent(panel, null, [fileA, [undefined, fileB]], false, 0);
  assert.deepEqual(panel.children, [fileA, fileB, 0]);
  assert.equal(panel.textContent, "A.javaB.java0");
});

test("shared-file relationship has real evidence and never displays a null statement", () => {
  const id = "2025-10-29-participants-identifiers-resolution";
  const related = { id, title: "Participants Identifiers resolution", date: "2025-10-29", relations: ["shares 2 files"], statement: null };
  const files = [
    { file: "src/A.java", also_governed_by: [id] },
    { file: "src/B.java", also_governed_by: [id] },
    { file: "src/C.java", also_governed_by: ["another"] },
  ];
  const panel = relationshipDetail(related, files);
  assert.match(panel.textContent, /Participants Identifiers resolution/);
  assert.match(panel.textContent, /shares 2 files/);
  assert.match(panel.textContent, /Shared implementation files/);
  assert.match(panel.textContent, /A\.java/);
  assert.match(panel.textContent, /B\.java/);
  assert.doesNotMatch(panel.textContent, /null|C\.java|\[object/);
  assert.equal(panel.querySelectorAll("button").length, 3);
  const explicit = relationshipDetail({ ...related, relations: ["partly replaces"], statement: "Use interface X instead." }, []);
  assert.match(explicit.textContent, /Use interface X instead/);
  assert.doesNotMatch(explicit.textContent, /Shared implementation files/);
  const module = moduleDetail({ name: "example", files: files.map(f => f.file) }, files, new Map([[id, related.title]]));
  assert.match(module.textContent, /A\.java/);
  assert.match(module.textContent, /C\.java/);
  assert.doesNotMatch(module.textContent, /\[object|undefined|null/);
});

test("answer trace exposes one stage at a time and next/previous navigate correctly", () => {
  const r = { route: "graph", outcome: "answered", question: "Which record?", text: "An answer", warnings: [],
    trace: { route: { how: "off" }, graph: { lookup: "record", records: [] } } };
  const trace = stageList(r);
  const stages = trace.querySelectorAll(".stage"), buttons = trace.querySelectorAll(".trace-step");
  const previous = trace.querySelectorAll("button").find(b => b.textContent === "Previous");
  const next = trace.querySelectorAll("button").find(b => b.textContent === "Next stage");
  assert.equal(stages.length, 3);
  assert.deepEqual(stages.map(n => Boolean(n.hidden)), [false, true, true]);
  assert.equal(previous.disabled, true);
  next.click();
  assert.deepEqual(stages.map(n => Boolean(n.hidden)), [true, false, true]);
  assert.equal(buttons[1].attrs["aria-pressed"], "true");
  buttons[2].click();
  assert.equal(next.disabled, true);
  previous.click();
  assert.equal(stages[1].hidden, false);
});

test("Ask composer does not display the removed cost and caching copy", () => {
  const root = new Node("div");
  renderAsk(root, { configs: [{ name: "B4", note: "Full configuration" }], samples: [] });
  assert.doesNotMatch(root.textContent, /New questions call OpenAI twice|Repeated questions come from the cache/);
  assert.match(root.textContent, /Compare B0.B4/);
});

test("Ask renders cited prose, a separate plain-language card and the trace below", async () => {
  const saved = JSON.parse(readFileSync(new URL("../eval/answers.json", import.meta.url), "utf8"));
  const r = saved.find(x => x.config === "B4" && x.outcome === "answered" && x.route !== "graph");
  globalThis.fetch = async () => ({
    ok: true, json: async () => ({ ...r, plain: { text: "Short answer: A simpler explanation.", novel: [] } })
  });
  const root = new Node("div");
  renderAsk(root, { configs: [{ name: "B4", note: "Full configuration" }], samples: [] });
  root.querySelector("textarea").value = "Explain this decision";
  await root.querySelectorAll("button").find(b => b.textContent === "Ask").events.click();
  const workspace = root.querySelector(".answer-workspace");
  assert.ok(workspace);
  assert.deepEqual(workspace.children.map(n => n.className), ["answer-column", "card plainbox", "trace-panel"]);
  assert.match(workspace.children[0].textContent, /Cited answer/);
  assert.ok(workspace.children[0].querySelectorAll("p").length > 1);
  assert.match(workspace.children[1].textContent, /In plain words/);
  assert.match(workspace.children[2].textContent, /Answer pipeline trace/);
  assert.doesNotMatch(workspace.textContent, /Terms in this answer/);
});

test("graph list selection updates the evidence inspector without null or object text", async () => {
  const current = { id: "2026-01-01-example", title: "Current decision", date: "2026-01-01", n_linked_files: 2, stale: 0 };
  const related = { id: "2025-10-29-example", title: "Participants Identifiers resolution", date: "2025-10-29", n_linked_files: 2, stale: 0, relations: ["shares 2 files"], statement: null };
  const files = ["src/A.java", "src/B.java"].map(file => ({ file, module: "src", also_governed_by: [related.id] }));
  globalThis.fetch = async () => ({ ok: true, json: async () => ({
    id: current.id, parse: { title: current.title, date: current.date }, link: { files },
    graph: { related: [related], modules: [{ name: "src", files: files.map(f => f.file) }] }
  }) });
  globalThis.matchMedia = () => ({ matches: true });
  globalThis.window = { matchMedia, scrollTo() {} };
  const root = new Node("div");
  await renderDecisions(root, { id: current.id, step: "graph" }, { threshold: 15 }, [current, related]);
  const list = root.querySelector(".relationship-list");
  const relatedButton = list.querySelectorAll("button").find(n => n.dataset.relationshipKey === "record:" + related.id);
  relatedButton.click();
  const inspector = root.querySelector(".relationship-inspector");
  assert.match(inspector.textContent, /Participants Identifiers resolution/);
  assert.match(inspector.textContent, /A\.java/);
  assert.match(inspector.textContent, /B\.java/);
  assert.doesNotMatch(inspector.textContent, /null|\[object/);
  assert.equal(relatedButton.attrs["aria-pressed"], "true");
  const moduleButton = list.querySelectorAll("button").find(n => n.dataset.relationshipKey === "module:src");
  moduleButton.click();
  assert.match(inspector.textContent, /2 linked files/);
  assert.match(inspector.textContent, /A\.java/);
  assert.doesNotMatch(inspector.textContent, /null|\[object/);
});

const snapshot = new URL("../data/explain/2025-05-28-dataspace-profile-context.json", import.meta.url);
test("all five stages render the saved ADR snapshot and real shared-file relationship", { skip: !existsSync(snapshot) }, async () => {
  const data = JSON.parse(readFileSync(snapshot, "utf8"));
  const current = { id: data.id, title: data.parse.title, date: data.parse.date, n_linked_files: data.link.files.length, stale: data.staleness.stale };
  const records = [current, ...data.graph.related.map(r => ({ ...r, n_linked_files: 0, stale: null }))];
  globalThis.fetch = async () => ({ ok: true, json: async () => data });
  globalThis.matchMedia = () => ({ matches: true });
  globalThis.window = { matchMedia, scrollTo() {} };
  for (const stage of ["parse", "link", "graph", "staleness", "index"]) {
    const root = new Node("div");
    await renderDecisions(root, { id: current.id, step: stage }, { threshold: 15 }, records);
    assert.ok(root.querySelector(".stage-overview"), stage + " should have input/output overview");
    assert.ok(!root.querySelector(".err"), stage + " should render without an error: " + root.querySelector(".err")?.textContent);
    assert.equal(root.querySelector(".stage-io").textContent.includes("Output"), true);
    const map = root.querySelector(".workflow-map");
    assert.equal(map.querySelectorAll(".workflow-node").length, 6);
    assert.equal(map.querySelectorAll(".on").length, 1);
    assert.equal(map.querySelector(`.workflow-${stage}`).attrs["aria-current"], "step");
    assert.equal(map.querySelector(".workflow-ask").attrs.href, "#/ask");
    assert.match(root.querySelector(".workflow-dependencies").textContent, /linking and indexing/);
    assert.equal(map.querySelectorAll(".workflow-wire").length, 3);
    if (stage === "parse") {
      assert.match(root.textContent, /Source record/);
      assert.match(root.textContent, /Extracted evidence/);
      assert.doesNotMatch(root.textContent, /Links to other decisions/);
    }
    if (stage === "link") {
      assert.match(root.textContent, /Record names and linked files by module/);
      assert.match(root.textContent, /The commit that added this record/);
      assert.doesNotMatch(root.textContent, /How accurate is this|names matched code/);
    }
    if (stage === "staleness") assert.doesNotMatch(root.textContent, /Compared with the other decisions/);
    if (stage === "index") {
      assert.match(root.textContent, /Search playground/);
      assert.doesNotMatch(root.textContent, /By section \(used by|Whole record, fixed windows/);
    }
    if (stage === "graph") {
      const r = data.graph.related.find(r => r.id === "2025-10-29-participant-identifiers");
      assert.equal(r.statement, null);
      const node = root.querySelector(".relationship-list").querySelectorAll("button").find(n => n.dataset.relationshipKey === "record:" + r.id);
      node.click();
      const inspector = root.querySelector(".relationship-inspector");
      assert.match(inspector.textContent, /Participants Identifiers resolution/);
      assert.match(inspector.textContent, /shares 2 files/);
      assert.doesNotMatch(inspector.textContent, /null|\[object/);
      assert.equal(inspector.querySelectorAll(".relationship-file").length, 2);
    }
  }
});

test("all available decision snapshots render each walkthrough stage", async (t) => {
  const dir = new URL("../data/explain/", import.meta.url);
  if (!existsSync(dir)) { t.skip("Run the offline build to generate decision snapshots"); return; }
  const snapshots = readdirSync(dir).filter(name => name.endsWith(".json"))
    .map(name => JSON.parse(readFileSync(new URL(name, dir), "utf8")));
  if (!snapshots.length) { t.skip("No generated decision snapshots available"); return; }
  const records = snapshots.map(data => ({
    id: data.id, title: data.parse.title, date: data.parse.date,
    n_linked_files: data.link.files.length, stale: data.staleness.stale
  }));
  const byId = new Map(snapshots.map(data => [data.id, data]));
  globalThis.fetch = async url => ({
    ok: true,
    json: async () => byId.get(new URL(url, "http://localhost").searchParams.get("id"))
  });
  globalThis.matchMedia = () => ({ matches: true });
  globalThis.window = { matchMedia, scrollTo() {} };
  for (const record of records) {
    for (const step of ["parse", "link", "graph", "staleness", "index"]) {
      const root = new Node("div");
      await renderDecisions(root, { id: record.id, step }, { threshold: 15 }, records);
      assert.ok(root.querySelector(".stage-overview"), record.id + " / " + step);
      assert.ok(!root.querySelector(".err"), record.id + " / " + step + ": " + root.querySelector(".err")?.textContent);
    }
  }
});

test("evaluation distinguishes development metrics, final corpus and archived human grades", async () => {
  const question = (i) => ({ id: "Q" + i, type: "rationale", question: "Question " + i, results: { B0: { grade: 2, outcome: "answered" } } });
  const markdown = readFileSync(new URL("../eval/results.md", import.meta.url), "utf8");
  const notes = readFileSync(new URL("../eval/notes.md", import.meta.url), "utf8");
  const heldout = readFileSync(new URL("../eval/heldout/RESULTS.md", import.meta.url), "utf8");
  const development = { adrs: 10, questions: 16, answers: 80 };
  const corpus = JSON.parse(readFileSync(new URL("../eval/corpus_summary.json", import.meta.url), "utf8"));
  const human_evaluation = { ready: true, questions: 20, answers: 40, annotators: 2,
    means: { B1: { mean: 1.75 }, B3: { mean: 1.90 } }, difference: 0.15,
    wins: 5, ties: 13, losses: 2, p_value: 0.453125,
    agreement: { matches: 34, observed: 0.85, expected: 0.7375, kappa: 0.428571, matrix: [[1, 0, 0], [0, 2, 4], [0, 2, 31]] },
    rows: [{ answer_id: 1, question_id: "H01", question: "Held-out question", record: "Example record", config: "B1", grade1: 2, grade2: 1, agreed: false, answer: "Archived answer text" }] };
  globalThis.fetch = async (url) => ({ ok: true, json: async () => url.endsWith("/questions")
    ? { ready: true, questions: [question(1), question(2)] } : { ready: true, notes, markdown, heldout, development, corpus, human_evaluation } });
  const root = new Node("div");
  await renderEvaluation(root);
  assert.match(root.textContent, /Main findings/);
  assert.match(root.textContent, /RQ1 · Decision extraction/);
  assert.match(root.textContent, /RQ4 · Grounding and abstention/);
  assert.match(root.textContent, /96%/);
  assert.match(root.textContent, /1\.69/);
  assert.match(root.textContent, /7\/13/);
  for (const value of ["80 draft-graded answers", "40 answers", "2 human annotators", "30ADRs indexed", "1,070 graph nodes", "1,163 edges", "1.75", "1.90", "34/40", "85%", "73.75%", "0.43", "p = 0.45"]) {
    assert.ok(root.textContent.includes(value), value);
  }
  assert.ok(root.querySelectorAll(".metric-chart").length >= 7);
  assert.equal(root.querySelectorAll(".agreement-matrix").length, 1);
  assert.doesNotMatch(root.textContent, /Suggested next steps|Read this as a smoke test|Per-question outcome and routing/);
  assert.doesNotMatch(root.textContent, /two model graders/i);
  root.querySelectorAll("button").find(b => b.textContent === "Question by question").click();
  assert.match(root.textContent, /Compare answers by question/);
  assert.match(root.textContent, /Question 1/);
  assert.match(root.textContent, /Development draft grading/);
  assert.equal(root.querySelectorAll("table").length, 1);
  assert.doesNotMatch(root.textContent, /Selected question and answers|Draft reference answer/);
  root.querySelectorAll("button").find(b => b.textContent === "Human grading").click();
  assert.match(root.textContent, /Archived human grades/);
  assert.match(root.textContent, /Annotator 1.*Annotator 2/);
  assert.match(root.textContent, /Archived answer text/);
  assert.match(root.textContent, /Disagreed/);
  assert.equal(root.querySelectorAll(".archived-answer").length, 1);
});

test("gap table search filters ranked rows while retaining the module inspector", async () => {
  globalThis.fetch = async () => ({ ok: true, json: async () => [
    { module: "data-plane", complexity: 40, coverage: 0.25, gap: 30 },
    { module: "control-plane", complexity: 20, coverage: 0.5, gap: 10 }
  ] });
  const root = new Node("div");
  await renderGaps(root);
  const filter = root.querySelector("input");
  filter.value = "control"; filter.events.input();
  const rows = root.querySelectorAll(".gaprow");
  assert.deepEqual(rows.map(row => row.hidden), [true, false]);
  assert.match(root.querySelector(".table-toolbar").textContent, /1 of 2 modules/);
  assert.match(root.querySelector(".gap-detail").textContent, /Inspect a module/);
});


test("Margin Notes theme keeps readable text, visible control boundaries and a valid display stack", () => {
  const css = readFileSync(new URL("../src/adrqa/static/style.css", import.meta.url), "utf8");
  const palette = (selector) => {
    const block = css.split(selector + " {")[1].split("}")[0];
    return Object.fromEntries([...block.matchAll(/--([\w-]+):\s*(#[a-f0-9]{6})/gi)].map(m => [m[1], m[2]]));
  };
  function luminance(hex) {
    const channels = [1, 3, 5].map(i => Number.parseInt(hex.slice(i, i + 2), 16) / 255);
    return channels.map(c => c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4)
      .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
  }
  const contrast = (a, b) => (Math.max(luminance(a), luminance(b)) + 0.05) / (Math.min(luminance(a), luminance(b)) + 0.05);
  for (const p of [palette(":root"), palette(':root[data-theme="dark"]'), palette(':root[data-theme="system"]')]) {
    for (const [foreground, background] of [
      ["ink", "canvas"], ["muted", "canvas"], ["muted", "surface"], ["muted", "subtle"],
      ["rail-text", "rail"], ["rail-muted", "rail"], ["rail-active-ink", "rail-active"],
      ["accent", "canvas"], ["accent", "selection"], ["active-ink", "accent"],
      ["positive", "canvas"], ["review", "canvas"], ["negative", "canvas"],
      ["f-rationale", "subtle"]
    ]) assert.ok(contrast(p[foreground], p[background]) >= 4.5, foreground + " / " + background);
    for (const background of ["canvas", "surface", "rail"]) {
      assert.ok(contrast(p["control-border"], p[background]) >= 3, "control border / " + background);
    }
  }
  const display = css.match(/--display:\s*([^;]+);/)[1];
  assert.match(display, /Palatino/);
  assert.doesNotMatch(display, /var\(--display\)/, "display stack must not refer to itself");
  assert.doesNotMatch(css, /gradient\(|backdrop-filter\s*:/i, "no decorative gradients or glass");
});
