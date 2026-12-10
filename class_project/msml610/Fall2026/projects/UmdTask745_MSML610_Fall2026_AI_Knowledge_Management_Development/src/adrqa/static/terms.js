// The glossary of codebase terms (src/adrqa/glossary.json): shown as tooltips inside an answer, and as a list under it.
import { el, api } from "./dom.js";

let glossary = { reviewed: false, note: "", terms: [] };
let patterns = [];
const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

export async function loadGlossary() {
  try { glossary = await api("/api/glossary"); } catch { return; }
  // Acronyms match exactly. Everything else ignores case. Never inside a longer word.
  patterns = glossary.terms.flatMap((t) => [t.term, ...(t.aliases || [])].map((w) => ({
    term: t, re: new RegExp(`(?<![\\w-])${escapeRe(w)}(?![\\w-])`, /[a-z]/.test(w) ? "gi" : "g")})));
}

export const glossaryInfo = () => ({ reviewed: glossary.reviewed, note: glossary.note });

// Text with each known term wrapped in a span that carries its definition.
export function termify(text) {
  const hits = [];
  for (const { term, re } of patterns) {
    re.lastIndex = 0;
    for (const m of text.matchAll(re)) hits.push({ start: m.index, end: m.index + m[0].length, term });
  }
  hits.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));
  const out = [];
  let pos = 0;
  for (const h of hits) {
    if (h.start < pos) continue;
    out.push(text.slice(pos, h.start));
    out.push(el("span", { class: "term", tabindex: "0", title: `${h.term.term}: ${h.term.short}`, text: text.slice(h.start, h.end) }));
    pos = h.end;
  }
  out.push(text.slice(pos));
  return out;
}

// The terms that appear in these texts, in order of first appearance.
export function termsIn(texts) {
  const joined = texts.filter(Boolean).join("\n");
  const first = new Map();
  for (const { term, re } of patterns) {
    re.lastIndex = 0;
    const m = re.exec(joined);
    if (m && (!first.has(term) || m.index < first.get(term))) first.set(term, m.index);
  }
  return [...first].sort((a, b) => a[1] - b[1]).map(([term]) => term);
}
