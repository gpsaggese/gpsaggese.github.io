// A small Markdown subset for the evaluation notes: headings, tables, bullets, paragraphs, **bold**, `code`.
import { el } from "./dom.js";

function inline(text) {
  const out = [];
  const pattern = /\*\*([^*]+)\*\*|`([^`]+)`/g;
  let last = 0, m;
  while ((m = pattern.exec(text))) {
    out.push(text.slice(last, m.index));
    out.push(m[1] !== undefined ? el("strong", { text: m[1] }) : el("code", { text: m[2] }));
    last = m.index + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

export function renderMarkdown(md) {
  const out = [];
  const lines = md.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line.trim()) continue;
    const head = /^(#{1,3}) (.*)/.exec(line);
    if (head) { out.push(el("h" + (head[1].length + 1), {}, inline(head[2]))); continue; }
    if (line.startsWith("|")) {
      const rows = [];
      while (i < lines.length && lines[i].startsWith("|")) rows.push(lines[i++].slice(1, -1).split("|").map((c) => c.trim()));
      i--;
      out.push(el("div", { class: "scroll", tabindex: 0, role: "region", "aria-label": `Results table: ${rows[0].join(", ")}` }, el("table", {},
        el("tr", {}, rows[0].map((c) => el("th", {}, inline(c)))),
        rows.slice(2).map((r) => el("tr", {}, r.map((c) => el("td", {}, inline(c))))))));
      continue;
    }
    out.push(el("p", {}, inline(line.replace(/^[-•] /, "• "))));
  }
  return out;
}
