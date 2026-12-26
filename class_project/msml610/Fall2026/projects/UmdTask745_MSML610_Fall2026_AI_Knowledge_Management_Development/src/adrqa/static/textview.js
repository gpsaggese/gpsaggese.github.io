// The record's Markdown, line by line, coloured by section and with optional marks on names inside it.
import { el, scrollToElement } from "./dom.js";

function fieldOfLines(count, sections) {
  const firstH2 = sections.find((s) => s.level === 2);
  const fields = Array.from({ length: count }, (_, n) => (!firstH2 || n < firstH2.start ? "title" : "other"));
  for (const s of sections) {
    if (s.level !== 2) continue;
    for (let n = s.start; n < s.end && n < count; n++) fields[n] = s.field || "other";
  }
  return fields;
}

// marks: [{line, start, end, text, token, kind, status, stays}]. onMark(mark, element) is called on click.
export function renderRecordText({ lines, sections, marks }, { onMark } = {}) {
  const fields = fieldOfLines(lines.length, sections);
  const byLine = new Map();
  for (const m of marks) (byLine.get(m.line) || byLine.set(m.line, []).get(m.line)).push(m);
  const root = el("div", { class: "textview", tabindex: 0, role: "region", "aria-label": "Decision record text" });
  const lineEls = [], markEls = [];
  lines.forEach((text, n) => {
    const row = el("div", { class: `tline f-${fields[n]}` + (/^#{1,6} /.test(text) ? " heading" : "") });
    let pos = 0;
    const parts = [];
    for (const m of byLine.get(n) || []) {
      if (m.start < pos) continue;
      parts.push(text.slice(pos, m.start));
      // A span, not a button: buttons can't wrap across lines, which breaks long paths in the text.
      const node = el("span", {
        class: `mark k-${m.kind} s-${m.status}` + (m.stays ? " stays" : ""), role: "button", tabindex: "0",
        title: markTitle(m), "aria-label": markTitle(m), text: text.slice(m.start, m.end),
        onclick: () => onMark && onMark(m, node),
        onkeydown: (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); onMark && onMark(m, node); } }});
      node.dataset.token = m.token;
      markEls.push(node);
      parts.push(node);
      pos = m.end;
    }
    parts.push(text.slice(pos) || " ");
    row.append(el("span", { class: "line-no", "aria-hidden": "true", text: String(n + 1) }), el("span", { class: "line-content" }, ...parts));
    lineEls.push(row);
    root.append(row);
  });
  return { root, lineEls, markEls };
}

function markTitle(m) {
  const status = { linked: "matched code in the repository", dead: "existed once, gone now", external: "not found in this repository's code" }[m.status];
  const stays = m.stays ? " This sentence says it stays unchanged, but the linker links it anyway." : "";
  return m.kind === "reference" ? `Link to another decision: ${m.token}` : `${m.token}: ${status}.${stays}`;
}

export function flash(node) {
  scrollToElement(node, "center");
  node.classList.add("flash");
  setTimeout(() => node.classList.remove("flash"), 1400);
}
