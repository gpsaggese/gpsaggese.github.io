// The documentation-gap view: complex modules that no recorded decision explains.
import { el, api, num, spinner, errorBox, badge, chip, plural } from "./dom.js";
import { explain } from "./glossary.js";

export async function renderGaps(root) {
  root.replaceChildren(spinner("Loading…"));
  let gaps;
  try { gaps = await api("/api/gaps"); } catch (e) { root.replaceChildren(errorBox(e.message)); return; }
  const top = Math.max(...gaps.map((g) => g.gap), 1);
  const out = el("div");
  const open = async (g, row) => {
    document.querySelectorAll(".gaprow").forEach((x) => x.classList.toggle("on", x === row));
    out.replaceChildren(spinner(`Reading ${g.module}…`));
    try {
      const d = await api("/api/gap?module=" + encodeURIComponent(g.module));
      const peak = Math.max(...d.files.map((f) => f.complexity), 1);
      out.replaceChildren(el("div", { class: "card" }, el("h3", {}, el("code", { text: g.module })),
        el("p", { class: "note", text: `${plural(d.n_files, "file")} · complexity ${num(g.complexity)} · ${Math.round(g.coverage * 100)}% have a governing decision` }),
        el("div", { class: "scroll" }, el("table", {}, el("tr", {}, ["File", "Complexity", "Governed by"].map((h) => el("th", { text: h }))),
          d.files.slice(0, 40).map((f) => el("tr", {}, el("td", {}, chip(f.file)),
            el("td", {}, el("div", { class: "rbar" }, el("i", { style: `width:${(f.complexity / peak) * 100}%` })), el("span", { class: "note", text: f.complexity })),
            el("td", {}, f.governed_by.length ? f.governed_by.map((r) => chip(r)) : badge("no decision", "plain")))))),
        d.files.length > 40 ? el("p", { class: "note", text: `Showing the 40 most complex of ${d.files.length}.` }) : null));
      out.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) { out.replaceChildren(errorBox(e.message)); }
  };
  root.replaceChildren(el("p", { class: "lead", text: "Modules ranked by complexity × (1 − coverage): complex code that no recorded decision explains. Pick a module to see its files." }),
    el("div", { class: "card scroll" }, el("table", {}, el("tr", {}, [["Module", ""], ["Complexity", "num"], ["Coverage", "num"], ["Gap", "num"]].map(([h, c]) => el("th", { text: h, class: c }))),
      gaps.map((g) => { const row = el("tr", { class: "gaprow", tabindex: 0, onclick: () => open(g, row) },
        el("td", {}, el("code", { text: g.module })), el("td", { class: "num", text: num(g.complexity) }), el("td", { class: "num", text: Math.round(g.coverage * 100) + "%" }),
        el("td", { class: "num" }, num(Math.round(g.gap)), el("div", { class: "rbar" }, el("i", { style: `width:${(g.gap / top) * 100}%` }))));
        row.addEventListener("keydown", (e) => { if (e.key === "Enter") row.click(); });
        return row; }))),
    out, explain("gap"));
}
