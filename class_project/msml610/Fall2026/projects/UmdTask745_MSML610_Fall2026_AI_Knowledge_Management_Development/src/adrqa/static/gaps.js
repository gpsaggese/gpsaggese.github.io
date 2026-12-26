// The documentation-gap view: complex modules that no recorded decision explains.
import { el, api, num, spinner, errorBox, badge, chip, plural, latestRequest, scrollToElement, announce } from "./dom.js";
import { explain } from "./glossary.js";

export async function renderGaps(root) {
  root.replaceChildren(spinner("Loading…"));
  let gaps;
  try { gaps = await api("/api/gaps"); } catch (e) { root.replaceChildren(errorBox(e.message, () => renderGaps(root))); return; }
  const top = Math.max(...gaps.map((g) => g.gap), 1);
  const out = el("section", { class: "gap-detail", tabindex: -1, "aria-label": "Selected module details" },
    el("div", { class: "card" }, el("h3", { text: "Inspect a module" }), el("p", { class: "note", text: "Choose a ranked module to review its files, complexity and detected decision links." })));
  const nextDetail = latestRequest();
  const open = async (g, row) => {
    const current = nextDetail();
    root.querySelectorAll(".gaprow").forEach((x) => { x.classList.toggle("on", x === row); x.querySelector("button").setAttribute("aria-pressed", String(x === row)); });
    out.replaceChildren(spinner(`Reading ${g.module}…`));
    try {
      const d = await api("/api/gap?module=" + encodeURIComponent(g.module));
      if (!current() || !out.isConnected) return;
      const peak = Math.max(...d.files.map((f) => f.complexity), 1);
      out.replaceChildren(el("div", { class: "card" }, el("h3", {}, el("code", { text: g.module })),
        el("p", { class: "note", text: `${plural(d.n_files, "file")} · complexity ${num(g.complexity)} · ${Math.round(g.coverage * 100)}% have a detected decision-to-file link` }),
        el("div", { class: "scroll", tabindex: 0, role: "region", "aria-label": "Files in selected module" }, el("table", {}, el("tr", {}, ["File", "Complexity", "Governed by"].map((h) => el("th", { text: h }))),
          d.files.slice(0, 40).map((f) => el("tr", {}, el("td", {}, chip(f.file)),
            el("td", {}, el("div", { class: "rbar" }, el("i", { style: `width:${(f.complexity / peak) * 100}%` })), el("span", { class: "note", text: f.complexity })),
            el("td", {}, f.governed_by.length ? f.governed_by.map((r) => chip(r)) : badge("no decision", "plain")))))),
        el("p", { class: "note", text: `Showing ${Math.min(40, d.files.length)} of ${d.files.length} analyzed files (${d.n_files} total in module).${d.n_files > d.files.length ? " Analysis is limited to the first 300 eligible files." : ""}` })));
      out.focus({ preventScroll: true });
      scrollToElement(out);
      announce("Module details loaded.");
    } catch (e) { if (current() && out.isConnected) out.replaceChildren(errorBox(e.message, () => open(g, row))); }
  };
  const filter = el("input", { class: "input", type: "search", placeholder: "Filter by module name", "aria-label": "Filter modules" });
  const count = el("span", { class: "note", text: plural(gaps.length, "module") });
  const rows = gaps.map((g, i) => {
    const coverage = Math.round(g.coverage * 100);
    const row = el("tr", { class: "gaprow", onclick: () => open(g, row) },
      el("td", { class: "num", text: i + 1 }),
      el("td", {}, el("button", { class: "row-action", "aria-pressed": "false", onclick: (event) => { event.stopPropagation(); open(g, row); } }, el("code", { text: g.module }))),
      el("td", { class: "num", text: num(g.complexity) }),
      el("td", { class: "num" }, coverage + "%", el("div", { class: "rbar coverage-bar" }, el("i", { style: `width:${coverage}%` }))),
      el("td", { class: "num" }, num(Math.round(g.gap)), el("div", { class: "rbar gap-bar" }, el("i", { style: `width:${(g.gap / top) * 100}%` }))));
    return row;
  });
  const empty = el("p", { class: "note", hidden: true, text: "No modules match the filter." });
  filter.addEventListener("input", () => {
    const query = filter.value.trim().toLowerCase();
    let visible = 0;
    rows.forEach((row, i) => { row.hidden = !gaps[i].module.toLowerCase().includes(query); if (!row.hidden) visible++; });
    count.textContent = visible + " of " + plural(gaps.length, "module");
    empty.hidden = visible > 0;
  });
  const table = el("div", { class: "scroll", tabindex: 0, role: "region", "aria-label": "Documentation gaps by module" },
    el("table", { class: "gaps-table" }, el("tr", {}, [["Rank", "num"], ["Module", ""], ["Complexity", "num"], ["Coverage", "num"], ["Gap", "num"]].map(([h, c]) => el("th", { text: h, class: c }))), rows));
  root.replaceChildren(el("p", { class: "lead", text: "Modules ranked by complexity x (1 - coverage): complexity weighted by the share of files without detected ADR links. This is a coverage proxy, not a complete documentation audit." }),
    el("div", { class: "card gap-ranking" }, el("div", { class: "table-toolbar" }, el("div", {}, el("h3", { text: "Modules ranked for review" }), count), filter), table, empty),
    out, explain("gap"),
    el("nav", { class: "walkthrough-footer", "aria-label": "Continue walkthrough" },
      el("a", { href: "#/evaluation", class: "btn ghost", text: "Back: Evaluation" }),
      el("a", { href: "#/decisions", class: "btn", text: "Return to decisions" })));
}
