// The decision graph around one record, drawn as SVG: related decisions on the left, the record in the
// middle, and the code modules it governs on the right. No library, so it works offline.
import { svg, truncate, recordTitle } from "./dom.js";

const W = 1000, MAX_MODULES = 12;

function column(count, height) {
  const step = height / Math.max(count, 1);
  return Array.from({ length: count }, (_, i) => step * i + step / 2);
}
const moduleLabel = (name) => name.split("/").slice(-2).join("/");

// data: {center:{id,title}, related:[{id,title,date,relations,shared:{module:n}}], modules:[{name,files:[]}]}
export function renderGraph(data, { onRecord, onModule }) {
  const shownModules = data.modules.slice(0, MAX_MODULES);
  const hiddenModules = data.modules.slice(MAX_MODULES);
  const rows = shownModules.length + (hiddenModules.length ? 1 : 0);
  const height = Math.max(380, data.related.length * 78 + 40, rows * 46 + 40);
  const cy = height / 2;
  const leftY = column(data.related.length, height), rightY = column(rows, height);
  const el = svg("svg", { viewBox: `0 0 ${W} ${height}`, class: "graph", role: "group", "aria-label": "Interactive decision graph" });

  const center = { x: 385, w: 230, h: 76 };
  const moduleX = 735, moduleW = 245, moduleH = 34;
  const recX = 20, recW = 255, recH = 58;
  const moduleY = new Map(shownModules.map((m, i) => [m.name, rightY[i]]));

  // shared-file links: a related decision governs files in the same module
  data.related.forEach((r, i) => {
    for (const [mod, n] of Object.entries(r.shared || {})) {
      const y = moduleY.get(mod);
      if (y === undefined) continue;
      el.append(svg("path", { class: "g-shared", d: `M ${recX + recW} ${leftY[i]} C 330 ${leftY[i]}, 640 ${y}, ${moduleX} ${y}`, "stroke-width": 1 + Math.min(3, Math.sqrt(n) / 1.5) }));
    }
  });
  shownModules.forEach((m, i) => {
    el.append(svg("path", { class: "g-edge", d: `M ${center.x + center.w} ${cy} C 670 ${cy}, 680 ${rightY[i]}, ${moduleX} ${rightY[i]}`, "stroke-width": 1.5 + Math.min(5, Math.sqrt(m.files.length)) }));
  });
  if (hiddenModules.length) el.append(svg("path", { class: "g-edge faint", d: `M ${center.x + center.w} ${cy} C 670 ${cy}, 680 ${rightY[rows - 1]}, ${moduleX} ${rightY[rows - 1]}`, "stroke-width": 1.5 }));
  data.related.forEach((r, i) => {
    el.append(svg("path", { class: "g-edge rec", d: `M ${recX + recW} ${leftY[i]} C 330 ${leftY[i]}, 340 ${cy}, ${center.x} ${cy}` }));
    const relations = r.relations.filter((x) => !x.startsWith("shares"));
    if (relations.length) el.append(svg("text", { class: "g-label", x: 332, y: (leftY[i] + cy) / 2 - 6, "text-anchor": "middle", text: truncate(relations.join(", "), 24) }));
  });

  const node = (cls, x, y, w, h, lines, { title, onclick, key }) => {
    const g = svg("g", { class: "g-node " + cls, tabindex: 0, role: "button", "aria-label": title, "data-relationship-key": key, "aria-pressed": "false", onclick });
    g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onclick(); } });
    g.append(svg("title", { text: title }), svg("rect", { x, y: y - h / 2, width: w, height: h, rx: 8 }));
    lines.forEach((t, i) => g.append(svg("text", { x: x + w / 2, y: y - ((lines.length - 1) * 8) + i * 17 + 4, "text-anchor": "middle", class: i ? "sub" : "", text: t })));
    return g;
  };

  el.append(node("center", center.x, cy, center.w, center.h, [truncate(data.center.title, 28), data.center.date || "", `${data.modules.reduce((n, m) => n + m.files.length, 0)} files`],
    { title: data.center.title, key: "record:" + data.center.id, onclick: () => onRecord(data.center.id, true) }));
  data.related.forEach((r, i) => {
    el.append(node("record", recX, leftY[i], recW, recH, [truncate(recordTitle(r.id, r.title), 34), r.date + (r.relations.length ? " · " + truncate(r.relations.join(", "), 22) : "")],
      { title: `${recordTitle(r.id, r.title)}: ${r.relations.join(", ")}`, key: "record:" + r.id, onclick: () => onRecord(r.id, false) }));
  });
  shownModules.forEach((m, i) => {
    el.append(node("module", moduleX, rightY[i], moduleW, moduleH, [truncate(moduleLabel(m.name), 30) + `  ·  ${m.files.length}`],
      { title: `${m.name}: ${m.files.length} files`, key: "module:" + m.name, onclick: () => onModule(m) }));
  });
  if (hiddenModules.length) {
    const files = hiddenModules.flatMap((m) => m.files);
    el.append(node("module more", moduleX, rightY[rows - 1], moduleW, moduleH, [`+ ${hiddenModules.length} more modules  ·  ${files.length}`],
      { title: "More modules", key: "module:" + hiddenModules.length + " more modules", onclick: () => onModule({ name: `${hiddenModules.length} more modules`, files }) }));
  }
  return el;
}
