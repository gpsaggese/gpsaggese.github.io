import { api, el, errorBox, initDrawer, setTitles, spinner } from "./dom.js";
import { loadGlossary } from "./terms.js";
import { renderDecisions } from "./record.js";
import { renderAsk } from "./ask.js";
import { renderEvaluation } from "./evaluation.js";
import { renderGaps } from "./gaps.js";

const TABS = [["decisions", "Decisions"], ["ask", "Ask"], ["evaluation", "Evaluation"], ["gaps", "Documentation gaps"]];
let meta = null;

async function route() {
  const parts = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  const tab = TABS.some((t) => t[0] === parts[0]) ? parts[0] : "decisions";
  document.querySelectorAll("nav button").forEach((b) => {
    b.setAttribute("aria-selected", String(b.dataset.tab === tab));
    b.classList.toggle("on", b.dataset.tab === tab);
  });
  const root = document.getElementById("view");
  try {
    if (!meta) {
      root.replaceChildren(spinner("Loading…"));
      let records;
      [meta, records] = await Promise.all([api("/api/meta"), api("/api/records"), loadGlossary()]);
      setTitles(new Map(records.map((r) => [r.id, r.title])));
      document.getElementById("subtitle").textContent = `eclipse-edc/Connector @ ${meta.sha} · 10 decision records · ${meta.chat_model}`;
    }
    if (tab === "decisions") await renderDecisions(root, { id: parts[1], step: parts[2] });
    else if (tab === "ask") renderAsk(root, meta);
    else if (tab === "evaluation") await renderEvaluation(root);
    else await renderGaps(root);
  } catch (e) {
    root.replaceChildren(errorBox("Could not load: " + e.message));
  }
}

initDrawer();
document.querySelector("nav").replaceChildren(...TABS.map(([key, label]) => el("button", {
  role: "tab", "data-tab": key, text: label, onclick: () => { location.hash = `#/${key}`; }})));
window.addEventListener("hashchange", () => { route(); if (!/^#\/decisions\//.test(location.hash)) window.scrollTo(0, 0); });
route();
