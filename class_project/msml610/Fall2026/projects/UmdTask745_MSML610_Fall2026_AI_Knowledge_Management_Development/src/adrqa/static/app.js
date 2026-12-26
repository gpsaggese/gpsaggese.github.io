import { api, el, errorBox, initDrawer, setTitles, spinner, announce } from "./dom.js";
import { loadGlossary } from "./terms.js";
import { renderDecisions } from "./record.js";
import { renderAsk } from "./ask.js";
import { renderEvaluation } from "./evaluation.js";
import { renderGaps } from "./gaps.js";

const TABS = [["decisions", "Decisions"], ["ask", "Ask"], ["evaluation", "Evaluation"], ["gaps", "Documentation gaps"]];
let initialData;
let routeToken = 0;

function loadInitialData() {
  if (!initialData) {
    initialData = Promise.all([api("/api/meta"), api("/api/records"), loadGlossary()])
      .then(([meta, records]) => {
        setTitles(new Map(records.map((r) => [r.id, r.title])));
        const n = records.length;
        document.getElementById("snapshot").textContent = "Commit " + meta.sha;
        document.getElementById("record-count").textContent = n + " decision record" + (n === 1 ? "" : "s");
        document.getElementById("model-label").textContent = meta.chat_model;
        return { meta, records };
      }).catch((error) => { initialData = undefined; throw error; });
  }
  return initialData;
}

async function route() {
  const token = ++routeToken;
  const parts = location.hash.replace(/^#\/?/, "").split("/").map((part) => {
    try { return decodeURIComponent(part); } catch { return part; }
  });
  const tab = TABS.some((t) => t[0] === parts[0]) ? parts[0] : "decisions";
  document.querySelectorAll("#sections a").forEach((b) => {
    if (b.dataset.tab === tab) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
    b.classList.toggle("on", b.dataset.tab === tab);
  });
  const root = document.getElementById("view");
  const active = document.activeElement;
  const restore = root.contains(active) && active.dataset.focusKey;
  // Route-local DOM prevents late responses from replacing a newer view.
  const panel = el("div", { class: "view-panel view-" + tab });
  const content = el("div", {}, spinner("Loading."));
  if (tab !== "decisions") {
    const title = { ask: "Ask a design question", evaluation: "Evaluation", gaps: "Documentation gaps" }[tab];
    panel.append(el("div", { class: "page-intro" }, el("h2", { text: title })));
  }
  panel.append(content);
  root.replaceChildren(panel);
  try {
    const { meta, records } = await loadInitialData();
    if (token !== routeToken) return;
    if (tab === "decisions") await renderDecisions(content, { id: parts[1], step: parts[2] }, meta, records);
    else if (tab === "ask") renderAsk(content, meta);
    else if (tab === "evaluation") await renderEvaluation(content);
    else await renderGaps(content);
    if (token !== routeToken) return;
    if (restore) {
      const target = [...panel.querySelectorAll("[data-focus-key]")].find((n) => n.dataset.focusKey === restore);
      if (target && document.activeElement === document.body) target.focus({ preventScroll: true });
    }
    announce(TABS.find(([id]) => id === tab)[1] + " loaded.");
  } catch (e) {
    if (token === routeToken) content.replaceChildren(errorBox("Could not load: " + e.message, route));
  }
}

initDrawer();
const theme = document.getElementById("theme");
let appearance = "light";
try { appearance = localStorage.getItem("adrqa-appearance") || "light"; } catch {}
if (!["light", "dark", "system"].includes(appearance)) appearance = "light";
theme.value = appearance;
document.documentElement.dataset.theme = appearance;
theme.addEventListener("change", () => {
  document.documentElement.dataset.theme = theme.value;
  try { localStorage.setItem("adrqa-appearance", theme.value); } catch {}
});
const destinations = { decisions: "Prepare evidence", ask: "Query the evidence", evaluation: "Compare results", gaps: "Inspect link coverage" };
const navGroup = (title, tabs) => el("div", { class: "nav-group" },
  el("span", { class: "nav-group-label", text: title }),
  tabs.map(([key, label]) => el("a", { href: "#/" + key, "data-tab": key },
    el("span", { class: "nav-title", text: label }), el("span", { class: "nav-purpose", text: destinations[key] }))));
document.querySelector("#sections").replaceChildren(navGroup("Workflow", TABS.slice(0, 2)), navGroup("Review", TABS.slice(2)));
document.querySelector(".skip-link").addEventListener("click", (event) => {
  event.preventDefault();
  document.getElementById("view").focus();
});
window.addEventListener("hashchange", () => { route(); if (!/^#\/decisions\//.test(location.hash)) window.scrollTo(0, 0); });
route();
