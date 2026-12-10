// Shared helpers. Every piece of text from the server goes in through textContent, never innerHTML,
// so record text or model output can't inject markup.

export function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) if (kid !== null && kid !== undefined && kid !== false) n.append(kid);
  return n;
}

const SVG = "http://www.w3.org/2000/svg";
export function svg(tag, props = {}, ...kids) {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") n.setAttribute("class", v);
    else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  for (const kid of kids.flat(Infinity)) if (kid !== null && kid !== undefined && kid !== false) n.append(kid);
  return n;
}

export async function api(path, body) {
  const res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

export const short = (id) => (id.includes("/") ? id.split("/").pop() : id);
export const plural = (n, word, many) => `${n} ${n === 1 ? word : many || word + "s"}`;
export const num = (n) => n.toLocaleString("en-US");
export const pct = (x) => (x === null || x === undefined ? "–" : Math.round(x * 100) + "%");
export const truncate = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);
export const isRecordId = (id) => /^\d{4}-\d{2}-\d{2}-/.test(id);

export function spinner(text) {
  return el("div", { class: "card" }, el("span", { class: "spin" }), text);
}
export function errorBox(message) {
  return el("div", { class: "err", text: message });
}
export function badge(text, kind = "plain", title) {
  return el("span", { class: "badge " + kind, text, title });
}
export function callout(...kids) {
  return el("div", { class: "callout" }, ...kids);
}

export function currentStep() {
  const m = location.hash.match(/^#\/decisions\/[^/]+\/(\w+)/);
  return m ? m[1] : "parse";
}
export function goto(hash) {
  if (location.hash === hash) window.dispatchEvent(new HashChangeEvent("hashchange"));
  else location.hash = hash;
}
export function recordLink(id, label) {
  return el("button", { class: "chip rec", title: id, text: label || id, onclick: () => goto(`#/decisions/${id}/${currentStep()}`) });
}

// Readable names for decision records, so a citation says what the record is about, not just its ID.
let titles = new Map();
export const setTitles = (map) => { titles = map; };
export const titleOf = (id) => titles.get(id);

// A citation or file name that opens the source in the side drawer.
export function chip(id, { find = "", known = true, label } = {}) {
  const text = label || (isRecordId(id) && titles.get(id)) || short(id);
  if (!known) return el("span", { class: "chip bad", title: "Cited, but not in the context the model was given", text });
  return el("button", { class: "chip " + (isRecordId(id) ? "rec" : "file"), title: id, text, onclick: () => openSource(id, find) });
}

// ---- side drawer ----------------------------------------------------------------------------------------
let drawer;
export function initDrawer() {
  drawer = { root: document.getElementById("drawer"), title: document.getElementById("dtitle"), body: document.getElementById("dbody") };
  document.getElementById("dclose").addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });
}
export function closeDrawer() { drawer.root.hidden = true; }

function codeBlock(text, startLine, highlight) {
  return el("div", { class: "code" }, text.split("\n").map((line, i) =>
    el("div", { class: "cl" + (highlight && highlight(line) ? " hit" : "") }, el("span", { class: "ln", text: startLine + i }), el("span", { text: line }))));
}

export async function openSource(id, find = "") {
  drawer.root.hidden = false;
  drawer.title.textContent = short(id);
  drawer.body.replaceChildren(spinner("Loading…"));
  try {
    const s = await api("/api/source?id=" + encodeURIComponent(id) + (find ? "&find=" + encodeURIComponent(find) : ""));
    if (s.type === "record") {
      const score = s.score.stale === null ? "no linked code, so no staleness score" : `staleness ${s.score.stale}`;
      drawer.title.textContent = s.title;
      drawer.body.replaceChildren(
        el("p", { class: "note", text: `${s.id} · ${s.date} · ${score}` }),
        el("button", { class: "btn small", text: "Open in the Decisions view", onclick: () => { closeDrawer(); goto(`#/decisions/${s.id}/parse`); } }),
        ...["decision", "rationale", "approach"].filter((f) => s.fields[f]).flatMap((f) => [el("h3", { text: f[0].toUpperCase() + f.slice(1) }), el("div", { class: "prose", text: s.fields[f] })]));
    } else {
      const more = el("div");
      const body = [
        el("p", { class: "note", text: s.id }),
        s.governed_by.length ? el("p", {}, "Governed by: ", s.governed_by.map((g) => chip(g))) : el("p", { class: "note", text: "No decision links to this file." }),
        more];
      if (s.snippet) {
        const sn = s.snippet;
        more.append(el("p", { class: "note", text: sn.found ? `Lines ${sn.start_line}–${sn.end_line} of ${sn.total_lines}, where ${find} is declared.` : `${find} isn't declared in this file. Lines ${sn.start_line}–${sn.end_line} of ${sn.total_lines}.` }),
          codeBlock(sn.text, sn.start_line, (l) => l.includes(find)),
          el("button", { class: "btn small", text: "Show the whole file", onclick: () => openSource(id) }));
      } else {
        more.append(codeBlock(s.text, 1));
      }
      drawer.body.replaceChildren(...body);
    }
  } catch (e) {
    drawer.body.replaceChildren(errorBox(e.message));
  }
  drawer.root.scrollTop = 0;
  document.getElementById("dclose").focus();
}
