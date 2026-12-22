"use strict";

// The key lives only in this variable: it is gone when the tab reloads.
let apiKey = "";
let refreshTimer = null;

const REFRESH_MS = 5000;
const byId = (id) => document.getElementById(id);

// ############################################################################
// Formatting
// ############################################################################

// Task prices are about 1e-4 USD, so keep significant digits, not cents.
const priceFormat = new Intl.NumberFormat("en-US", {
  maximumSignificantDigits: 6,
});
const formatPrice = (value) =>
  value === null ? "No trade" : `$${priceFormat.format(value)}`;
const formatCount = (value) => value.toLocaleString("en-US");
const formatSeconds = (value) => `${value} s`;
const formatShare = (value) => `${Number((value * 100).toFixed(4))}%`;
const formatMeasuredShare = (value, count) =>
  value === null ? "—" : `${formatShare(value)} (${formatCount(count)})`;
const formatTime = (value) =>
  value === null ? "Running" : new Date(value).toLocaleString("en-US", {
        month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
      });

// ############################################################################
// Tables
// ############################################################################

// Column: [title, function from a row to its text, whether it is a number].
const BID_COLUMNS = [
  ["Order", (row) => row.order_id],
  ["Tasks", (row) => formatCount(row.n_tasks), true],
  ["Minimum tier", (row) => row.c_level_min],
  ["Latency limit", (row) => formatSeconds(row.l_max), true],
  ["Reliability", (row) => formatShare(row.r_min), true],
  ["Maximum price", (row) => formatPrice(row.p_max), true],
  ["Posted", (row) => formatTime(row.submitted_at)],
  [
    "Status",
    (row) =>
      row.round_id === null ? "Waiting for a round" : `In round ${row.round_id}`,
  ],
];
const ASK_COLUMNS = [
  ["Offer", (row) => row.order_id],
  ["Provider", (row) => row.seller_id],
  ["Tasks", (row) => formatCount(row.n_tasks), true],
  ["Remaining", (row) => formatCount(row.remaining_n_tasks), true],
  ["Tier", (row) => row.c_level],
  ["Typical latency", (row) => formatSeconds(row.l_typical), true],
  ["Typical reliability", (row) => formatShare(row.r_typical), true],
  ["Minimum price", (row) => formatPrice(row.p_min), true],
  ["Posted", (row) => formatTime(row.submitted_at)],
  ["Status", (row) => (row.standing ? "In the book" : "Closed")],
];
const ROUND_COLUMNS = [
  ["Round", (row) => row.round_id],
  ["Tier", (row) => row.tier],
  ["Cleared", (row) => formatTime(row.cleared_at)],
  ["Clearing price", (row) => formatPrice(row.clearing_price), true],
  ["Matched", (row) => formatCount(row.matched_n_tasks), true],
  ["Unfilled demand", (row) => formatCount(row.unfilled_bid_n_tasks), true],
  ["Unfilled supply", (row) => formatCount(row.unfilled_ask_n_tasks), true],
];
const CONTRACT_COLUMNS = [
  ["Contract", (row) => row.contract_id],
  ["Round", (row) => row.round_id],
  ["Provider", (row) => row.seller_id],
  ["Tasks", (row) => formatCount(row.n_tasks), true],
  ["Started", (row) => formatCount(row.buyer_tasks_started), true],
  ["Tier", (row) => row.c_level],
  ["Latency limit", (row) => formatSeconds(row.l_max), true],
  ["Reliability", (row) => formatShare(row.r_min), true],
  ["Price", (row) => formatPrice(row.price), true],
  ["State", (row) => row.state.toLowerCase()],
  ["Measured reliability", (row) => formatMeasuredShare(row.qos_latency_rate, row.qos_n_requests), true],
  ["Canary accuracy", (row) => formatMeasuredShare(row.qos_quality_rate, row.qos_n_canaries), true],
  ["Verdict", (row) => row.qos_verdict ?? "Pending evidence"],
  ["Bank", (row) => row.qos_bank_version === "demo-v1" ? "Scripted demo" : (row.qos_bank_version ?? "—")],
];

// The operator sees every buyer, so its tables also name the buyer.
function withBuyer(columns, field) {
  return [columns[0], ["Buyer", (row) => row[field]], ...columns.slice(1)];
}

// Cells use `textContent`: tiers are free text that another user typed.
function renderTable(target, columns, rows, emptyText) {
  if (rows.length === 0) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = emptyText;
    target.replaceChildren(empty);
    return;
  }
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const [title, , isNumber] of columns) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = title;
    cell.classList.toggle("number", Boolean(isNumber));
    head.append(cell);
  }
  const body = table.createTBody();
  for (const row of rows) {
    const line = body.insertRow();
    for (const [, getText, isNumber] of columns) {
      const cell = line.insertCell();
      cell.textContent = getText(row);
      cell.classList.toggle("number", Boolean(isNumber));
    }
  }
  // Keep the horizontal scroll position across refreshes.
  const scroll = target.scrollLeft;
  target.replaceChildren(table);
  target.scrollLeft = scroll;
}

// A full table was cut by the server, so its count is a lower bound.
function formatTotal(view, rows, value) {
  return `${formatCount(value)}${rows.length === view.max_rows ? "+" : ""}`;
}

const sumTasks = (rows) => rows.reduce((sum, row) => sum + row.n_tasks, 0);

function renderSellScreen(view) {
  const waiting = view.bids.filter((row) => row.round_id === null);
  const open = view.asks.filter((row) => row.standing);
  byId("waiting-bids").textContent = formatTotal(view, view.bids, waiting.length);
  byId("waiting-tasks").textContent = formatTotal(
    view, view.bids, sumTasks(waiting));
  byId("open-asks").textContent = formatTotal(view, view.asks, open.length);
  byId("open-ask-tasks").textContent = formatTotal(
    view, view.asks, sumTasks(open));
  renderTable(
    byId("all-bids"),
    withBuyer(BID_COLUMNS, "account_id"),
    view.bids,
    "No buy orders yet.",
  );
  renderTable(byId("asks"), ASK_COLUMNS, view.asks, "No sell offers yet.");
  const select = byId("ask-form").elements.seller_id;
  // Filled once, so that a refresh does not reset the choice.
  if (select.options.length === 0) {
    select.append(...view.seller_ids.map((id) => new Option(id, id)));
  }
}

function renderClearingScreen(view) {
  const last = view.rounds.find((row) => row.cleared_at !== null);
  byId("round-dot").classList.toggle("cleared", last !== undefined);
  byId("round-status").textContent =
    last === undefined ? "Waiting for the first round" : `Round ${last.round_id}`;
  byId("round-price").textContent =
    last === undefined ? "\u2013" : formatPrice(last.clearing_price);
  byId("round-note").textContent =
    last === undefined
      ? "The price appears here once a round has run."
      : `per task in tier ${last.tier}, for ${formatCount(last.matched_n_tasks)} matched tasks.`;
  renderTable(
    byId("rounds"),
    ROUND_COLUMNS,
    view.rounds,
    "No auction round has run yet. Orders wait in the book until one does.",
  );
}

function renderMarket(view) {
  const isOperator = view.account.kind === "operator";
  byId("account-name").textContent = view.account.account_id;
  byId("account-kind").textContent = isOperator
    ? "Operator account"
    : "Buyer account";
  byId("avatar").textContent = view.account.account_id[0].toUpperCase();
  document.body.classList.toggle("operator", isOperator);
  for (const link of document.querySelectorAll(".rail a[data-for]")) {
    link.hidden = link.dataset.for !== view.account.kind;
  }
  if (isOperator) {
    renderSellScreen(view);
  } else {
    renderTable(
      byId("own-bids"),
      BID_COLUMNS,
      view.bids,
      "You have no buy orders yet.",
    );
  }
  renderClearingScreen(view);
  byId("contracts-title").textContent = isOperator
    ? "Every contract."
    : "Your contracts.";
  renderTable(
    byId("contracts"),
    isOperator
      ? withBuyer(CONTRACT_COLUMNS, "buyer_account_id")
      : CONTRACT_COLUMNS,
    view.contracts,
    "No contracts yet. A round creates one for each match.",
  );
}

// Show the screen named in the address, or the first one of the account.
function showScreen() {
  const links = [...document.querySelectorAll(".rail a:not([hidden])")];
  const current =
    links.find((link) => link.hash === location.hash) ?? links[0];
  for (const link of document.querySelectorAll(".rail a")) {
    if (link === current) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  for (const screen of document.querySelectorAll("[data-screen]")) {
    screen.hidden = `#${screen.dataset.screen}` !== current.hash;
  }
  window.scrollTo(0, 0);
}

// Say the bid back in plain words while the buyer types it.
function renderPreview() {
  const bid = readBid(byId("bid-form"));
  byId("preview-tasks").textContent = `${formatCount(bid.n_tasks)} tasks`;
  byId("preview-tier").textContent = `${bid.c_level_min || "Any"} or better`;
  byId("preview-speed").textContent = `Each answer within ${formatSeconds(bid.l_max)}`;
  byId("preview-reliability").textContent =
    `${Number((bid.r_min * 100).toFixed(4))} of 100 answers in time`;
  byId("preview-price").textContent =
    byId("bid-form").elements.p_max.value === ""
      ? "Set the most you would pay for one task."
      : `Up to ${formatPrice(bid.p_max)} per task, ${formatPrice(bid.p_max * bid.n_tasks)} in total.`;
}

// ############################################################################
// API calls
// ############################################################################

async function callApi(path, key, body) {
  const options = { headers: { Authorization: `Bearer ${key}` } };
  if (body !== undefined) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Cannot reach the server.");
  }
  if (!response.ok) {
    // Errors of the API are JSON; those of a proxy in between may not be.
    const content = await response.json().catch(() => null);
    throw new Error(
      content?.error?.message ?? `The server answered ${response.status}.`,
    );
  }
  return response.json();
}

async function refresh() {
  clearTimeout(refreshTimer);
  const key = apiKey;
  let message = "";
  try {
    const view = await callApi("/market", key);
    // Drop an answer that arrives after signing out.
    if (key !== apiKey) return;
    renderMarket(view);
  } catch (error) {
    if (key !== apiKey) return;
    message = `Not up to date: ${error.message} Trying again.`;
  }
  // Write only on a change, so screen readers do not repeat the alert.
  if (byId("stale").textContent !== message) {
    byId("stale").textContent = message;
  }
  clearTimeout(refreshTimer);
  refreshTimer = setTimeout(refresh, REFRESH_MS);
}

// ############################################################################
// Forms
// ############################################################################

function readShare(form, name) {
  // Percent on the page, fraction in the API; rounding drops float noise.
  return Number((Number(form.elements[name].value) / 100).toFixed(8));
}

function readBid(form) {
  const fields = form.elements;
  return {
    n_tasks: Number(fields.n_tasks.value),
    c_level_min: fields.c_level_min.value.trim(),
    l_max: Number(fields.l_max.value),
    r_min: readShare(form, "r_min"),
    p_max: Number(fields.p_max.value),
  };
}

function readAsk(form) {
  const fields = form.elements;
  return {
    seller_id: fields.seller_id.value,
    n_tasks: Number(fields.n_tasks.value),
    c_level: fields.c_level.value.trim(),
    l_typical: Number(fields.l_typical.value),
    r_typical: readShare(form, "r_typical"),
    p_min: Number(fields.p_min.value),
  };
}

function connectOrderForm(form, path, name, readOrder) {
  const button = form.querySelector("button");
  const message = form.querySelector(".message");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    // One click is one order: a second click would post it again.
    button.disabled = true;
    message.className = "message";
    message.textContent = "Sending...";
    const key = apiKey;
    try {
      const receipt = await callApi(path, key, readOrder(form));
      if (key !== apiKey) return;
      message.className = "message done";
      message.textContent = `${name} ${receipt.order_id} placed.`;
      await refresh();
    } catch (error) {
      if (key !== apiKey) return;
      message.className = "message error";
      message.textContent = `${name} not placed. ${error.message}`;
    } finally {
      button.disabled = false;
    }
  });
}

function connectSignIn() {
  const form = byId("sign-in");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const key = form.elements.key.value.trim();
    byId("sign-in-message").textContent = "";
    try {
      const view = await callApi("/market", key);
      apiKey = key;
      form.reset();
      renderMarket(view);
    } catch (error) {
      byId("sign-in-message").textContent = error.message;
      return;
    }
    byId("welcome").hidden = true;
    byId("market").hidden = false;
    byId("session").hidden = false;
    showScreen();
    refreshTimer = setTimeout(refresh, REFRESH_MS);
  });
  // Loading the page again drops the key and everything shown with it.
  byId("sign-out").addEventListener("click", () => location.reload());
}

connectSignIn();
connectOrderForm(byId("bid-form"), "/bids", "Buy order", readBid);
connectOrderForm(byId("ask-form"), "/asks", "Sell offer", readAsk);
byId("bid-form").addEventListener("input", renderPreview);
window.addEventListener("hashchange", () => {
  if (apiKey !== "") showScreen();
});
renderPreview();
