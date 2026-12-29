"use strict";

// The key in use; empty when signed out.
let apiKey = "";
let refreshTimer = null;
let activeReputation = null;
let buyerMarket = null;

const REFRESH_MS = 5000;
const byId = (id) => document.getElementById(id);

// Session storage keeps the key across a reload of this tab only: closing the
// tab drops it, and a second tab can hold another account.
const KEY_NAME = "noesis-key";
const savedKey = {
  // A browser that blocks storage still signs in, until the next reload.
  read() { try { return sessionStorage.getItem(KEY_NAME) ?? ""; } catch { return ""; } },
  write(key) { try { sessionStorage.setItem(KEY_NAME, key); } catch { /* Not saved. */ } },
  clear() { try { sessionStorage.removeItem(KEY_NAME); } catch { /* Not saved. */ } },
};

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
// The API sends a rate and its count; people read "27 of 30" faster.
const formatPart = (rate, count) =>
  rate === null || !count ? "—" : `${formatCount(Math.round(rate * count))} of ${formatCount(count)}`;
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
// The result and its evidence come first, so they show without scrolling.
const CONTRACT_COLUMNS = [
  ["Contract", (row) => row.contract_id],
  ["Provider", (row) => row.seller_id],
  ["Result", (row) => resultLabel(row)],
];
const QOS_COLUMNS = [
  ["On time", (row) => formatPart(row.qos_latency_rate, row.qos_n_requests), true],
  ["Quality checks", (row) => formatPart(row.qos_quality_rate, row.qos_n_canaries), true],
];
// "Answered" counts answers of any speed: a late one can still break the promise.
const DELIVERY_COLUMNS = [
  ["Promised", (row) => `${formatShare(row.r_min)} in ${formatSeconds(row.l_max)}`, true],
  ["Tasks used", (row) => `${formatCount(row.buyer_tasks_started)} of ${formatCount(row.n_tasks)}`, true],
  ["Answered", (row) => formatCount(row.buyer_tasks_succeeded), true],
  ["No answer", (row) => formatCount(row.buyer_tasks_finished - row.buyer_tasks_succeeded), true],
  ["Price", (row) => formatPrice(row.price), true],
  ["Tier", (row) => row.c_level],
  ["Round", (row) => row.round_id, true],
];
const BANK_COLUMN = ["Bank", (row) =>
  row.qos_bank_version === "demo-v1" ? "Scripted demo" : (row.qos_bank_version ?? "—")];

const RESULTS = {
  PENDING: ["Ready to use", "neutral"],
  ACTIVE: ["In progress", "neutral"],
  CLOSED: ["Finished", "neutral"],
  PASSED: ["Passed", "passed"],
  FAILED: ["Failed", "failed"],
  INSUFFICIENT: ["Not enough data", "neutral"],
};

function resultLabel(row) {
  let [text, kind] = RESULTS[row.state] ?? [row.state, "neutral"];
  // Every task is done, so only the verdict is still missing.
  if (row.state === "ACTIVE" && row.buyer_tasks_finished >= row.n_tasks) text = "Being checked";
  const label = document.createElement("span");
  label.className = `state-label is-${kind}`;
  label.textContent = text;
  return label;
}

// Say in plain words what the verdict means and which numbers decided it.
function describeResult(row) {
  if (row.qos_verdict === null) return null;
  const reasons = row.qos_reason ?? "";
  const evidence = [];
  if (row.qos_latency_rate !== null && row.qos_n_requests) {
    evidence.push(`${formatPart(row.qos_latency_rate, row.qos_n_requests)} answers arrived within ${formatSeconds(row.l_max)}. The promise was ${formatShare(row.r_min)}.`);
  }
  if (row.qos_quality_rate !== null && row.qos_n_canaries) {
    evidence.push(`${formatPart(row.qos_quality_rate, row.qos_n_canaries)} hidden quality checks were correct.`);
  }
  let title;
  if (row.qos_verdict === "PASSED") {
    title = `Passed: no breach found for ${row.seller_id}.`;
  } else if (row.qos_verdict === "FAILED") {
    const causes = [];
    if (reasons.includes("LATENCY_BELOW_PROMISE")) causes.push("too few answers arrived in time");
    if (reasons.includes("QUALITY_BELOW_PROMISE")) causes.push("too many answers were wrong");
    title = `Failed: ${row.seller_id} missed its promise${causes.length ? `, because ${causes.join(" and ")}` : ""}.`;
  } else {
    title = reasons.includes("CHECKER_UNHEALTHY")
      ? "No verdict: our own checks had a problem."
      : "No verdict: too few answers to judge.";
  }
  return { title, evidence: evidence.join(" ") };
}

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
      const value = getText(row);
      if (value instanceof Node) cell.append(value);
      else cell.textContent = value;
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

// ############################################################################
// Seller reputation
// ############################################################################

const STATE_LABELS = { eligible: "Eligible", probation: "Probation", blocked: "Blocked" };
const formatState = (state) => Object.hasOwn(STATE_LABELS, state) ? STATE_LABELS[state] : state;
const formatScore = (score) => score.toFixed(3);
const formatOptionalId = (id) => id === null ? "—" : formatCount(id);
const formatEventTime = (value) => new Date(value).toLocaleString("en-US", {
  month: "short", day: "numeric", hour: "numeric", minute: "2-digit", second: "2-digit",
});

function stateLabel(state) {
  const label = document.createElement("span");
  label.className = "state-label";
  if (Object.hasOwn(STATE_LABELS, state)) label.classList.add(`is-${state}`);
  label.textContent = formatState(state);
  return label;
}

function scoreMeter(seller, threshold) {
  const score = document.createElement("span");
  score.className = "score-meter";
  const meter = document.createElement("meter");
  meter.min = 0;
  meter.max = 1;
  meter.low = threshold;
  meter.high = 1;
  meter.optimum = 1;
  meter.value = seller.score;
  meter.classList.add(`is-${seller.state}`);
  // The visible numeric score conveys the same information to assistive tech.
  meter.setAttribute("aria-hidden", "true");
  const value = document.createElement("strong");
  value.textContent = formatScore(seller.score);
  score.append(meter, value);
  return score;
}

function recoveryStatus(seller, policy) {
  if (seller.state === "blocked") {
    if (seller.cooldown_ticks_remaining === null) return "No scheduled return";
    const ticks = seller.cooldown_ticks_remaining;
    return ticks === 0 ? "Recovery on next auction" : `Probation in ${formatCount(ticks)} ${ticks === 1 ? "tick" : "ticks"}`;
  }
  if (seller.state === "probation") {
    return `${seller.probation_passes} of ${policy.probation_passes_required} passes · 1 contract/tick`;
  }
  return "Full eligibility";
}

function eventOutcome(event) {
  if (event.verdict === "PASSED") return "Passed";
  if (event.verdict === "FAILED") return "Failed";
  if (event.contract_id !== null) return "Contract update";
  return event.state_before === "blocked" && event.state_after === "probation"
    ? "Cooldown complete" : "State update";
}

const REPUTATION_EVENT_COLUMNS = [
  ["Time", (row) => formatEventTime(row.created_at)],
  ["Auction tick", (row) => formatOptionalId(row.auction_tick), true],
  ["Outcome", eventOutcome],
  ["Contract", (row) => formatOptionalId(row.contract_id), true],
  ["Score change", (row) => `${formatScore(row.rho_before)} → ${formatScore(row.rho_after)}`, true],
  ["Eligibility", (row) => row.state_before === row.state_after
    ? stateLabel(row.state_after)
    : `${formatState(row.state_before)} → ${formatState(row.state_after)}`],
];

function renderReputation(policy) {
  activeReputation = policy;
  const counts = { eligible: 0, probation: 0, blocked: 0 };
  for (const seller of policy.sellers) counts[seller.state] += 1;
  byId("reputation-overview").textContent =
    `Tick ${formatCount(policy.auction_tick)} · ${counts.eligible} eligible · ${counts.probation} probation · ${counts.blocked} blocked`;
  byId("reputation-rules").textContent =
    `Below ${formatScore(policy.threshold)}, sellers are blocked for ${policy.cooldown_ticks} auction ticks. After cooldown, ${policy.probation_passes_required} consecutive passes restore full eligibility.`;
  renderTable(byId("seller-reputations"), [
    ["Provider", (row) => row.provider_name],
    ["Score (0–1)", (row) => scoreMeter(row, policy.threshold)],
    ["Eligibility", (row) => stateLabel(row.state)],
    ["Next step", (row) => recoveryStatus(row, policy)],
  ], policy.sellers, "No sellers have been registered.");

  const select = byId("reputation-seller");
  const selected = select.value;
  const options = policy.sellers.map((seller) => [seller.seller_id, seller.provider_name]);
  // Do not recreate a focused selector or reset a choice during a refresh.
  if (JSON.stringify([...select.options].map((option) => [option.value, option.text])) !== JSON.stringify(options)) {
    select.replaceChildren(...options.map(([id, name]) => new Option(name, id)));
    const saved = policy.sellers.find((seller) => seller.seller_id === selected);
    const defaultSeller = policy.sellers.find((seller) => seller.history.length > 0) ?? policy.sellers[0];
    select.value = (saved ?? defaultSeller)?.seller_id ?? "";
  }
  select.disabled = options.length === 0;
  renderReputationHistory();
}

function selectedReputationSeller() {
  return activeReputation?.sellers.find((seller) => seller.seller_id === byId("reputation-seller").value);
}

function renderReputationHistory() {
  if (!activeReputation) return;
  const seller = selectedReputationSeller();
  const history = seller?.history ?? [];
  const canvas = byId("reputation-chart");
  byId("reputation-threshold").textContent = `Blocking threshold ${formatScore(activeReputation.threshold)}`;
  byId("reputation-current-score").textContent = seller ? `Current score ${formatScore(seller.score)}` : "";
  byId("reputation-chart-label").textContent = seller ? `${seller.provider_name} · score history` : "Score history";
  canvas.hidden = history.length === 0;
  const empty = byId("reputation-chart-empty");
  empty.hidden = history.length > 0;
  empty.textContent = seller ? "No reputation updates recorded for this seller yet." : "No sellers have been registered.";
  byId("reputation-chart-note").textContent = history.length > 0
    ? "Events are spaced in recorded order. Exact times and auction ticks are in the table below."
    : "";
  renderTable(byId("reputation-events"), REPUTATION_EVENT_COLUMNS, history, "Completed verdicts and cooldown transitions will appear here.");
  byId("reputation-history-note").textContent = seller?.history_truncated
    ? `Showing the latest ${activeReputation.history_limit} reputation events for this seller.`
    : history.length ? `${formatCount(history.length)} recorded ${history.length === 1 ? "event" : "events"}. Newest first.` : "";
  drawReputationChart();
}

function drawReputationChart() {
  const seller = selectedReputationSeller();
  if (!seller || seller.history.length === 0) return;
  const canvas = byId("reputation-chart");
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const scale = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.scale(scale, scale);
  const style = getComputedStyle(canvas);
  const color = (name) => style.getPropertyValue(name).trim();
  const colors = { eligible: color("--reputation-eligible"), probation: color("--reputation-probation"), blocked: color("--breach") };
  const margin = { top: 14, right: 16, bottom: 28, left: 46 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  if (plotWidth <= 0 || plotHeight <= 0) return;
  const history = [...seller.history].reverse();
  const first = history[0];
  const points = [
    { score: first.rho_before, state: first.state_before },
    ...history.map((event) => ({ score: event.rho_after, state: event.state_after })),
  ];
  const x = (index) => margin.left + index * plotWidth / (points.length - 1);
  const y = (score) => margin.top + (1 - score) * plotHeight;
  ctx.font = '12px "Plus Jakarta Sans", sans-serif';
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  const grid = [0, 0.25, 0.5, 0.75, 1];
  for (const tick of grid) {
    ctx.strokeStyle = color("--hairline");
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(margin.left, y(tick)); ctx.lineTo(width - margin.right, y(tick)); ctx.stroke();
    ctx.fillStyle = color("--muted");
    ctx.fillText(tick.toFixed(2), margin.left - 10, y(tick));
  }
  ctx.strokeStyle = color("--reputation-threshold");
  ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(margin.left, y(activeReputation.threshold)); ctx.lineTo(width - margin.right, y(activeReputation.threshold)); ctx.stroke();
  ctx.setLineDash([]);
  // A step line holds the score until a new reputation event is recorded.
  ctx.strokeStyle = color("--seller");
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(x(0), y(points[0].score));
  for (let i = 1; i < points.length; i++) {
    ctx.lineTo(x(i), y(points[i - 1].score));
    ctx.lineTo(x(i), y(points[i].score));
  }
  ctx.stroke();
  points.forEach((point, i) => {
    ctx.fillStyle = colors[point.state] ?? color("--ink");
    ctx.beginPath(); ctx.arc(x(i), y(point.score), i === points.length - 1 ? 5 : 3.5, 0, 2 * Math.PI); ctx.fill();
  });
  ctx.fillStyle = color("--muted");
  ctx.textAlign = "left";
  ctx.fillText("Earlier", margin.left, height - 10);
  ctx.textAlign = "right";
  ctx.fillText("Latest", width - margin.right, height - 10);
  canvas.setAttribute("aria-label", `${seller.provider_name} reputation across ${history.length} events, from ${formatScore(first.rho_before)} to ${formatScore(points.at(-1).score)}. Current state ${formatState(seller.state)}. See the event table for exact values.`);
}

// ############################################################################
// Operations
// ############################################################################

// A service is late after missing several of its 5-second health checks.
const STALE_HEALTH_MS = 30000;
const SERVICE_LABELS = { gateway: "Gateway", order_api: "Order API" };
const formatLatency = (value) =>
  value === null ? "—" : `${formatCount(Math.round(value))} ms`;
// Dollars arrive as exact decimal strings.
const formatDollars = (value) => value === null ? "—" : `$${priceFormat.format(Number(value))}`;
const formatOptionalTime = (value) => value === null ? "Never" : formatEventTime(value);
const formatStatus = (value) => value.toLowerCase().replaceAll("_", " ");

const PROVIDER_COLUMNS = [
  ["Provider", (row) => row.provider_name],
  ["Calls", (row) => formatCount(row.calls), true],
  // Only the provider's own failures count against it.
  ["Success", (row) => {
    const graded = row.succeeded + row.timeouts + row.provider_errors;
    return graded === 0 ? "—" : `${Number((100 * row.succeeded / graded).toFixed(1))}%`;
  }, true],
  ["Median latency", (row) => formatLatency(row.median_latency_ms), true],
  ["Timeouts", (row) => formatCount(row.timeouts), true],
  ["Provider errors", (row) => formatCount(row.provider_errors), true],
  ["Other errors", (row) => formatCount(row.other_errors), true],
  ["Wrong provider", (row) => formatCount(row.mismatched_attribution), true],
  ["Unnamed provider", (row) => formatCount(row.missing_attribution), true],
  ["Last call", (row) => formatOptionalTime(row.last_call_at)],
];
const USAGE_COLUMNS = [
  ["Buyer", (row) => row.buyer_id ?? "Monitoring canaries"],
  ["Requests", (row) => formatCount(row.requests), true],
  ["Actual", (row) => formatDollars(row.actual_usd), true],
  ["Held", (row) => formatDollars(row.held_usd), true],
  ["Unknown charges", (row) => formatCount(row.unknown_charges), true],
];
const EVENT_COLUMNS = [
  ["Time", (row) => formatEventTime(row.created_at)],
  ["Event", (row) => {
    // The page calls an ask a sell offer everywhere.
    const name = row.event === "ask" ? "offer" : formatStatus(row.event);
    return row.probe_id === null ? name : `canary ${name}`;
  }],
  ["Status", (row) => formatStatus(row.status)],
  ["Buyer", (row) => row.buyer_id ?? "—"],
  ["Bid", (row) => row.bid_order_id ?? "—"],
  ["Offer", (row) => row.ask_order_id ?? "—"],
  ["Round", (row) => row.round_id ?? "—"],
  ["Contract", (row) => row.contract_id ?? "—"],
  ["Request", (row) => row.request_id ?? "—"],
  ["Held", (row) => formatDollars(row.reserved_usd), true],
  ["Charged", (row) => formatDollars(row.actual_usd), true],
];
const TRACE_COLUMNS = [
  ...EVENT_COLUMNS.slice(0, 3),
  ["Reference", (row) => {
    if (row.event === "bid") return `Bid ${row.bid_order_id}`;
    if (row.event === "ask") return `Offer ${row.ask_order_id}`;
    if (row.event === "round") return `Round ${row.round_id}`;
    if (row.request_id !== null) return `Request ${row.request_id}`;
    return `Contract ${row.contract_id}`;
  }],
  ["Contracted provider", (row) => row.pinned_provider ?? "—"],
  ["Served by", (row) => row.actual_provider ?? "—"],
  ["Latency", (row) => formatLatency(row.latency_ms), true],
  ...EVENT_COLUMNS.slice(-2),
];

function findWarnings(pilot, total, committed) {
  const warnings = [];
  const { limits } = pilot;
  if (total.overrun) {
    warnings.push("A charge exceeded its per-call cap. New requests are stopped.");
  } else if (total.requests >= limits.global_requests) {
    warnings.push("The global request limit is reached. New requests are stopped.");
  } else if (committed + Number(limits.call_usd) > Number(limits.global_usd)) {
    warnings.push("The global spend cap is reached. New requests are stopped.");
  } else if (committed >= 0.8 * Number(limits.global_usd)) {
    warnings.push("At least 80% of the global spend cap is used or held.");
  }
  if (total.unknown_charges > 0) {
    warnings.push(`Calls with no reported charge, held at the full per-call cap: ${formatCount(total.unknown_charges)}.`);
  }
  if (total.mismatches > 0) {
    warnings.push(`Calls that did not confirm the contracted provider: ${formatCount(total.mismatches)}.`);
  }
  for (const service of Object.keys(SERVICE_LABELS)) {
    const row = pilot.health.find((item) => item.service === service);
    if (row === undefined || new Date(pilot.now) - new Date(row.last_ok_at) > STALE_HEALTH_MS) {
      warnings.push(`${SERVICE_LABELS[service]} has no recent health check.`);
    }
  }
  return warnings;
}

function renderWarnings(warnings) {
  const target = byId("ops-warnings");
  const texts = warnings.length ? warnings : ["No operational warnings."];
  // Rewrite only on a change, so screen readers do not repeat the list.
  if (JSON.stringify([...target.children].map((item) => item.textContent)) === JSON.stringify(texts)) return;
  target.replaceChildren(...texts.map((text) => {
    const item = document.createElement("li");
    item.textContent = text;
    item.classList.toggle("clear", warnings.length === 0);
    return item;
  }));
}

function renderTraceOptions(view) {
  const select = byId("ops-contract");
  const selected = select.value;
  const options = view.contracts.map((row) => [
    String(row.contract_id), `Contract ${row.contract_id} · ${row.buyer_account_id} · ${row.seller_id}`,
  ]);
  if (JSON.stringify([...select.options].map((option) => [option.value, option.text])) !== JSON.stringify(options)) {
    select.replaceChildren(...options.map(([id, name]) => new Option(name, id)));
    select.value = options.some(([id]) => id === selected) ? selected : (options[0]?.[0] ?? "");
  }
  select.disabled = options.length === 0;
}

function renderTrace(pilot) {
  renderTable(byId("ops-trace"), TRACE_COLUMNS, pilot.trace,
    "Select a contract to follow it from bid to response.");
}

function renderOperations(view, pilot) {
  const { limits, market } = pilot;
  const total = pilot.usage.find((row) => row.is_total === 1);
  const committed = Number(total.actual_usd) + Number(total.held_usd);
  renderWarnings(findWarnings(pilot, total, committed));
  const texts = {
    "ops-matched": formatCount(market.matched_n_tasks),
    "ops-demand": formatCount(market.demand_n_tasks),
    "ops-waiting": formatCount(market.waiting_n_tasks),
    "ops-supply": formatCount(market.supply_n_tasks),
    "ops-last-round": formatOptionalTime(market.last_cleared_at),
    "ops-last-trade": market.last_trade_round_id === null ? "None"
      : `${formatCount(market.last_matched_n_tasks)} tasks at ${formatPrice(market.last_price)}`,
    "ops-contracts": pilot.contracts.length === 0 ? "None"
      : pilot.contracts.map((row) => `${formatCount(row.count)} ${formatStatus(row.state)}`).join(" · "),
    "ops-committed": formatDollars(committed),
    "ops-cap": `used or held of the ${formatDollars(limits.global_usd)} cap.`,
    "ops-actual": formatDollars(total.actual_usd),
    "ops-held": formatDollars(total.held_usd),
    "ops-requests": `${formatCount(total.requests)} of ${formatCount(limits.global_requests)}`,
    "ops-traffic": limits.paid ? "Paid OpenRouter" : "Scripted, no real charges",
    "ops-monitoring": !view.qos_enabled ? "Off"
      : pilot.banks.length === 0 ? "On, no active canary bank"
      : pilot.banks.map((row) => `Bank ${row.bank_version} (${formatCount(row.canaries)} canaries)`).join(" · "),
  };
  for (const [id, text] of Object.entries(texts)) byId(id).textContent = text;
  const meter = byId("ops-spend-meter");
  meter.max = Number(limits.global_usd);
  meter.value = committed;
  renderTable(byId("ops-providers"), PROVIDER_COLUMNS, pilot.providers, "No sellers have been registered.");
  renderTable(byId("ops-usage"), USAGE_COLUMNS,
    pilot.usage.filter((row) => row.is_total === 0), "No requests yet.");
  renderTable(byId("ops-health"), [
    ["Service", (row) => SERVICE_LABELS[row.service] ?? row.service],
    ["Last successful check", (row) => formatEventTime(row.last_ok_at)],
  ], pilot.health, "No service has reported a health check.");
  renderTable(byId("ops-events"), EVENT_COLUMNS, pilot.events, "No events yet.");
  renderTrace(pilot);
}

// Operators only: a buyer's page never asks for the ledger.
async function refreshOperations(view, key) {
  renderTraceOptions(view);
  const contract = byId("ops-contract").value;
  const pilot = await callApi(`/admin/pilot${contract ? `?contract_id=${contract}` : ""}`, key);
  // Drop an answer for a signed-out key or a contract no longer selected.
  if (key !== apiKey || contract !== byId("ops-contract").value) return;
  renderOperations(view, pilot);
}

function canSend(contract) {
  return ["PENDING", "ACTIVE"].includes(contract.state) &&
    contract.buyer_tasks_started < contract.n_tasks;
}

function renderBuyerDelivery(view) {
  buyerMarket = view;
  byId("buyer-delivery").hidden = !view || view.contracts.length === 0;
  if (byId("buyer-delivery").hidden) return;
  const select = byId("buyer-contract");
  const selected = select.value;
  const options = view.contracts.map((row) => [
    String(row.contract_id), `Contract ${row.contract_id} · Bid ${row.bid_order_id} · ${row.seller_id}`,
  ]);
  if (JSON.stringify([...select.options].map((option) => [option.value, option.text])) !== JSON.stringify(options)) {
    select.replaceChildren(...options.map(([id, name]) => new Option(name, id)));
    const saved = view.contracts.find((row) => String(row.contract_id) === selected);
    select.value = (saved ?? view.contracts.find(canSend) ?? view.contracts[0]).contract_id;
  }
  renderBuyerRequest();
}

function renderBuyerRequest() {
  const id = byId("buyer-contract").value;
  const row = buyerMarket.contracts.find((contract) => String(contract.contract_id) === id);
  const remaining = row.n_tasks - row.buyer_tasks_started;
  const outstanding = row.buyer_tasks_started - row.buyer_tasks_finished;
  byId("delivery-progress").textContent = [
    `${remaining} of ${row.n_tasks} tasks remaining`,
    `${row.buyer_tasks_succeeded} answered`,
    `${row.buyer_tasks_finished - row.buyer_tasks_succeeded} without an answer`,
    `${outstanding} in progress`,
  ].join(" · ");
  const result = describeResult(row);
  const box = byId("contract-result");
  box.hidden = result === null;
  box.className = `result is-${(RESULTS[row.qos_verdict] ?? [])[1] ?? "neutral"}`;
  byId("contract-result-title").textContent = result?.title ?? "";
  byId("contract-result-evidence").textContent = result?.evidence ?? "";
  byId("buyer-example").hidden = !canSend(row);
  const code = canSend(row) ? `import os
from openai import OpenAI

client = OpenAI(
    base_url=${JSON.stringify(buyerMarket.gateway_url)},
    api_key=os.environ["NOESIS_BUYER_KEY"],
    max_retries=0,
)
response = client.chat.completions.create(
    model=${JSON.stringify(row.model_id)},
    messages=[{"role": "user", "content": "Explain binary search."}],
    extra_headers={"X-Noesis-Contract": "${id}"},
)
print(response.choices[0].message.content)` : "";
  if (byId("buyer-code").textContent !== code) {
    byId("buyer-code").textContent = code;
    byId("copy-status").textContent = "";
  }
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
    if (view.reputation) renderReputation(view.reputation);
  } else {
    renderTable(
      byId("own-bids"),
      BID_COLUMNS,
      view.bids,
      "You have no buy orders yet.",
    );
  }
  renderClearingScreen(view);
  renderBuyerDelivery(isOperator ? null : view);
  byId("contracts-title").textContent = isOperator
    ? "Every contract."
    : "Your contracts.";
  const showQoS = view.qos_enabled || view.contracts.some((row) => row.qos_verdict !== null);
  const columns = showQoS
    ? [...CONTRACT_COLUMNS, ...QOS_COLUMNS, ...DELIVERY_COLUMNS, BANK_COLUMN]
    : [...CONTRACT_COLUMNS, ...DELIVERY_COLUMNS];
  renderTable(
    byId("contracts"),
    isOperator ? withBuyer(columns, "buyer_account_id") : columns,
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
  revealCurrentNavLink();
  if (current.hash === "#reputation") drawReputationChart();
}

// Keep the selected step visible in the horizontal mobile navigation.
function revealCurrentNavLink() {
  const nav = document.querySelector(".rail nav");
  const link = nav.querySelector("a[aria-current]");
  if (!link || nav.scrollWidth <= nav.clientWidth) return;
  const bounds = nav.getBoundingClientRect();
  const active = link.getBoundingClientRect();
  if (active.right > bounds.right) nav.scrollLeft += active.right - bounds.right;
  else if (active.left < bounds.left) nav.scrollLeft += active.left - bounds.left;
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
    const error = new Error(
      content?.error?.message ?? `The server answered ${response.status}.`,
    );
    error.status = response.status;
    throw error;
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
    if (view.account.kind === "operator") await refreshOperations(view, key);
    if (key !== apiKey) return;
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

// Check the key with the server, then open the market with it.
async function signIn(key) {
  const view = await callApi("/market", key);
  apiKey = key;
  savedKey.write(key);
  renderMarket(view);
  byId("welcome").hidden = true;
  byId("market").hidden = false;
  byId("session").hidden = false;
  showScreen();
  refresh();
}

// After a reload, continue with the key this tab already used.
async function resumeSession() {
  const key = savedKey.read();
  if (key === "") return;
  // Hide the form meanwhile, so it does not flash on every reload.
  byId("welcome").hidden = true;
  try {
    await signIn(key);
  } catch (error) {
    byId("welcome").hidden = false;
    if (error.status === 401 || error.status === 403) {
      savedKey.clear();
      byId("sign-in-message").textContent = "Your key no longer works. Sign in again.";
    } else {
      byId("sign-in-message").textContent = `${error.message} Reload to try again.`;
    }
  }
}

function connectSignIn() {
  const form = byId("sign-in");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const key = form.elements.key.value.trim();
    byId("sign-in-message").textContent = "";
    try {
      await signIn(key);
      form.reset();
    } catch (error) {
      byId("sign-in-message").textContent = error.message;
    }
  });
  byId("buyer-contract").addEventListener("change", renderBuyerRequest);
  byId("copy-request").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(byId("buyer-code").textContent);
      byId("copy-status").textContent = "Copied";
    } catch {
      byId("copy-status").textContent = "Select the code and copy it manually.";
    }
  });
  // Reloading without the key drops everything shown with it.
  byId("sign-out").addEventListener("click", () => {
    savedKey.clear();
    location.reload();
  });
}

byId("reputation-seller").addEventListener("change", renderReputationHistory);
byId("ops-contract").addEventListener("change", refresh);
new ResizeObserver(drawReputationChart).observe(byId("reputation-chart"));
connectSignIn();
connectOrderForm(byId("bid-form"), "/bids", "Buy order", readBid);
connectOrderForm(byId("ask-form"), "/asks", "Sell offer", readAsk);
byId("bid-form").addEventListener("input", renderPreview);
window.addEventListener("resize", revealCurrentNavLink);
window.addEventListener("hashchange", () => {
  if (apiKey !== "") showScreen();
});
renderPreview();
resumeSession();
