"use strict";

const root = document.getElementById("view");
const refresh = document.getElementById("refresh");
const pageSize = 50, maxPageSize = 200;
const views = {
  sessions: ["Sessions", "Read conversations, inspect captured model calls, and browse a user’s wiki."],
  overview: ["Overview", "Review activity, token use, and reported costs in the local files."],
  traces: ["Traces", "Inspect recorded spans, timing, and trace status."],
  logs: ["Logs", "Search the application log by message or severity."],
};
const state = {
  view: "sessions", user: "", session: "", pane: "transcript", wikiSelection: {},
  userSearch: "", userLimit: pageSize, sessionLimit: pageSize, window: "all",
  traces: { search: "", status: "", limit: 50 }, logs: { search: "", level: "", limit: 50 },
};
let currentView, currentDetail, traceRequest;
const numbers = new Intl.NumberFormat("en-IN");
const dates = new Intl.DateTimeFormat("en-IN", { timeZone: "Asia/Kolkata", day: "numeric", month: "short", year: "numeric" });
const clocks = new Intl.DateTimeFormat("en-IN", { timeZone: "Asia/Kolkata", hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
const date = (v) => (v ? dates.format(new Date(v)) : "Date unavailable");
const clock = (v) => (v ? clocks.format(new Date(v)) : "");
const dateTime = (v) => (v ? `${date(v)} · ${clock(v)} IST` : "Date unavailable");
const count = (v) => numbers.format(v ?? 0);
const formatCost = (v) => (v == null ? "Unavailable" : "$" + v.toFixed(4));
const formatPercent = (v) => (v == null ? "Unavailable" : (v * 100).toFixed(1) + "%");
const formatMs = (v) => (v == null ? "Unavailable" : count(Math.round(v)) + " ms");
const costValue = (r, e) => (r != null ? formatCost(r) : e == null ? "Unavailable" : formatCost(e) + " estimated");
const costDescription = (i) => `Cost this month ${costValue(i.monthly_cost_usd, i.monthly_estimated_cost_usd)} · Cumulative ${costValue(i.cumulative_cost_usd, i.cumulative_estimated_cost_usd)}`;
const plural = (n, w) => `${count(n)} ${w}${n === 1 ? "" : "s"}`;
const sessionTitle = (r) => (r.version == null ? "Session" : `Session v${r.version}`);
const ownerName = (o) => o.display_name || o.username || o.user_id;
const jsonText = (v) => { if (v === undefined) return "undefined"; try { return JSON.stringify(v, null, 2); } catch { return String(v); } };
const privateStatus = {
  forbidden: "Open private views from a loopback or Tailscale dashboard URL.",
  trace_missing: "The local trace file is unavailable.",
  session_missing: "This saved session is no longer available.",
  capture_missing: "This request capture is no longer available.",
  missing: "No wiki database was found in local storage.",
  empty: "This user has no saved wiki pages.",
  wiki_disabled: "Wiki memory is disabled.",
  unsupported_user: "Wiki data is available for direct Telegram users.",
  user_missing: "This user has no local sessions.",
  page_missing: "This wiki page is no longer available.",
  wiki_changed: "The wiki changed. Reload its pages to continue.",
  unavailable: "The local data could not be read.",
};
const roleLabels = { user: "User", model: "Blacki", system: "System", tool: "Tool" };
const responseFields = [
  ["finish_reason", "Finish reason", String], ["model_version", "Model version", String],
  ["interrupted", "Interrupted", (v) => (v ? "Yes" : "No")], ["turn_complete", "Turn complete", (v) => (v ? "Yes" : "No")],
  ["partial", "Partial", (v) => (v ? "Yes" : "No")], ["error_code", "Error code", String],
];

function el(tag, classes = "", value, ...children) {
  const node = document.createElement(tag);
  if (classes) node.className = classes;
  if (value !== undefined && value !== null) node.textContent = value;
  if (children.length) node.append(...children);
  return node;
}

function appendAll(parent, items, renderItem) {
  for (const item of items) parent.append(renderItem(item));
  return parent;
}

function action(label, classes, onClick, ...children) {
  const node = el("button", classes, label, ...children);
  node.type = "button";
  node.addEventListener("click", onClick);
  return node;
}

const labelControl = (label, control) => el("label", "field-label", label, control);
const searchField = (value, placeholder) => Object.assign(el("input", "field"), { type: "search", maxLength: 128, value, placeholder });
const options = (items, selected) => {
  const node = el("select", "field");
  items.forEach(([v, l]) => node.append(new Option(l, v, false, v === selected)));
  return node;
};
const notice = (value, role = "") => { const n = el("p", "empty", value); if (role) n.setAttribute("role", role); return n; };
const warnings = (parent, data) => { for (const w of data.warnings ?? []) parent.append(el("p", "warning", w)); };
const error = (target) => target.replaceChildren(notice("Couldn’t read the local data. Try refreshing the dashboard.", "alert"));
const dateNode = (value, full = false) => { const n = el("time", "", full ? dateTime(value) : clock(value)); if (value) n.dateTime = value; return n; };
const facts = (items, classes, itemClass = "") => el("dl", classes, null, ...items.map(([l, v]) => el("div", itemClass, null, el("dt", "", l), el("dd", "", v))));
const reportBox = (heading, ...children) => el("div", "report", null, el("h2", "", heading), ...children);
const nextController = (prev, parent) => { prev?.abort(); const c = new AbortController(); return [c, AbortSignal.any([parent, c.signal])]; };
const hiddenSpan = (classes, text) => { const s = el("span", classes, text); s.setAttribute("aria-hidden", "true"); return s; };

async function api(endpoint, params, signal) {
  const response = await fetch(`/dashboard/api/${endpoint}?${new URLSearchParams(params)}`, { signal, cache: "no-store" });
  if (response.status === 403) return { status: "forbidden" };
  if (!response.ok) throw new Error(`Local response ${response.status}`);
  const data = await response.json();
  signal.throwIfAborted();
  return data;
}

async function loadVisibleRange(endpoint, params, limit, signal) {
  const result = await api(endpoint, { ...params, offset: 0, limit: Math.min(limit, maxPageSize) }, signal);
  while (result.items.length < Math.min(limit, result.total)) {
    const offset = result.items.length;
    const next = await api(endpoint, { ...params, offset, limit: Math.min(limit - offset, maxPageSize) }, signal);
    if (!next.items.length) break;
    result.items.push(...next.items);
    result.total = next.total;
  }
  return result;
}

async function renderSessions(signal) {
  const rail = el("aside", "session-rail"), panel = el("div", "inspector");
  const users = await loadVisibleRange("users", { search: state.userSearch }, state.userLimit, signal);
  root.replaceChildren(el("div", "workbench", null, rail, panel));
  const listedUsers = [...users.items];

  const search = searchField(state.userSearch, "Name or ID");
  const apply = Object.assign(el("button", "control", "Find"), { type: "submit" });
  const searchForm = el("form", "owner-search", null, labelControl("Find user", search), apply);
  searchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    Object.assign(state, { userSearch: search.value.trim(), user: "", session: "", userLimit: pageSize, sessionLimit: pageSize, wikiSelection: {} });
    render();
  });
  rail.append(searchForm);
  if (!listedUsers.length) {
    panel.append(notice(state.userSearch ? "No users match this search." : "No local ADK sessions are available."));
    return warnings(panel, users);
  }

  const chooser = options([], ""), totalLabel = el("span"), list = el("div", "session-list");
  let sessionPage, sessionRows = [], selectedOwner;

  function setUserOptions() {
    const entries = listedUsers.map((u) => [u.user_id, ownerName(u)]);
    const visible = listedUsers.some((u) => u.user_id === state.user);
    if (!visible) entries.unshift(["", "Choose a user"]);
    const next = options(entries, visible ? state.user : "");
    if (!visible) next.options[0].disabled = true;
    chooser.replaceChildren(...next.options);
    chooser.value = visible ? state.user : "";
  }

  function ownerMore(offset) {
    const button = action("More users", "control more", async () => {
      button.disabled = true;
      try {
        const result = await api("users", { search: state.userSearch, offset, limit: pageSize }, signal);
        listedUsers.push(...result.items);
        state.userLimit = Math.max(state.userLimit, listedUsers.length);
        setUserOptions();
        if (!selectedOwner && chooser.value) await loadSessions();
        if (offset + result.items.length < result.total) button.replaceWith(ownerMore(offset + result.items.length));
        else button.remove();
      } catch (reason) {
        if (reason.name !== "AbortError") button.textContent = "Retry loading users";
        button.disabled = false;
      }
    });
    return button;
  }

  if (!state.user) state.user = listedUsers[0].user_id;
  setUserOptions();
  const ownerCost = el("p", "rail-note");
  rail.append(labelControl("User", chooser), ownerCost);
  if (listedUsers.length < users.total) rail.append(ownerMore(listedUsers.length));
  const more = Object.assign(action("More sessions", "control more", () => loadSessions(true)), { hidden: true });
  const railWarnings = el("div");
  rail.append(el("div", "rail-head", null, el("h2", "", "Session history"), totalLabel), list, more, railWarnings, el("p", "rail-note", "Telegram /reset keeps older sessions. Times shown in IST."));

  async function loadSessions(append = false) {
    let detailSignal;
    [currentDetail, detailSignal] = nextController(currentDetail, signal);
    const offset = append ? sessionRows.length : 0;
    selectedOwner = listedUsers.find((u) => u.user_id === state.user);
    if (!selectedOwner) {
      ownerCost.textContent = "";
      list.replaceChildren();
      return panel.replaceChildren(notice("The selected user is outside the loaded results. Choose a user to continue."));
    }
    ownerCost.textContent = costDescription(selectedOwner);
    if (!append) { list.replaceChildren(notice("Reading sessions…", "status")); panel.replaceChildren(); }
    more.disabled = true;
    try {
      const params = { user_id: state.user };
      sessionPage = append ? await api("sessions", { ...params, offset, limit: pageSize }, detailSignal) : await loadVisibleRange("sessions", params, state.sessionLimit, detailSignal);
      sessionRows = append ? [...sessionRows, ...sessionPage.items] : sessionPage.items;
      state.sessionLimit = Math.max(state.sessionLimit, sessionRows.length);
      if (!state.session) state.session = sessionRows[0]?.session_id || "";
      renderRail();
      await renderDetail(detailSignal);
    } catch (reason) {
      if (reason.name !== "AbortError") error(list);
    } finally { more.disabled = false; }
  }

  function renderRail() {
    totalLabel.textContent = plural(sessionPage.total, "session");
    list.replaceChildren();
    for (const row of sessionRows) {
      const title = el("span", "key-title", sessionTitle(row));
      if (row.is_current) title.append(el("span", "current-label", "Current"));
      const key = action("", "session-key", () => {
        state.session = row.session_id;
        renderRail();
        list.querySelector("[aria-current]")?.focus({ preventScroll: true });
        selectDetail();
      }, title, el("span", "key-meta", `${date(row.updated_at)} · ${plural(row.message_count, "message")}`));
      if (row.session_id === state.session) key.setAttribute("aria-current", "true");
      list.append(key);
    }
    more.hidden = sessionRows.length >= sessionPage.total;
    if (!sessionRows.length) list.append(notice("No sessions for this user."));
    railWarnings.replaceChildren();
    warnings(railWarnings, sessionPage);
  }

  chooser.addEventListener("change", () => {
    Object.assign(state, { user: chooser.value, session: "", sessionLimit: pageSize, wikiSelection: {} });
    more.hidden = true;
    loadSessions();
  });

  function selectDetail() {
    let detailSignal;
    [currentDetail, detailSignal] = nextController(currentDetail, signal);
    return renderDetail(detailSignal);
  }

  async function renderDetail(detailSignal) {
    const row = sessionRows.find((i) => i.session_id === state.session);
    if (!row) {
      return panel.replaceChildren(notice(state.session
        ? "The selected session is outside the loaded history. Choose a session to continue."
        : "Select a session to read its transcript."));
    }
    const line = el("div", "session-line", null,
      el("div", "", null, el("h2", "", sessionTitle(row)), el("p", "", "Last active " + dateTime(row.updated_at)), el("p", "", costDescription(row))),
      facts([["Messages", count(row.message_count)], ["Invocations", count(row.invocation_count)], ["Tokens", count(row.tokens)]], "session-facts"));
    const tabs = el("nav", "detail-tabs");
    tabs.setAttribute("aria-label", "Session and user details");
    for (const [id, text] of [["transcript", "Transcript"], ["wiki", "User wiki"]]) {
      const tab = action(text, "", () => { state.pane = id; selectDetail(); panel.querySelector("[aria-current]")?.focus({ preventScroll: true }); });
      if (id === state.pane) tab.setAttribute("aria-current", "true");
      tabs.append(tab);
    }
    const body = el("div", "inspector-body", null, notice(state.pane === "wiki" ? "Reading the user wiki…" : "Reading the transcript…", "status"));
    panel.replaceChildren(el("div", "session-heading", null, line, tabs), body);
    try {
      if (state.pane === "wiki") await renderWiki(body, selectedOwner, state.wikiSelection, detailSignal);
      else {
        const params = { user_id: state.user, session_id: state.session };
        renderTranscript(body, await api("session", params, detailSignal), params, detailSignal);
      }
    } catch (reason) { if (reason.name !== "AbortError") error(body); }
  }

  await loadSessions();
}

function requestContext(params, signal) {
  const subtitle = el("span", "context-subtitle", "Inspect the recorded request, response, and tool calls");
  const contents = el("div", "context-body");
  const context = el("details", "context", null,
    el("summary", "", null, hiddenSpan("context-mark"), el("span", "context-title", "Model call inspector", subtitle), hiddenSpan("caret")),
    contents);
  let loading;
  context.addEventListener("toggle", () => {
    loading?.abort();
    if (!context.open) return contents.replaceChildren();
    let openSignal;
    [loading, openSignal] = nextController(loading, signal);
    loadCaptures(contents, subtitle, params, openSignal);
  });
  return context;
}

async function loadCaptures(contents, subtitle, params, signal) {
  contents.replaceChildren(notice("Reading request captures…", "status"));
  try {
    const first = await api("context", params, signal);
    if (first.status !== "available" || !first.items.length) {
      contents.replaceChildren(el("p", "help", privateStatus[first.status] || "The local traces have no recorded system prompt for this session."));
      if (first.limited_scan) contents.append(el("p", "warning", "The scan skipped some trace records."));
      return;
    }
    const captures = [...first.items], captureBody = el("div", "capture-body");
    subtitle.textContent = plural(first.total, "captured model request");
    const label = (c, i) => `${dateTime(c.timestamp)} · Request ${first.total - i}`;
    const request = options(captures.map((c, i) => [String(i), label(c, i)]), "0");
    let selectedSection = "prompt", detailRequest, nextOffset = captures.length;

    async function showCapture() {
      let captureSignal;
      [detailRequest, captureSignal] = nextController(detailRequest, signal);
      const sel = captures[Number(request.value)];
      captureBody.replaceChildren(notice("Reading model context…", "status"));
      try {
        const res = await api("context", { ...params, trace_id: sel.trace_id, span_id: sel.span_id }, captureSignal);
        if (res.status === "available") renderCapture(captureBody, res.capture, selectedSection, (s) => { selectedSection = s; });
        else captureBody.replaceChildren(notice(privateStatus[res.status]));
      } catch (reason) { if (reason.name !== "AbortError") error(captureBody); }
    }

    const more = action("More captured requests", "control more", async () => {
      more.disabled = true;
      try {
        const next = await api("context", { ...params, offset: nextOffset }, signal);
        if (next.status !== "available") { more.textContent = privateStatus[next.status] || "Captures unavailable"; return; }
        const keys = new Set(captures.map((c) => c.trace_id + c.span_id));
        for (const item of next.items) {
          if (keys.has(item.trace_id + item.span_id)) continue;
          request.append(new Option(label(item, captures.length), String(captures.length)));
          captures.push(item);
        }
        nextOffset += next.items.length;
        more.hidden = nextOffset >= next.total || !next.items.length;
      } catch (reason) { if (reason.name !== "AbortError") more.textContent = "Retry loading requests"; }
      finally { more.disabled = false; }
    });
    more.hidden = nextOffset >= first.total;
    contents.replaceChildren(labelControl("Captured model request", request), more, captureBody,
      el("p", "help", "Captured trace text may already be incomplete. The dashboard filters credential patterns."));
    if (first.limited_scan) contents.append(el("p", "warning", "The scan skipped some trace records."));
    request.addEventListener("change", showCapture);
    await showCapture();
  } catch (reason) { if (reason.name !== "AbortError") error(contents); }
}

function renderTranscript(body, transcript, params, signal) {
  body.replaceChildren(requestContext(params, signal), el("div", "thread-title", null, el("h3", "", "Conversation"), el("span", "", "Oldest first")));
  if (!transcript.messages.length) body.append(notice("This session has no saved conversation events."));
  else body.append(appendAll(el("ol", "message-list"), transcript.messages, renderMessage));
  warnings(body, transcript);
}

const captureBlock = (label, text) => el("div", "capture-block", null, el("span", "capture-label", label), el("pre", "prompt", text));

function capturePart(part) {
  const type = part?.type;
  if (type === "text" || type === "thought") {
    const node = el("p", type === "thought" ? "message-text capture-thought" : "message-text", part.text);
    if (type === "thought") node.prepend(el("span", "capture-label", "Reasoning"));
    return node;
  }
  if (type === "function_call") return captureBlock("Function call · " + (part.name || "unnamed"), jsonText(part.args));
  if (type === "function_response") return captureBlock("Function result · " + (part.name || "unnamed"), jsonText(part.response));
  if (type === "inline_data") return el("p", "help", "Inline data · " + (part.mime_type || "unknown type"));
  if (type === "file_data") return el("p", "help", "File data · " + (part.mime_type || "unknown type") + (part.file_uri ? " · " + part.file_uri : ""));
  const keys = Array.isArray(part?.keys) ? part.keys.join(", ") : "";
  return el("p", "help", keys ? "Unsupported part · " + keys : "Unsupported part");
}

function captureMessages(output, messages) {
  if (!messages?.length) return output.append(el("p", "help", "This request did not record any conversation messages."));
  output.append(appendAll(el("ol", "capture-messages"), messages, (m) => {
    const item = el("li", "capture-message", null,
      el("div", "capture-message-head", null, el("b", "", roleLabels[m.role] || m.role || "Message"), el("span", "", plural(m.parts?.length ?? 0, "part"))));
    appendAll(item, m.parts ?? [], capturePart);
    if (!m.parts?.length && m.text) item.append(el("p", "message-text", m.text));
    return item;
  }));
}

function captureResponse(output, response) {
  if (!response) return output.append(el("p", "help", "This request did not record a model response."));
  const metadata = responseFields.filter(([k]) => response[k] != null).map(([k, l, f]) => [l, f(response[k])]);
  if (response.error_message) metadata.push(["Error", response.error_message]);
  if (metadata.length) output.append(facts(metadata, "capture-facts"));
  if (response.parts?.length) appendAll(output, response.parts, capturePart);
  else output.append(el("p", "help", "The response did not include any content parts."));
  if (response.usage && Object.keys(response.usage).length) {
    output.append(el("h4", "capture-subhead", "Token usage"), facts(
      Object.entries(response.usage).map(([k, v]) => [k.replaceAll("_", " "), typeof v === "object" && v !== null ? jsonText(v) : String(v)]),
      "capture-facts"));
  }
}

function captureToolCalls(output, calls) {
  if (!calls?.length) return output.append(el("p", "help", "This response did not call any tools."));
  output.append(appendAll(el("ol", "tool-call-list"), calls, (c) => {
    const meta = [c.status, c.duration_ms == null ? null : formatMs(c.duration_ms)].filter(Boolean).join(" · ");
    return el("li", "tool-call", null,
      el("div", "tool-call-head", null, el("b", "", c.name || "Unnamed tool"), el("span", "", meta || "No result recorded")),
      captureBlock("Arguments", jsonText(c.args ?? {})),
      c.response != null ? captureBlock("Result", jsonText(c.response)) : el("p", "help", "No tool result was recorded."));
  }));
}

function renderCapture(container, capture, selectedSection, onSelect) {
  const controls = el("nav", "detail-tabs capture-tabs"), output = el("div", "capture-output"), buttons = new Map();
  controls.setAttribute("aria-label", "Captured model call sections");
  const tools = capture.tools ?? [], messages = capture.messages ?? [], toolCalls = capture.tool_calls ?? [];
  const sections = [
    ["prompt", "System prompt"], ["tools", `Tools (${count(tools.length)})`], ["messages", `Messages sent (${count(messages.length)})`],
    ["response", "Response"], ["tool_calls", `Tool calls (${count(toolCalls.length)})`], ["raw", "Raw span"],
  ];

  function showSection(section) {
    onSelect(section);
    for (const [id, btn] of buttons) id === section ? btn.setAttribute("aria-current", "true") : btn.removeAttribute("aria-current");
    output.replaceChildren();
    if (section === "prompt") output.append(el("pre", "prompt", capture.system_prompt));
    else if (section === "tools") {
      if (tools.length) output.append(appendAll(el("div", "tool-list"), tools, (t) => el("details", "tool", null, el("summary", "", t.name, hiddenSpan("caret")), el("p", "message-text", t.description))));
      else output.append(el("p", "help", "This request did not record tool descriptions."));
      if (capture.partial_tools) output.append(el("p", "warning", "Some tool declarations were missing or could not be read."));
    } else if (section === "messages") captureMessages(output, messages);
    else if (section === "response") captureResponse(output, capture.response);
    else if (section === "tool_calls") captureToolCalls(output, toolCalls);
    else if (capture.raw_span) output.append(el("pre", "prompt", capture.raw_span), el("p", "help", "This is the model-call span as it is stored in blacki-traces.log, with JSON attributes decoded."));
    else output.append(el("p", "help", "This model call has no recorded span."));
  }

  for (const [id, label] of sections) { const b = action(label, "", () => showSection(id)); buttons.set(id, b); controls.append(b); }
  container.replaceChildren(...(capture.model ? [el("p", "help", capture.model)] : []), controls, output);
  showSection(sections.some(([id]) => id === selectedSection) ? selectedSection : "prompt");
}

function renderMessage(m) {
  const isText = typeof m.text === "string";
  const role = isText ? (m.role === "human" ? "human" : "model") : "meta";
  const labels = { human: "User", model: "Blacki", meta: m.type === "tool" ? "Tool event" : "Attachment" };
  const content = isText ? m.text : m.type === "tool" ? `${m.name} · ${m.status}` : m.mime_type;
  return el("li", `message ${role}`, null,
    hiddenSpan("message-icon", { human: "U", model: "B", meta: "·" }[role]),
    el("div", "", null, el("div", "message-head", null, el("b", "", labels[role]), dateNode(m.timestamp)), el("p", "message-text", content)));
}

async function renderWiki(container, owner, selection, signal, pageFocus = false) {
  const data = await api("wiki", { user_id: owner.user_id, ...selection }, signal);
  const wiki = el("div", "wiki", null, el("h3", "", "User wiki"), el("p", "muted", ownerName(owner)));
  let pageRequest;
  function changePage(nextSelection) {
    let pageSignal;
    [pageRequest, pageSignal] = nextController(pageRequest, signal);
    state.wikiSelection = nextSelection;
    renderWiki(container, owner, nextSelection, pageSignal, true).catch((r) => { if (r.name !== "AbortError") error(container); });
  }
  if (data.status !== "available") {
    wiki.append(el("p", "help", privateStatus[data.status] || "Wiki data is unavailable."));
    if (["page_missing", "wiki_changed"].includes(data.status)) wiki.append(action("Reload wiki pages", "control", () => changePage({})));
    return container.replaceChildren(wiki);
  }
  const offset = selection.offset || 0, pages = el("nav", "wiki-pages"), nav = el("div", "pagination");
  pages.setAttribute("aria-label", "Wiki pages");
  data.pages.forEach((path, i) => {
    const page = offset + i, btn = action(path, "page-key", () => changePage({ page, offset, revision: data.revision }));
    if (page === data.page) btn.setAttribute("aria-current", "page");
    pages.append(btn);
  });
  if (offset > 0) nav.append(action("Previous pages", "control", () => changePage({ offset: Math.max(0, offset - 50), revision: data.revision })));
  if (data.more_pages) nav.append(action("More pages", "control", () => changePage({ offset: offset + 50, revision: data.revision })));
  pages.append(nav);
  const reader = el("div", "wiki-page", null,
    el("h4", "", data.selected.path),
    el("p", "muted", `${plural(data.selected.chars, "character")} · updated ${dateTime(data.selected.updated_at)}`),
    el("pre", "wiki-markdown", data.selected.markdown));
  wiki.append(el("div", "wiki-split", null, pages, reader));
  container.replaceChildren(wiki);
  if (pageFocus) pages.querySelector("[aria-current]")?.focus();
}

function chart(activity) {
  const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg");
  for (const [k, v] of [["class", "chart"], ["role", "img"], ["preserveAspectRatio", "none"],
    ["aria-label", `Message count by time bucket: ${activity.map((b) => count(b.messages)).join(", ")}`],
    ["viewBox", `0 0 ${activity.length * 10} 110`]]) svg.setAttribute(k, v);
  const max = Math.max(1, ...activity.map((b) => b.messages));
  activity.forEach((b, i) => {
    const bar = document.createElementNS(ns, "rect"), h = b.messages / max * 103, title = document.createElementNS(ns, "title");
    for (const [k, v] of [["x", i * 10], ["width", 8], ["y", 110 - h], ["height", h]]) bar.setAttribute(k, String(v));
    title.textContent = `${dateTime(b.timestamp)} · ${plural(b.messages, "message")}`;
    bar.append(title);
    svg.append(bar);
  });
  return svg;
}

async function renderOverview(signal) {
  const picker = options([["all", "All local activity"], ["24h", "Last 24 hours"], ["7d", "Last 7 days"], ["30d", "Last 30 days"]], state.window);
  picker.addEventListener("change", () => { state.window = picker.value; render(); });
  root.replaceChildren(el("div", "report-toolbar", null, labelControl("Time window", picker)), notice("Reading activity…", "status"));
  const data = await api("overview", { window: state.window }, signal), s = data.stats;
  root.lastChild.remove();
  const actNodes = data.activity?.some((b) => b.messages > 0)
    ? [chart(data.activity), el("div", "chart-caption", null, el("span", "", date(data.activity[0].timestamp)), el("span", "", date(data.activity.at(-1).timestamp)))]
    : [el("p", "muted", "No messages in this time window.")];
  root.append(
    facts([["Sessions", count(s.sessions)], ["Messages", count(s.messages)], ["Traces", count(s.traces)], ["Tokens", count(s.tokens)]], "metrics", "metric"),
    reportBox("Conversation activity", ...actNodes),
    reportBox("Usage and health", facts([
      ["Active users", count(s.users)], ["Average trace latency", formatMs(s.avg_latency_ms)],
      ["95th-percentile trace latency", formatMs(s.p95_latency_ms)], ["Request error rate", formatPercent(s.error_rate)],
      ["Trace errors", count(s.trace_errors)], ["Reported model cost", formatCost(s.cost?.window_usd)],
      ["Estimated model cost", formatCost(s.cost?.estimated_window_usd)], ["Log errors", count(s.log_errors)],
      ["Monthly model cost", costValue(s.monthly_cost_usd, s.monthly_estimated_cost_usd)],
      ["Cumulative model cost", costValue(s.cumulative_cost_usd, s.cumulative_estimated_cost_usd)],
      ["Average monthly cost per user", formatCost(s.average_user_monthly_cost_usd)],
      ["Provider-reported cost coverage", formatPercent(s.cost_coverage)],
    ], "report-stats")),
    reportBox("Local sources", facts([
      ["Application log records", count(s.log_records)], ["Trace spans", count(s.trace_spans)], ["Conversation requests", count(s.requests)],
    ], "report-stats")),
  );
  warnings(root, data);
}

function filterBar(view, signal, update) {
  const isTraces = view === "traces", field = isTraces ? "status" : "level";
  const search = searchField(state[view].search, isTraces ? "Find a trace" : "Find a log entry");
  const values = isTraces ? ["OK", "ERROR", "UNSET"] : ["INFO", "WARN", "ERROR", "FATAL", "DEBUG"];
  const picker = options([["", "All"], ...values.map((v) => [v, v])], state[view][field]);
  const submit = Object.assign(el("button", "control", "Apply filters"), { type: "submit" });
  const toolbar = el("form", "report-toolbar", null, labelControl("Search", search), labelControl(isTraces ? "Status" : "Level", picker), submit);
  toolbar.addEventListener("submit", (e) => {
    e.preventDefault();
    if (signal.aborted) return;
    state[view] = { search: search.value.trim(), [field]: picker.value, limit: 50 };
    update();
  });
  return toolbar;
}

async function renderRecords(view, signal) {
  const target = el("div"), detail = el("div", "trace-detail");
  let request;
  async function update() {
    let localSignal;
    [request, localSignal] = nextController(request, signal);
    target.replaceChildren(notice("Reading local records…", "status"));
    detail.replaceChildren();
    try {
      const data = await api(view, state[view], localSignal);
      target.replaceChildren(el("p", "result-count", `Showing ${count(data.items.length)} of ${count(data.total)} matching records`));
      if (!data.items.length) target.append(notice("No records match these filters."));
      for (const entry of data.items) {
        target.append(view === "logs" ? renderLog(entry) : action("", "trace-link", () => openTrace(detail, entry.trace_id, localSignal),
          el("strong", "", entry.name), el("span", "", `${entry.status} · ${plural(entry.span_count, "span")}`),
          el("span", "", `${dateTime(entry.start_time)} · ${formatMs(entry.duration_ms)}`)));
      }
      if (data.items.length < data.total && state[view].limit < 200) {
        target.append(action("Show more records", "control more", () => { state[view].limit = Math.min(state[view].limit + 50, 200); update(); }));
      }
      warnings(target, data);
    } catch (reason) { if (reason.name !== "AbortError") error(target); }
  }
  root.replaceChildren(filterBar(view, signal, update), detail, target);
  await update();
}

function renderLog(entry) {
  const level = el("span", "level", entry.level || "LOG");
  if (["ERROR", "FATAL"].includes(entry.level)) level.setAttribute("data-error", "");
  const msg = typeof entry.message === "string" ? entry.message : "Structured log entry";
  const body = el("div", "entry-body", null, el("p", "muted", entry.logger), el("p", "message-text", msg));
  const fields = entry.attributes || entry.fields || entry.metadata || entry.context;
  if (fields) body.append(el("pre", "prompt", JSON.stringify(fields, null, 2)));
  return el("details", "log-entry", null,
    el("summary", "", null, level, el("strong", "", msg.length > 150 ? `${msg.slice(0, 149)}…` : msg), dateNode(entry.timestamp, true)), body);
}

async function openTrace(target, id, signal) {
  let traceSignal;
  [traceRequest, traceSignal] = nextController(traceRequest, signal);
  target.replaceChildren(notice("Reading trace spans…", "status"));
  try {
    const trace = await api("trace", { trace_id: id }, traceSignal), ids = new Set(trace.spans.map((s) => s.span_id));
    const list = appendAll(el("ul", "trace-rows"), trace.spans, (span) => {
      const body = el("div", "entry-body", null, el("p", "muted", span.span_id),
        el("p", "muted", `${dateTime(span.start_time)} · Cost ${costValue(span.cost_usd, span.estimated_cost_usd)}`));
      if (Object.keys(span.attributes || {}).length) body.append(el("pre", "prompt", JSON.stringify(span.attributes, null, 2)));
      if (span.events?.length) body.append(el("pre", "prompt", JSON.stringify(span.events, null, 2)));
      return el("li", ids.has(span.parent_span_id) ? "trace-child" : "", null,
        el("details", "log-entry", null, el("summary", "", null, el("strong", "", span.name), el("span", "level", `${span.status} · ${formatMs(span.duration_ms)}`)), body));
    });
    const report = reportBox(trace.name,
      el("p", "help", `${trace.status} · ${dateTime(trace.start_time)} · ${plural(trace.span_count, "span")}`),
      el("p", "help", `Trace ${trace.trace_id} · Cost ${costValue(trace.cost_usd, trace.estimated_cost_usd)}`),
      list, action("Close trace", "control", () => target.replaceChildren()));
    report.firstChild.tabIndex = -1;
    warnings(report, trace);
    target.replaceChildren(report);
    report.firstChild.focus();
  } catch (reason) { if (reason.name !== "AbortError") error(target); }
}

async function render() {
  currentView?.abort();
  currentDetail?.abort();
  const controller = new AbortController();
  currentView = controller;
  const hash = location.hash.slice(1);
  if (Object.hasOwn(views, hash)) state.view = hash;
  const view = state.view, [title, description] = views[view];
  document.getElementById("view-title").textContent = title;
  document.getElementById("view-description").textContent = description;
  for (const link of document.querySelectorAll(".main-nav a")) {
    link.hash === `#${view}` ? link.setAttribute("aria-current", "page") : link.removeAttribute("aria-current");
  }
  refresh.disabled = true;
  root.setAttribute("aria-busy", "true");
  root.replaceChildren(notice("Reading local files…", "status"));
  try {
    if (view === "sessions") await renderSessions(controller.signal);
    else if (view === "overview") await renderOverview(controller.signal);
    else await renderRecords(view, controller.signal);
    controller.signal.throwIfAborted();
    document.getElementById("last-updated").textContent = `Updated ${clock(new Date())} IST`;
  } catch (reason) {
    if (reason.name !== "AbortError") error(root);
  } finally {
    if (currentView === controller) { refresh.disabled = false; root.setAttribute("aria-busy", "false"); }
  }
}

window.addEventListener("hashchange", () => { if (location.hash !== "#main") render(); });
refresh.addEventListener("click", render);
const theme = document.getElementById("theme-toggle");
theme.addEventListener("click", () => {
  const light = document.documentElement.dataset.theme !== "light";
  document.documentElement.dataset.theme = light ? "light" : "blacki";
  theme.setAttribute("aria-pressed", String(light));
});
const autoRefresh = document.getElementById("auto-refresh");
window.setInterval(() => {
  if (!autoRefresh.checked || document.hidden || refresh.disabled || window.scrollY > 80) return;
  if (root.contains(document.activeElement) || root.querySelector("details[open], .trace-rows")) return;
  if (state.view === "sessions" && state.pane === "wiki") return;
  render();
}, 60_000);
render();
