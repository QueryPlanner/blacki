// Blacki Mini App shell: Telegram sign-in, navigation, page loading and UI helpers.
import { RenderContext, h, renderPage, shortDate } from "./render.js";
import { THEMES, applyTheme, localTheme, randomTheme, themeCss } from "./theme.js";

const tg = window.Telegram?.WebApp;
const main = document.getElementById("main");
const topnav = document.getElementById("topnav");
const tabbar = document.getElementById("tabbar");
const toastEl = document.getElementById("toast");
let token = null;
let pages = [];
let theme = localTheme() || { name: "blacki" };
const listeners = {};

applyTheme(theme);

// ---------------------------------------------------------------- api

async function call(method, path, body, refresh = true) {
  const res = await fetch(`/miniapp/api/${path}`, {
    method,
    headers: { "Content-Type": "application/json", ...(token ? { Authorization: `Bearer ${token}` } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  let data = {};
  try { data = await res.json(); } catch { /* empty body */ }
  if (res.status === 401 && path !== "session" && refresh) {
    token = null;
    await signIn();
    return call(method, path, body, false);
  }
  if (res.status === 401 || res.status === 403) {
    // Invalidate older in-flight views too, including a partially loaded Today.
    navigation++;
    token = null;
    pages = [];
    topnav.replaceChildren();
    tabbar.replaceChildren();
    closeSheet();
    showError("Access expired. Reopen Blacki from Telegram.");
  }
  if (!res.ok) throw new Error(data.message || data.error || `Request failed (${res.status})`);
  return data;
}
const api = {
  action: body => call("POST", "action", body),
  control: body => call("POST", "control", body),
};

async function signIn(initial) {
  const initData = tg?.initData || "";
  const body = initData ? { init_data: initData } : { dev: true };
  const result = await call("POST", "session", { ...body, initial });
  token = result.token;
  if (result.dev) document.body.classList.add("dev");
  return result;
}

// ---------------------------------------------------------------- ui helpers

const ui = {
  toast(text) {
    toastEl.textContent = text;
    toastEl.classList.add("on");
    clearTimeout(ui._t);
    ui._t = setTimeout(() => toastEl.classList.remove("on"), 2600);
  },
  confirm(text) {
    return new Promise((resolve) => {
      if (tg?.showConfirm && tg.platform !== "unknown") tg.showConfirm(text, (ok) => resolve(!!ok));
      else resolve(window.confirm(text));
    });
  },
  haptic(kind) {
    try {
      const hf = tg?.HapticFeedback;
      if (!hf) return;
      if (kind === "select") hf.selectionChanged();
      else hf.notificationOccurred(kind);
    } catch { /* not supported */ }
  },
  navigate(pageId) { location.hash = `#page/${pageId}`; },
  openCard(cardId) { location.hash = `#card/${cardId}`; },
  reload() { route(); },
  on(event, fn) { (listeners[event] ||= []).push(fn); },
  emit(event) { (listeners[event] || []).forEach((fn) => fn()); },
};

// ---------------------------------------------------------------- navigation

const PRIMARY = ["today", "health", "food", "training", "foryou"];
function drawNav(current) {
  const link = (p) => h("a", { href: `#page/${p.id}`, "aria-current": p.id === current ? "page" : null }, p.title);
  topnav.replaceChildren(...pages.map(link),
    h("a", { href: "#sources", onclick: e => { e.preventDefault(); openSources(); } }, "Data sources"));
  const primary = PRIMARY.map((id) => pages.find((p) => p.id === id)).filter(Boolean);
  const moreActive = current !== "#control" && !PRIMARY.includes(current);
  const more = h("a", { href: "#more", "aria-current": moreActive ? "page" : null, onclick: (e) => { e.preventDefault(); openMore(); } }, "More");
  tabbar.replaceChildren(...primary.map((p) => { const a = link(p); a.textContent = p.id === "foryou" ? "For you" : p.title; return a; }), more);
}

function openMore() {
  const extra = pages.filter((p) => !PRIMARY.includes(p.id));
  sheet("More", [
    h("div", { class: "rows" }, extra.map((p) => h("a", { class: "row-item link-row", href: `#page/${p.id}`, onclick: () => closeSheet() }, h("i", { class: "key" }), h("div", {}, h("b", {}, p.title), h("small", {}, p.kind === "builtin" ? "Built in" : "Made by Blacki")), h("span", { class: "num" }, "›")))),
    h("button", { class: "btn ghost", type: "button", onclick: openSources }, "Data sources"),
    h("button", { class: "btn", type: "button", onclick: () => { closeSheet(); openThemes(); } }, "Theme"),
  ]);
}

let openSheet = null;
function sheet(title, content) {
  closeSheet();
  const d = h("dialog", { class: "sheet" }, h("div", { class: "sheet-top" }, h("h2", {}, title), h("button", { class: "btn ghost", type: "button", onclick: () => closeSheet() }, "Done")), h("div", { class: "sheet-body" }, content));
  d.addEventListener("close", () => { d.remove(); if (openSheet === d) openSheet = null; });
  document.body.append(d);
  d.showModal();
  openSheet = d;
  return d;
}
function closeSheet() { if (openSheet) openSheet.close(); }

async function openSources() {
  const status = h("p", { class: "note", role: "status" }, "Checking local records…");
  const rows = h("div", { class: "rows" });
  const again = h("button", { class: "btn ghost", type: "button", onclick: openSources }, "Check again");
  again.disabled = true;
  const dialog = sheet("Data sources", [status, rows, again]);
  try {
    const result = await call("GET", "sources");
    if (openSheet !== dialog) return;
    status.textContent = `Checked ${result.checked}. Local records only. No provider was contacted.`;
    rows.replaceChildren(...result.sources.map(source =>
      h("div", { class: "row-item" }, h("i", { class: "key" }),
        h("div", {}, h("b", {}, source.name), source.state, h("small", {}, source.detail)))));
  } catch {
    status.textContent = "Couldn’t check your data sources. Try again.";
  } finally {
    again.disabled = false;
  }
}

function openThemes() {
  const note = h("p", { class: "gen" });
  const list = h("ul", { class: "themes" });
  const paint = () => [...list.querySelectorAll("button")].forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.name === theme.name)));
  const choose = async (next) => {
    theme = next;
    applyTheme(theme);
    paint();
    try { await api.action({ action: "prefs.theme", args: { theme } }); } catch { ui.toast("Theme kept on this device only"); }
  };
  THEMES.forEach((name) => {
    const dots = h("span", { class: "dots", "aria-hidden": "true" }, h("i"), h("i"), h("i"), h("i"));
    list.append(h("li", {}, h("button", { type: "button", "data-name": name, "data-theme": name, onclick: () => { note.textContent = ""; choose({ name }); } }, dots, h("span", {}, name))));
  });
  const random = h("button", { class: "btn", type: "button", onclick: () => { const t = randomTheme(); note.textContent = `Random ${t.vars.dark ? "dark" : "light"} theme, corners ${t.vars.radius.box}. Press again for another.`; choose(t); } }, "Random theme");
  const copy = h("button", { class: "btn ghost", type: "button", onclick: async () => { try { await navigator.clipboard.writeText(themeCss(theme)); ui.toast("Theme CSS copied"); } catch { ui.toast("Copy isn't available here"); } } }, "Copy CSS");
  paint();
  sheet("Theme", [h("div", { class: "row-actions" }, random, copy), note, list]);
}

// -------------------------------------------------------- personal dashboards

// Only expose owner-scoped navigation metadata here. A dashboard's queries
// run when its page opens, never as part of rendering Today or For you.
const dashboards = () => pages.filter(p => p.kind === "agent" && p.id !== "foryou");
const dashboardLink = page => h("a", { href: "#page/" + page.id }, page.title);

function requestDashboard() {
  const input = h("textarea", {
    rows: 3, maxlength: 130, placeholder: "Compare sleep and resting heart rate over the last 14 days.",
  });
  const pin = h("input", { type: "checkbox" });
  const send = h("button", { class: "btn", type: "button" }, "Review request");
  const error = h("p", { class: "note", role: "alert" });
  const dialog = sheet("New dashboard", [
    h("label", { class: "dashboard-question" }, "What should Blacki show?", input),
    h("label", { class: "dashboard-check" }, pin, "Pin it to Today"),
    h("p", { class: "note" }, "After you confirm, Blacki will use a model turn in your private Telegram chat. Refresh the list after Blacki replies."),
    send, error,
  ]);
  send.disabled = true;
  input.addEventListener("input", () => { send.disabled = !input.value.trim(); });
  send.addEventListener("click", async () => {
    if (send.disabled) return;
    const text = "Create a new Mini App dashboard. Keep existing pages unchanged. " +
      (pin.checked ? "Pin it to Today. " : "Leave it unpinned. ") + input.value.trim();
    send.disabled = true;
    input.disabled = pin.disabled = true;
    error.textContent = "";
    try {
      if (!await ui.confirm("Send to Blacki in Telegram?\n\n" + text) || openSheet !== dialog) return;
      const result = await api.action({ action: "AskBlacki", page: "foryou", args: { text } });
      dialog.close();
      ui.toast(result.message);
    } catch (err) {
      error.textContent = err.message;
    } finally {
      send.disabled = input.disabled = pin.disabled = false;
    }
  });
}

function dashboardList() {
  const list = h("div", { class: "dashboard-list" });
  const paint = () => {
    const items = dashboards();
    list.replaceChildren(...items.map(p => h("div", {}, dashboardLink(p), p.pinned && h("small", {}, "Pinned"))));
    if (!items.length) list.append(h("p", { class: "note" }, "Ask Blacki for a view you want to check regularly, then pin it to Today."));
  };
  const refresh = h("button", { class: "chip-btn", type: "button" }, "Refresh");
  refresh.addEventListener("click", async () => {
    refresh.disabled = true;
    const visit = navigation;
    try {
      const nav = await call("GET", "nav");
      if (visit !== navigation) return;
      pages = nav.pages;
      drawNav("foryou");
      paint();
    } catch (err) {
      ui.toast(err.message);
    } finally {
      refresh.disabled = false;
    }
  });
  paint();
  return h("div", { class: "wrap dashboard-home" },
    h("h2", {}, "My dashboards"), list,
    h("div", { class: "row-actions" },
      h("button", { class: "btn", type: "button", onclick: requestDashboard }, "New dashboard"), refresh));
}

function dashboardInfo(page) {
  const pin = h("button", { class: "chip-btn", type: "button" });
  const paint = () => {
    pin.textContent = page.pinned ? "Unpin from Today" : "Pin to Today";
    const link = dashboards().find(p => p.id === page.id);
    if (link) link.pinned = page.pinned;
  };
  paint();
  pin.addEventListener("click", async () => {
    pin.disabled = true;
    try {
      const result = await api.action({ action: "page.pin", page: page.id, args: { pinned: !page.pinned } });
      page.pinned = result.pinned;
      paint();
      ui.toast(result.message);
    } catch (err) {
      ui.toast(err.message);
    } finally {
      pin.disabled = false;
    }
  });
  const sources = [...new Set(Object.values(page.ir.queries || {}).map(q => q.source))];
  return h("div", { class: "wrap dashboard-info" },
    h("div", { class: "dashboard-controls" }, h("a", { href: "#page/foryou" }, "My dashboards"), pin),
    h("details", {}, h("summary", {}, "Version " + page.version + " · Data sources"),
      h("p", {}, sources.join(", ") || "No live data sources")));
}

// ---------------------------------------------------------------- pages

function showError(message) {
  main.replaceChildren(h("div", { class: "wrap page-head" }, h("h1", {}, "Hmm."), h("p", {}, message)));
}

// Today uses the same dated rows in the opening preview and the full view.
// A later heart reading must not silently move an older sleep to a new date.
const recorded = value => Number.isFinite(value) && value >= 0;
const number = value => value.toLocaleString("en-GB", { maximumFractionDigits: 1 });
function duration(minutes) {
  const total = Math.round(minutes);
  return (total >= 60 ? Math.floor(total / 60) + "h " : "") + (total % 60) + "m";
}

function recoverySummary(days) {
  const recent = [...days].reverse();
  const reading = (field, label, unit) => {
    const row = recent.find(d => recorded(d[field]));
    return h("div", {},
      h("span", {}, label),
      h("b", {}, !row ? "–" : field === "asleep" ? duration(row[field]) : number(row[field]),
        row && unit && h("small", {}, unit)),
      h("small", {}, row ? shortDate(row.date) : "No reading"));
  };
  return h("div", { class: "today-readings" },
    reading("asleep", "Sleep"), reading("hrv", "HRV", "ms"), reading("resting_hr", "Resting HR", "bpm"));
}

function nextStep(data, day, meal, goals) {
  if (["not_connected", "archive_consent_required"].includes(data.days?.status)) {
    return ["health", "Set up Google Health", "Use /connect_health in the Telegram chat to see your readings."];
  }
  if ([data.days, data.food, data.targets].some(source => source?.status !== "ok")) {
    return ["today", "Retry loading", "Some records are unavailable. Your totals may be incomplete."];
  }
  if (recorded(day?.asleep) && day.asleep < goals.sleep_minutes) {
    return ["health", "Review sleep history", duration(goals.sleep_minutes - day.asleep) + " below your saved sleep goal."];
  }
  if (recorded(meal?.protein) && meal.protein < goals.protein_g) {
    return ["food", "Review logged meals", number(goals.protein_g - meal.protein) + " g short of your protein target in the log."];
  }
  if (recorded(day?.steps) && day.steps < goals.steps) {
    return ["training", "Check your activity", number(goals.steps - day.steps) + " steps to your saved goal."];
  }
  if (!meal) {
    return ["food", "View meal log", "No meals logged today. Send a meal to Blacki in Telegram to add it."];
  }
  if (!goals.protein_g && !goals.calories_kcal) {
    return ["food", "Choose food targets", "Save a protein or calorie target to track your progress here."];
  }
  return ["training", "Review this week’s training", "See recent sessions and log a lift."];
}

function progressRow(label, value, unit, target) {
  const measured = recorded(value);
  const amount = n => unit === "min" ? duration(n) : number(n) + unit;
  return h("div", { class: "today-progress" },
    h("span", {}, label),
    h("b", {}, measured ? amount(value) : "–", target && h("small", {}, " / " + amount(target))),
    measured && target && h("progress", { max: target, value: Math.min(value, target), "aria-label": label }));
}

function paintToday(header, page) {
  const { data, local_date: date } = page;
  const days = data.days?.rows ?? [];
  header.replaceChildren(
    h("div", { class: "today-title" }, h("h1", {}, "Today"),
      date && h("time", { datetime: date }, shortDate(date))),
    recoverySummary(days));
  if (page.deferred) {
    header.append(h("p", { class: "note", role: "status" }, "Loading steps, meals and training…"));
    return;
  }

  const day = days.find(d => d.date === date);
  const meal = data.food?.rows.find(d => d.date === date);
  // The slider starts on a preview value. Only a saved target can enter this comparison.
  const saved = data.targets?.rows[0] ?? {};
  const goals = Object.fromEntries(Object.entries(saved).filter(([, n]) => recorded(n) && n > 0));
  const [destination, action, reason] = nextStep(data, day, meal, goals);
  const links = [["health", "Sleep history"], ["food", "Meal log"], ["training", "Workouts"]];
  header.append(
    h(destination === "today" ? "button" : "a", {
      class: "today-next",
      ...(destination === "today" ? { type: "button", onclick: ui.reload } : { href: "#page/" + destination }),
    },
      h("b", {}, action), h("span", {}, reason)),
    h("div", { class: "today-totals" },
      h("h2", {}, "Recorded today"),
      progressRow("Steps", day?.steps, "", goals.steps),
      goals.sleep_minutes && progressRow("Sleep", day?.asleep, "min", goals.sleep_minutes),
      progressRow("Protein", meal?.protein, " g", goals.protein_g),
      // The archive can use zero for meals with no calorie field.
      progressRow("Calories", meal?.kcal || null, " kcal", goals.calories_kcal)),
    h("nav", { class: "today-links", "aria-label": "More for today" },
      links.filter(([id]) => id !== destination).map(([id, label]) => h("a", { href: "#page/" + id }, label))));
  const pinned = dashboards().filter(p => p.pinned);
  if (pinned.length) header.append(h("nav", { class: "dashboard-pins", "aria-label": "Pinned dashboards" },
    h("h2", {}, "Pinned dashboards"), pinned.map(dashboardLink)));
}

function showPreview(page) {
  const header = h("header", { class: "wrap today-overview" });
  paintToday(header, page);
  main.replaceChildren(header);
  performance.mark?.("blacki:preview");
}

function showHealthPreview(page) {
  const week = page.data.days.rows.slice(-8, -1);
  const count = field => week.filter(d => Number.isFinite(d[field])).length;
  main.replaceChildren(h("div", { class: "wrap page-head preview" }, h("h1", {}, "Health"),
    week.length > 0 && h("p", {}, `${shortDate(week[0].date)}–${shortDate(week.at(-1).date)} · Sleep ${count("asleep")}/7 · Resting heart rate ${count("resting_hr")}/7`),
    h("p", { class: "note", role: "status" }, "Loading steps and trend comparisons…")));
  performance.mark?.("blacki:preview");
}

function showPage(page, preserveScroll) {
  const ctx = new RenderContext({ ir: page.ir, data: page.data, kind: page.kind, pageId: page.id, api, ui });
  if (ctx.builtin && page.id === "today" && page.local_date) {
    ctx.header = h("header", { class: "wrap today-overview" });
    paintToday(ctx.header, page);
    ctx.onTargetSaved = ({ kind, value }) => {
      const previous = page.data.targets?.rows[0];
      page.data.targets = { status: "ok", rows: [{ ...previous, [kind]: value }] };
      paintToday(ctx.header, page);
    };
  }
  const view = renderPage(ctx);
  if (page.kind === "agent") view.prepend(page.id === "foryou" ? dashboardList() : dashboardInfo(page));
  main.replaceChildren(view);
  if (!preserveScroll) window.scrollTo(0, 0);
}

function showCard(card) {
  const ctx = new RenderContext({ ir: card.ir, data: card.data, kind: "card", pageId: "", cardId: card.id, api, ui });
  const pin = h("button", { class: "chip-btn", type: "button" }, card.pinned ? "Unpin" : "Pin to Today");
  pin.addEventListener("click", async () => {
    try { const r = await api.action({ action: "Pin", card: card.id, args: { pinned: !card.pinned } }); ui.toast(r.message); route(); } catch (err) { ui.toast(err.message); }
  });
  const head = h("div", { class: "wrap made-by" }, h("span", {}, card.pinned ? "Card by Blacki · pinned" : `Card by Blacki · until ${shortDate(String(card.expires_at).slice(0, 10))}`), pin);
  const view = renderPage(ctx);
  view.prepend(head);
  main.replaceChildren(view);
  window.scrollTo(0, 0);
}

function currentPath() {
  const path = location.hash.slice(1);
  return /^(control|page\/[a-z][a-z0-9-]{1,31}|card\/[A-Za-z0-9_-]{1,40})$/.test(path) ? path : "page/today";
}

let navigation = 0;
async function route(initial) {
  const visit = ++navigation;
  const path = currentPath();
  const [kind, id] = path.split("/");
  drawNav(kind === "control" ? "#control" : kind === "card" ? "foryou" : id);
  if (tg?.BackButton) {
    path === "page/today" ? tg.BackButton.hide() : tg.BackButton.show();
  }
  try {
    if (initial?.error) throw new Error(initial.error);
    if (!initial?.item) main.replaceChildren(h("div", { class: "wrap loading" }, h("p", { class: "note" }, "Loading…")));
    const deferred = kind === "page" && initial?.item?.deferred;
    if (deferred && id === "health") showHealthPreview(initial.item);
    else if (deferred) showPreview(initial.item);
    const [item, controls] = await Promise.all([
      deferred || !initial?.item ? call("GET", path) : initial.item,
      kind === "control" ? import("./control.js") : null,
    ]);
    // A slow older request must never overwrite a newer tab or reload.
    if (visit !== navigation) return;
    if (controls) {
      main.replaceChildren(controls.renderControl(item, ui, api));
      window.scrollTo(0, 0);
    } else if (kind === "card") showCard(item);
    else showPage(item, deferred);
    if (visit === 1) performance.mark?.("blacki:first-view");
  } catch (err) {
    if (visit === navigation) showError(err.message || "Something went wrong.");
  }
}

async function start() {
  if (tg) {
    tg.ready();
    tg.expand?.();
    tg.BackButton?.onClick(() => history.back());
  }
  const startCard = new URLSearchParams(location.search).get("card") || tg?.initDataUnsafe?.start_param;
  if (startCard && /^[A-Za-z0-9_-]{1,40}$/.test(startCard) && !location.hash) {
    // A hashchange here would race the startup response and load the card twice.
    history.pushState(null, "", `#card/${startCard}`);
  }
  const path = currentPath();
  let initial;
  try {
    initial = await signIn(path);
    // Older servers ignore the optional initial route during a rolling deploy.
    const nav = initial.nav ?? await call("GET", "nav");
    pages = nav.pages;
    if (nav.prefs?.theme) { theme = nav.prefs.theme; applyTheme(theme); }
  } catch (err) {
    showError(err.message || "Couldn't sign in. Close the app and open it again from Telegram.");
    return;
  }
  document.getElementById("theme-open").addEventListener("click", openThemes);
  window.addEventListener("hashchange", () => route());
  await route(path === currentPath() ? initial : undefined);
}

start();
