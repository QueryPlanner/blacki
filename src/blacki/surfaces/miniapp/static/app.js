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
const api = { action: (body) => call("POST", "action", body) };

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
  const moreActive = !PRIMARY.includes(current);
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

// ---------------------------------------------------------------- pages

function showError(message) {
  main.replaceChildren(h("div", { class: "wrap page-head" }, h("h1", {}, "Hmm."), h("p", {}, message)));
}

function showPreview(page) {
  // The normal page stays interactive once mounted. Never replace a live form
  // or a selected day while the heavier activity sources finish loading.
  const days = page.data.days?.rows ?? [];
  const day = [...days].reverse().find(d => d.asleep != null || d.hrv != null || d.resting_hr != null);
  const summary = h("div", { class: "wrap page-head preview" }, h("h1", {}, "Today"));
  if (day) {
    const stat = (label, value, unit) => h("div", { class: "figbox" },
      h("b", {}, value == null ? "–" : value, value != null && h("small", {}, unit)),
      h("span", {}, label));
    summary.append(
      h("h2", {}, `Recovery · ${shortDate(day.date)}`),
      h("div", { class: "figs" },
        stat("Sleep", day.asleep == null ? null : (day.asleep / 60).toFixed(1), "h"),
        stat("HRV", day.hrv, "ms"), stat("Resting heart rate", day.resting_hr, "bpm")));
  } else {
    summary.append(h("p", {}, "No recent recovery readings available."));
  }
  summary.append(h("p", { class: "note", role: "status" }, "Loading steps, training and the rest of your day…"));
  main.replaceChildren(summary);
  performance.mark?.("blacki:preview");
}

function showPage(page, preserveScroll) {
  const ctx = new RenderContext({ ir: page.ir, data: page.data, kind: page.kind, pageId: page.id, api, ui });
  const view = renderPage(ctx);
  if (page.kind === "agent") view.prepend(h("div", { class: "wrap made-by" }, h("span", {}, `Made by Blacki · version ${page.version}`)));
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
  return /^(page\/[a-z][a-z0-9-]{1,31}|card\/[A-Za-z0-9_-]{1,40})$/.test(path) ? path : "page/today";
}

let navigation = 0;
async function route(initial) {
  const visit = ++navigation;
  const path = currentPath();
  const [kind, id] = path.split("/");
  drawNav(kind === "card" ? "foryou" : id);
  if (tg?.BackButton) {
    path === "page/today" ? tg.BackButton.hide() : tg.BackButton.show();
  }
  try {
    if (initial?.error) throw new Error(initial.error);
    if (!initial?.item) main.replaceChildren(h("div", { class: "wrap loading" }, h("p", { class: "note" }, "Loading…")));
    const deferred = path === "page/today" && initial?.item?.deferred;
    if (deferred) showPreview(initial.item);
    const item = deferred || !initial?.item ? await call("GET", path) : initial.item;
    // A slow older request must never overwrite a newer tab or reload.
    if (visit !== navigation) return;
    if (kind === "card") showCard(item);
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
