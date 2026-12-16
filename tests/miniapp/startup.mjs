// Run the shipped entrypoint and all of its imports. Only stand in for the
// browser, Telegram client and network. Never put test data into a real WebView.
import assert from "node:assert/strict";
import { setImmediate as tick } from "node:timers/promises";

class Element extends EventTarget {
  children = [];
  style = { removeProperty() {} };
  dataset = {};
  classList = new class extends Set { remove(value) { this.delete(value); } }();
  constructor(text = "") { super(); this.textContent = text; }
  append(...nodes) {
    for (const node of nodes) if (node instanceof Element) node.parentElement = this;
    this.children.push(...nodes);
  }
  closest(selector) {
    for (let node = this; node; node = node.parentElement) {
      if (selector.split(", ").includes("." + node.className)) return node;
    }
    return null;
  }
  prepend(...nodes) { this.children.unshift(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(key, value) { this[key] = value; }
  showModal() { this.open = true; }
  close() { this.open = false; this.dispatchEvent(new Event("close")); }
  remove() { document.body.children = document.body.children.filter(node => node !== this); }
  get text() { return this.textContent + this.children.map(c => c.text).join(" "); }
}
globalThis.Node = Element;
globalThis.getComputedStyle = () => ({ getPropertyValue: () => "" });
const root = new Element();
const nav = {
  pages: [{ id: "today", title: "Today" }, { id: "health", title: "Health" }, { id: "private", title: "My page" }],
  prefs: { theme: { name: "dark" } },
};
const page = id => ({
  id, kind: "builtin", pinned: true, data: {},
  ir: { root: { type: "Page", props: { title: "Viewed " + id, children: [] } } },
});
const response = (body, status = 200) => ({ ok: status === 200, status, json: async () => body });
const initial = item => response({ token: "first", nav, item });
const preview = rows => initial({ ...page("today"), deferred: true, data: { days: { rows } } });
const waitForRequest = () => {
  let resolve;
  const pending = new Promise(done => { resolve = done; });
  return { pending, resolve };
};
let scenario = 0;
async function boot(replies, { hash = "", search = "", start, dev } = {}) {
  const requests = [];
  const ids = ["main", "topnav", "tabbar", "theme-open", "toast"];
  const elements = Object.fromEntries(ids.map(id => [id, new Element()]));
  globalThis.document = {
    documentElement: root, body: new Element(), getElementById: id => elements[id],
    createElement: tag => Object.assign(new Element(), { tag }), createTextNode: text => new Element(text),
  };
  globalThis.location = { hash, search };
  globalThis.history = { pushState(_state, _title, path) { location.hash = path; }, back() {} };
  globalThis.window = Object.assign(new EventTarget(), {
    Telegram: dev ? undefined : { WebApp: {
      initData: "signed", initDataUnsafe: { start_param: start }, ready() {}, expand() {},
      BackButton: { hide() {}, show() {}, onClick(fn) { this.back = fn; } },
    } },
    scrolls: 0, scrollTo() { this.scrolls++; },
  });
  globalThis.fetch = async (url, options) => {
    requests.push({ url, body: options.body && JSON.parse(options.body), auth: options.headers.Authorization });
    return replies.shift();
  };
  performance.clearMarks();
  await import("./static/app.js?scenario=" + ++scenario);
  await tick();
  return { ...elements, requests };
}

for (const [params, path] of [
  [{}, "page/today"],
  [{ hash: "#page/health", search: "?card=ignored" }, "page/health"],
  [{ search: "?card=c_42", start: "ignored" }, "card/c_42"],
  [{ start: "abc-12" }, "card/abc-12"],
  [{ start: "../nav" }, "page/today"],
  [{ hash: "#page/../nav" }, "page/today"],
]) {
  const id = path.split("/")[1];
  const view = await boot([initial(page(id))], params);
  assert.deepEqual(view.requests, [{ url: "/miniapp/api/session", auth: undefined, body: { init_data: "signed", initial: path } }]);
  assert.ok(view.main.text.includes("Viewed " + id));
  assert.equal(view.main.text.includes("Unpin"), path.startsWith("card/"));
  assert.equal(root.dataset.theme, "dark");
  assert.equal(performance.getEntriesByName("blacki:first-view").length, 1);
  window.Telegram.WebApp.BackButton.back();
}

const stale = await boot([response({ nav, token: "first", error: "card expired" })], { start: "expired" });
assert.match(stale.main.text, /card expired/);
assert.match(stale.tabbar.text, /Health/);
const legacy = await boot([response({ dev: true, token: "dev" }), response(nav), response(page("today"))], { dev: true });
assert.deepEqual(legacy.requests.map(r => r.url), ["/miniapp/api/session", "/miniapp/api/nav", "/miniapp/api/page/today"]);
assert.equal(legacy.requests[0].body.dev, true);
assert.match(legacy.main.text, /Viewed today/);

// Health uses the server's calendar dates, including empty days. Neither an
// incomplete today nor a missing reading should affect a comparison.
const historyRows = Array.from({ length: 60 }, (_, i) => {
  const ago = 59 - i;
  const date = new Date(Date.UTC(2027, 0, 10 - ago)).toISOString().slice(0, 10);
  if (!ago) return { date, steps: 99999, resting_hr: 200, asleep: 40, hrv: 999 };
  if (ago > 14) return { date };
  return {
    date, asleep: ago <= 7 ? 450 : 420,
    steps: ago === 1 ? 0 : ago === 2 ? null : ago <= 7 ? 6000 : 7000,
    resting_hr: 60, hrv: ago < 4 ? 40.5 : null,
  };
});
const health = (rows, status = "ok") => ({
  ...page("health"), data: { days: { rows, status } },
  ir: { root: { type: "HealthTrends", props: { data: "days" } } },
});
const healthPath = { hash: "#page/health" };
const delayedHealth = waitForRequest();
const trends = await boot([
  initial({ ...health(historyRows), deferred: true }), delayedHealth.pending,
], healthPath);
assert.match(trends.main.text, /Health.*3 Jan–9 Jan.*Sleep 7\/7.*Loading steps/);
assert.equal(trends.requests[1].url, "/miniapp/api/page/health");
delayedHealth.resolve(response(health(historyRows)));
await tick();
assert.match(trends.main.text, /3–9 Jan 2027.*27 Dec 2026–2 Jan 2027/);
assert.match(trends.main.text, /Time asleep.*\+30 min.*7h 30m.*7\/7 days.*7h 0m/);
assert.match(trends.main.text, /Steps.*−2,000 steps.*5,000.*6\/7 days.*7,000/);
assert.match(trends.main.text, /Resting heart rate.*No change.*60 bpm/);
assert.match(trends.main.text, /Heart rate variability.*Low coverage.*40.5 ms.*3\/7 days.*–.*0\/7 days/);
assert.doesNotMatch(trends.main.text, /99,999|999 ms|200 bpm|NaN/);
const [heading, results] = trends.main.children[0].children;
const [seven, month] = heading.children[1].children;
assert.equal(seven["aria-pressed"], "true");
const stepDetail = results.children[2];
assert.equal(stepDetail.children.length, 1);
for (const open of [true, false, true]) {
  stepDetail.open = open;
  stepDetail.dispatchEvent(new Event("toggle"));
}
assert.equal(stepDetail.children.length, 2);
assert.match(stepDetail.text, /9 Jan 0 2 Jan 7,000 8 Jan – 1 Jan 7,000/);
assert.equal(stepDetail.children[1].children[1].children.length, 7);
month.dispatchEvent(new Event("click"));
assert.equal(month["aria-pressed"], "true");
assert.equal(seven["aria-pressed"], "false");
assert.match(results.text, /13 Dec 2026–9 Jan 2027.*15 Nov–12 Dec 2026/);
assert.match(results.text, /Time asleep.*Low coverage.*7h 15m.*14\/28 days.*0\/28 days/);
assert.doesNotMatch(results.text, /\+30 min|2,000 steps|No change/);
assert.equal(trends.requests.length, 2);
const sparse = await boot([initial(health(historyRows.map(({ date }) => ({ date }))))], healthPath);
assert.match(sparse.main.text, /No readings.*0\/7 days/);
assert.doesNotMatch(sparse.main.text, /NaN|0 bpm|0h 0m|No change/);
const boundary = await boot([initial(health(historyRows.map((row, i) => {
  const ago = 59 - i;
  return { ...row, hrv: (ago - 1) % 7 < 4 ? ago <= 7 ? 44.1 : 43.9 : null };
})))], healthPath);
assert.match(boundary.main.text, /variability.*\+0.2 ms.*44.1 ms.*4\/7 days.*43.9 ms.*4\/7 days/);
const unavailable = await boot([initial(health([], "not_connected"))], healthPath);
assert.match(unavailable.main.text, /connect_health/);
const missing = await boot([initial({ ...health([]), deferred: true }), response(health([]))], healthPath);
assert.match(missing.main.text, /Nothing here yet/);

const activity = waitForRequest();
const cold = await boot([
  preview([{ date: "2026-12-14", asleep: 450, resting_hr: 60 }, { date: "2026-12-15" }]),
  activity.pending,
]);
assert.match(cold.main.text, /7h 30m.*14 Dec.*–.*60.*Loading steps/);
assert.doesNotMatch(cold.main.text, /goal|No meals|Recorded today|Retry/);
assert.doesNotMatch(cold.main.text, /15 Dec/);
assert.equal(cold.requests[1].auth, "Bearer first");
assert.equal(cold.requests[1].url, "/miniapp/api/page/today");
assert.equal(performance.getEntriesByName("blacki:preview").length, 1);
activity.resolve(response(page("today")));
await tick();
assert.match(cold.main.text, /Viewed today/);
assert.equal(cold.requests.length, 2);
assert.equal(window.scrolls, 0);

// Switching tabs while activity is loading must not replace the user's new view.
const delayed = waitForRequest();
const switched = await boot([preview([{ date: "2026-12-15", hrv: 23 }]), delayed.pending, response(page("health"))]);
assert.match(switched.main.text, /–.*23.*–/);
location.hash = "#page/health";
window.dispatchEvent(new Event("hashchange"));
await tick();
delayed.resolve(response(page("today")));
await tick();
assert.match(switched.main.text, /Viewed health/);

const empty = waitForRequest();
const revoked = await boot([preview([]), empty.pending, response({ token: "new" }), response({}, 401)]);
assert.match(revoked.main.text, /No reading/);
empty.resolve(response({}, 401));
await tick();
assert.equal(revoked.requests.length, 4);
assert.deepEqual(revoked.requests[2].body, { init_data: "signed" });
assert.equal(revoked.requests[3].auth, "Bearer new");
assert.match(revoked.main.text, /Access expired/);
assert.equal(revoked.topnav.text + revoked.tabbar.text, "");
const denied = await boot([response({ error: "Access denied" }, 403)]);
assert.match(denied.main.text, /Access denied/);
assert.equal(denied.requests.length, 1);

// Source checks are explicitly opened, including on cold and failed reads.
const pendingSources = waitForRequest();
const sourcesView = await boot([
  initial(page("today")),
  response({ checked: "10:30", sources: [{ name: "Gmail", state: "On demand", detail: "Linked" }] }),
  response({ error: "hidden provider message" }, 503),
  pendingSources.pending,
  response({}, 403),
]);
const activeSheet = () => document.body.children.at(-1);
const clickSource = element => element.dispatchEvent(new Event("click"));
clickSource(sourcesView.tabbar.children.find(button => button.text === "More"));
assert.equal(sourcesView.requests.length, 1);
const sourceButton = activeSheet().children[1].children.find(button => button.text === "Data sources");
clickSource(sourceButton);
assert.match(activeSheet().text, /Checking local records/);
await tick();
assert.deepEqual(sourcesView.requests[1], { url: "/miniapp/api/sources", auth: "Bearer first", body: undefined });
assert.match(activeSheet().text, /Checked 10:30.*Gmail On demand Linked/);
clickSource(activeSheet().children[1].children.at(-1));
await tick();
assert.match(activeSheet().text, /Couldn’t check/);
assert.doesNotMatch(activeSheet().text, /hidden provider|Linked/);
const desktopSource = sourcesView.topnav.children.find(item => item.text === "Data sources");
clickSource(desktopSource);
const closedSource = activeSheet();
closedSource.close();
pendingSources.resolve(response({ checked: "late", sources: [] }));
await tick();
assert.doesNotMatch(closedSource.text, /late/);
clickSource(desktopSource);
await tick();
assert.equal(activeSheet(), undefined);
assert.match(sourcesView.main.text, /Access expired/);

// Agent activity is a private route distinct from a user's page named control.
const { renderControl } = await import("./static/control.js");
const activityData = {
  tasks: [
    { id: 3, version: 2, status: "active", goal: "Train", decision: "Window?" },
    { id: 5, version: 1, status: "blocked", goal: "Find ticket", step: "Reconnect" },
    { id: 6, version: 1, status: "active", goal: "Watch", due: 2000000000, deadline: 2000000120, attempts: 3, budget: 4 },
  ],
  skills: [{ source: 11, kind: "spot", version: 2, minutes: 15, checks: 3 }],
  reminders: [{ id: 20, version: 4, clock: "08:30", paused: false, message: "<img>Water", recurrence_text: "Daily", trigger_time: "2026-12-16T03:00:00Z", timezone_name: "Asia/Kolkata" }],
  failures: [{ message: "Walk", state: "failed", trigger_time: "2026-12-15T03:00:00Z" }],
  deliveries: [{ state: "unknown", total: 1 }],
};
const noActivity = { tasks: [], skills: [], reminders: [], failures: [], deliveries: [] };
const center = await boot([initial(activityData), response(noActivity)], { hash: "#control" });
assert.equal(center.requests[0].body.initial, "control");
assert.match(center.main.text, /Agent activity/);
assert.match(center.main.text, /Window\?/);
assert.match(center.main.text, /Pause/);
assert.match(center.main.text, /Resume/);
assert.match(center.main.text, /\/skill show 11/);
assert.doesNotMatch(center.main.text, /\/skill approve/);
assert.match(center.main.text, /Next check/);
assert.match(center.main.text, /Delivery failed/);
assert.match(center.main.text, /Delivery unconfirmed/);
assert.match(center.main.text, /<img>Water.*08:30/);
const all = element => [element, ...element.children.flatMap(all)];
// Schedule labels use the reminder's clock, even when the test device is in
// another zone. The full instructions remain inert text inside a disclosure.
const daily = activityData.reminders[0];
const longPrompt = "Check the morning readings. ".repeat(4) + "Extraordinary findings.\n<img src=x> End of instructions.";
const calendar = renderControl({ ...noActivity, reminders: [
  { ...daily, message: longPrompt },
  { ...daily, clock: "20:30", trigger_time: "2026-12-16T15:00:00Z", message: "Evening review" },
  { ...daily, clock: "09:30", trigger_time: "2027-01-01T04:00:00Z", recurrence_text: "Monthly on the 1st", message: "Month review" },
  { ...daily, clock: "09:00", paused: true, recurrence_text: "Every Monday", message: "Walk" },
  { ...daily, clock: null, recurrence_text: "Custom schedule", custom_rule: "*/15 * * * *", message: "Custom check" },
] }, {}, {});
const labels = all(calendar).filter(el => el.tag === "h3").map(el => el.text);
assert.deepEqual(labels, ["Daily at 08:30", "Daily at 20:30", "Monthly on the 1st at 09:30", "Every Monday at 09:00", "Custom schedule"]);
assert.match(calendar.text, /Evening review.*16 Dec.*20:30.*Asia\/Kolkata/);
assert.match(calendar.text, /Month review.*1 Jan.*09:30.*Asia\/Kolkata/);
assert.match(calendar.text, /Walk.*Paused.*Asia\/Kolkata/);
const previews = all(calendar).filter(el => el.className === "reminder-preview");
assert.equal(previews[0].text, "Check the morning readings. ".repeat(4).trim() + "…");
assert.equal(previews[1].text, "Evening review");
const disclosures = all(calendar).filter(el => el.tag === "details");
assert.equal(disclosures.length, 2);
assert.ok(!disclosures[0].open);
assert.equal(disclosures[0].children[0].text, "Full instructions");
assert.equal(disclosures[0].children[1].text, longPrompt);
assert.equal(all(calendar).filter(el => el.tag === "img").length, 0);
assert.equal(disclosures[1].children[0].text, "Schedule details");
assert.match(disclosures[1].children[1].text, /\*\/15/);
assert.ok(!all(calendar).some(el => el["aria-label"]?.includes("End of instructions")));
const clipBoundary = renderControl({ ...noActivity, reminders: [
  { ...daily, message: "a".repeat(120) },
  { ...daily, message: "a".repeat(120) + " tail" },
  { ...daily, message: "🏃".repeat(121) },
] }, {}, {});
assert.deepEqual(all(clipBoundary).filter(el => el.className === "reminder-preview").map(n => n.text),
  ["a".repeat(120), "a".repeat(120) + "…", "🏃".repeat(120) + "…"]);
const failedReminder = renderControl({ ...noActivity, failures: [{ ...activityData.failures[0], message: longPrompt }] }, {}, {});
assert.equal(all(failedReminder).find(el => el.tag === "details").children[1].text, longPrompt);
all(center.main).find(node => node.text === "Refresh" && node.children.length).dispatchEvent(new Event("click"));
await tick();
assert.equal(center.requests[1].url, "/miniapp/api/control");
assert.equal(center.requests[1].auth, "Bearer first");
assert.match(center.main.text, /No open tasks/);
assert.doesNotMatch(center.main.text, /Window\?/);
const personal = await boot([initial(page("control"))], { hash: "#page/control" });
assert.match(personal.main.text, /Viewed control/);

let copied, feedback;
const previewCommands = renderControl(activityData, { toast: text => { feedback = text; } });
const copy = all(previewCommands).find(el => el["aria-label"] === "Copy /skill show 11");
Object.defineProperty(globalThis, "navigator", { configurable: true, value: {
  clipboard: { writeText(text) { copied = text; } },
} });
copy.dispatchEvent(new Event("click"));
await tick();
assert.equal(copied, "/skill show 11");
assert.match(feedback, /Copied/);
delete globalThis.navigator;
copy.dispatchEvent(new Event("click"));
await tick();
assert.match(feedback, /Long-press/);
assert.equal(personal.requests.length, 1);

{
// Exercise the shipped private controls. Declining a confirmation sends nothing.
const byLabel = (root, value) => all(root).find(node => node["aria-label"] === value);
const byText = (root, value) => all(root).find(node => node.tag === "button" && node.text === value);
const tap = async button => { button.dispatchEvent(new Event("click")); await tick(); };
const direct = await boot([initial(activityData), response({ status: "ok" }), response(noActivity)], { hash: "#control" });
const pauseTask = byLabel(direct.main, "Pause Train");
window.confirm = () => false;
await tap(pauseTask);
assert.equal(direct.requests.length, 1);
window.confirm = () => true;
direct.toast.classList.remove = direct.toast.classList.delete;
await tap(pauseTask);
assert.equal(direct.requests[1].url, "/miniapp/api/control");
assert.equal(direct.requests[1].auth, "Bearer first");
assert.deepEqual(direct.requests[1].body, { id: 3, version: 2, target: "task", action: "pause", confirmed: true });
assert.match(direct.main.text, /No open tasks/);

const posted = [];
const questions = [];
let accept = true;
const controlsUI = {
  confirm(text) { questions.push(text); return accept; },
  toast(text) { feedback = text; }, reload() {}, emit() {}, haptic() {},
};
const controlsAPI = {
  async control(body) { posted.push(body); },
  async action(body) { posted.push(body); return { message: "Done" }; },
};
const changing = renderControl(activityData, controlsUI, controlsAPI);
const time = byLabel(changing, "Time for <img>Water");
const change = byLabel(changing, "Change time <img>Water");
await tap(change);
assert.equal(posted.length, 0);
time.value = "19:15";
await tap(change);
assert.match(questions.at(-1), /19:15 Asia\/Kolkata/);
assert.deepEqual(posted.pop(), { target: "reminder", id: 20, version: 4, action: "time", confirmed: true, clock: "19:15" });
const revised = renderControl({ ...noActivity, reminders: [{ ...daily, version: 5, clock: "19:15", trigger_time: "2026-12-16T13:45:00Z" }] }, controlsUI, controlsAPI);
assert.match(revised.text, /Daily at 19:15.*16 Dec.*19:15/);
assert.equal(byLabel(revised, "Time for <img>Water").value, "19:15");
const paused = renderControl({ ...noActivity, reminders: [
  { id: 10, version: 7, message: "Hourly", paused: true, clock: null },
] }, controlsUI, { control() { throw new Error("Stale schedule"); } });
assert.equal(byLabel(paused, "Time for Hourly"), undefined);
await tap(byLabel(paused, "Resume Hourly"));
assert.match(questions.at(-1), /Missed runs/);
assert.equal(feedback, "Stale schedule");

// The quick edits change only local inputs until the owner reviews the save.
const { RenderContext, renderPage } = await import("./static/render.js");
const widget = (type, props) => ({ type, props });
const renderWidgets = (pageId, children, data = {}, kind = "builtin") => renderPage(new RenderContext({
  pageId, kind, data, ui: controlsUI, api: controlsAPI,
  ir: { vars: { goal: { value: 140 } }, root: widget("Page", { title: pageId, children }) },
}));
let scrolled, barHeight = 148;
Element.prototype.querySelector = function (selector) {
  return all(this).find(node => node.className === selector.slice(1));
};
document.querySelector = selector => selector === ".appbar"
  ? { getBoundingClientRect: () => ({ height: barHeight }) } : null;
Element.prototype.getBoundingClientRect = function () {
  return { top: { slider: 424, "meal-wrap": 864, daylog: 803, ex: 652, "r-section": 590 }[this.className] };
};
window.scrollBy = ({ top }) => { scrolled = top; };
const meals = { meals: { rows: [
  { id: 5, name: "Rice", date: "2026-10-05", kcal: 250, protein: 8 },
  { id: null, source: "google_health", name: "Recorded in Fitbit", date: "2026-10-05", kcal: 150 },
] } };
const foodWidgets = [
  widget("Slider", { label: "Protein", var: "goal", min: 60, max: 240, step: 5, unit: "g" }),
  widget("Button", { label: "Save protein", action: { a: "SaveTarget", args: { kind: "protein_g", value: { k: "var", n: "goal" } } } }),
  widget("MealLog", { data: "meals" }),
];
const summary = rows => renderWidgets("food", [widget("FoodSummary", { data: "food" })], { food: { status: "ok", rows } });
const logged = [{ date: "2026-09-20", kcal: 250, protein: 8 }, { date: "2026-10-05", kcal: 150, protein: null }];
const figures = summary(logged);
assert.match(figures.text, /Last logged · 5 Oct/);
assert.match(figures.text, /Protein unreported/);
assert.match(figures.text, /200.*Average · 2 days/);
assert.match(summary(logged.slice(0, 1)).text, /8.*Protein that day.*1 logged day/);
assert.match(summary([]).text, /Nothing here/);
const missing = renderWidgets("food", foodWidgets, { meals: { rows: [meals.meals.rows[1]] } });
assert.match(missing.text, /protein unreported/);
await tap(byText(missing, "Correct a meal"));
assert.match(feedback, /No editable/);
const food = renderWidgets("food", foodWidgets, meals);
await tap(byText(food, "Adjust goals"));
assert.equal(scrolled, 424 - 148 - 16);
await tap(byLabel(food, "Increase Protein"));
accept = false;
await tap(byText(food, "Save protein"));
assert.equal(posted.length, 0);
accept = true;
await tap(byText(food, "Save protein"));
assert.deepEqual(posted.pop().args, { kind: "protein_g", value: 145 });
await tap(byText(food, "Correct a meal"));
assert.equal(scrolled, 803 - 148 - 16);
assert.equal(all(food).filter(node => node.className === "meal-edit").length, 1);
await tap(byText(food, "Edit"));
await tap(byText(food, "+50 kcal"));
await tap(byText(food, "+5 g protein"));
accept = false;
await tap(byText(food, "Save"));
assert.equal(posted.length, 0);
accept = true;
await tap(byText(food, "Save"));
assert.deepEqual(posted.pop(), { action: "meal.edit", page: "food", args: { id: 5, changes: { kcal: 300, protein: 13 } } });
const custom = renderWidgets("food", foodWidgets, meals, "agent");
assert.equal(byText(custom, "Correct a meal"), undefined);
assert.equal(byText(custom, "+50 kcal"), undefined);
const lifting = renderWidgets("training", [
  widget("Section", { title: "Lifts", children: [widget("SetLogger", { exercise: "Back squat", sets: [[55, 5]] })] }),
]);
barHeight = 180; // A narrower phone now wraps the top bar.
await tap(byText(lifting, "Log a lift"));
assert.equal(scrolled, 590 - 180 - 16);
await tap(byText(lifting, "Bench press"));
await tap(byText(lifting, "Done"));
await tap(byText(lifting, "Deadlift"));
assert.match(feedback, /untick/);
accept = false;
await tap(byText(lifting, "Save workout"));
assert.equal(posted.length, 0);
accept = true;
await tap(byText(lifting, "Save workout"));
assert.deepEqual(posted.pop(), { action: "workout.save", page: "training", args: { exercise: "Bench press", sets: [{ kg: 55, reps: 5 }] } });
}

// Match the current day in Blacki's timezone even if the phone has a different
// calendar date. Each recovery metric may come from a different day.
const date = "2026-12-15";
const today = ({ day = {}, meal, goals = {}, status = "ok" } = {}) => ({
  ...page("today"), local_date: date,
  data: {
    days: { status, rows: status === "ok" ? [
      { date: "2026-12-14", asleep: 441, hrv: 42, steps: 12345 },
      { date, resting_hr: 55, ...day },
    ] : [] },
    food: { status: "ok", rows: [
      { date: "2026-12-14", protein: 190, kcal: 2500 },
      ...(meal ? [{ date, ...meal }] : []),
    ] },
    targets: { status: "ok", rows: [goals] },
  },
});
const find = (view, name) => all(view.main).find(node => node.className === name);
const goals = { steps: 8000, protein_g: 100, calories_kcal: 1800, sleep_minutes: 480 };
const meal = { protein: 85, kcal: 1850 };
const dashboard = await boot([initial(today({ meal, goals, day: { steps: 0 } })), response(page("food"))]);
assert.equal(dashboard.requests.length, 1);
assert.match(dashboard.main.text, /Today.*15 Dec.*7h 21m.*14 Dec.*42.*14 Dec.*55.*15 Dec/);
assert.match(dashboard.main.text, /15 g short.*Steps.*0.*8,000.*Sleep.*–.*8h 0m.*85 g.*100 g.*1,850 kcal.*1,800 kcal/);
const meters = all(dashboard.main).filter(node => node.max);
assert.deepEqual(meters.map(m => [m.value, m.max]), [[0, 8000], [85, 100], [1800, 1800]]);
assert.deepEqual(find(dashboard, "today-links").children.map(a => a.href), ["#page/health", "#page/training"]);
location.hash = find(dashboard, "today-next").href;
window.dispatchEvent(new Event("hashchange"));
await tick();
assert.equal(dashboard.requests[1].url, "/miniapp/api/page/food");
assert.match(dashboard.main.text, /Viewed food/);

const gap = await boot([initial(today({ goals }))]);
assert.match(gap.main.text, /No meals logged today.*Steps.*–.*Protein.*–/);
assert.doesNotMatch(gap.main.text, /190 g|2,500|12,345|short|below/);
assert.equal(all(gap.main).filter(n => n.max).length, 0);
const blank = await boot([initial(today({ meal: { protein: null, kcal: 0 }, goals: { steps: -1, protein_g: 0 } }))]);
assert.match(blank.main.text, /Choose food targets.*Protein.*–.*Calories.*–/);
assert.doesNotMatch(blank.main.text, /140|0 kcal|0 g|No meals logged/);
for (const [options, expected] of [
  [{ day: { asleep: 445 }, goals, meal }, /35m below/],
  [{ day: { steps: 7100 }, goals, meal: { protein: 100 } }, /900 steps/],
  [{ day: { steps: 8000 }, goals, meal: { protein: 100 } }, /Review this week/],
  [{ status: "not_connected" }, /connect_health/],
  [{ status: "archive_consent_required" }, /connect_health/],
]) {
  assert.match((await boot([initial(today(options))])).main.text, expected);
}
const failed = await boot([initial(today({ status: "unavailable" })), response(today({ meal }))]);
assert.match(failed.main.text, /Retry loading/);
assert.doesNotMatch(failed.main.text, /No meals/);
find(failed, "today-next").dispatchEvent(new Event("click"));
await tick();
assert.equal(failed.requests[1].url, "/miniapp/api/page/today");
assert.match(failed.main.text, /Choose food targets/);

// Moving the goal slider or rejecting a save must never invent a stored target.
const editable = today({ meal });
editable.ir.vars = { goal: { value: 140 } };
editable.ir.root.props.children.push(
  { type: "Slider", props: { var: "goal", label: "Preview", min: 60, max: 240 } },
  { type: "Button", props: { label: "Save goal", action: { a: "SaveTarget", args: { kind: "protein_g", value: { k: "var", n: "goal" } } } } },
);
const editor = await boot([initial(editable), response({ error: "Save failed" }, 400), response({ message: "Saved" })]);
const slider = all(editor.main).find(node => node.type === "range");
slider.value = "120";
slider.dispatchEvent(new Event("input"));
assert.equal(editor.requests.length, 1);
const save = all(editor.main).find(node => node.type === "button" && node.text === "Save goal");
window.confirm = () => false;
save.dispatchEvent(new Event("click"));
await tick();
assert.equal(editor.requests.length, 1);
window.confirm = () => true;
save.dispatchEvent(new Event("click"));
await tick();
assert.match(editor.main.text, /Choose food targets/);
save.dispatchEvent(new Event("click"));
await tick();
assert.deepEqual(editor.requests[2].body.args, { kind: "protein_g", value: 120 });
assert.match(editor.main.text, /35 g short.*85 g.*120 g/);
assert.equal(editor.requests.length, 3);

// Personal dashboards use navigation metadata, never eagerly load a custom
// query or submit the user's model request on opening, typing or cancellation.
const forYou = { ...page("foryou"), kind: "agent", version: 3 };
const sleepDashboard = { id: "my-sleep", title: "My <sleep>", kind: "agent", pinned: true };
const personalPage = { ...page(sleepDashboard.id), ...sleepDashboard, version: 4 };
personalPage.ir.queries = { nights: { source: "health.sleep", params: { days: 7 } } };
const updatedNav = { pages: [...nav.pages, forYou, sleepDashboard] };
const myHome = await boot([
  initial(forYou), response({ message: "Wait a moment" }, 400), response({ message: "Sent" }),
  response({ error: "Refresh failed" }, 500), response(updatedNav), response(personalPage),
  response({ error: "Try again" }, 400), response({ pinned: false, message: "Unpinned" }),
  response({ pinned: true, message: "Pinned" }), response(today()),
], { hash: "#page/foryou" });
const myButton = (el, name) => all(el).find(n => n.type === "button" && n.text === name);
const click = node => node.dispatchEvent(new Event("click"));
const go = async hash => {
  location.hash = hash;
  window.dispatchEvent(new Event("hashchange"));
  await tick();
};
assert.match(myHome.main.text, /My dashboards.*Viewed foryou/);
assert.doesNotMatch(myHome.main.text, /Pin to Today/);
click(myButton(myHome.main, "New dashboard"));
const composer = document.body.children[0];
const question = all(composer).find(n => n.maxlength);
const pinOption = all(composer).find(n => n.type === "checkbox");
const review = myButton(composer, "Review request");
const confirmations = [];
let confirmRequest;
window.Telegram.WebApp.showConfirm = (text, done) => { confirmations.push(text); confirmRequest = done; };
question.value = "   ";
question.dispatchEvent(new Event("input"));
assert.equal(review.disabled, true);
question.value = "Sleep over 14 days";
question.dispatchEvent(new Event("input"));
click(review);
assert.match(confirmations[0], /Leave it unpinned.*Sleep over 14 days/);
confirmRequest(false);
await tick();
assert.equal(myHome.requests.length, 1);
pinOption.checked = true;
click(review);
click(review);
assert.equal(confirmations.length, 2);
confirmRequest(true);
await tick();
assert.match(composer.text, /Wait a moment/);
assert.equal(review.disabled, false);
click(review);
confirmRequest(true);
await tick();
assert.equal(composer.open, false);
assert.equal(myHome.requests.length, 3);
assert.equal(myHome.requests[2].body.action, "AskBlacki");
assert.equal(myHome.requests[2].auth, "Bearer first");
assert.equal(myHome.requests[2].body.args.text, confirmations[2].split("\n\n")[1]);
assert.match(myHome.requests[2].body.args.text, /Pin it to Today.*Sleep over 14 days/);
click(myButton(myHome.main, "Refresh"));
await tick();
assert.equal(myHome.toast.text, "Refresh failed");
click(myButton(myHome.main, "Refresh"));
await tick();
assert.match(myHome.main.text, /My <sleep>.*Pinned.*Viewed foryou/);
const shortcut = all(myHome.main).find(n => n.href === "#page/my-sleep");
assert.equal(myHome.requests.length, 5);
await go(shortcut.href);
assert.equal(myHome.requests[5].url, "/miniapp/api/page/my-sleep");
assert.match(myHome.main.text, /Version 4.*health.sleep.*Viewed my-sleep/);
click(myButton(myHome.main, "Unpin from Today"));
await tick();
assert.equal(myHome.toast.text, "Try again");
click(myButton(myHome.main, "Unpin from Today"));
await tick();
assert.deepEqual(myHome.requests[7].body, { action: "page.pin", page: sleepDashboard.id, args: { pinned: false } });
click(myButton(myHome.main, "Pin to Today"));
await tick();
assert.equal(myHome.requests[8].body.args.pinned, true);
await go("#page/today");
assert.equal(find(myHome, "dashboard-pins").children[1].href, "#page/my-sleep");
assert.equal(myHome.requests.length, 10);

// A late refresh cannot put names back on screen after the session is revoked.
const lateRefresh = waitForRequest();
const closed = await boot([initial(forYou), lateRefresh.pending, response({}, 403)], { hash: "#page/foryou" });
click(myButton(closed.main, "Refresh"));
await go("#page/health");
lateRefresh.resolve(response(updatedNav));
await tick();
assert.match(closed.main.text, /Access expired/);
assert.equal(closed.topnav.text, "");
