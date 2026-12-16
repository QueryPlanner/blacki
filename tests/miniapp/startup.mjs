// Run the shipped entrypoint and all of its imports. Only stand in for the
// browser, Telegram client and network. Never put test data into a real WebView.
import assert from "node:assert/strict";
import { setImmediate as tick } from "node:timers/promises";

class Element extends EventTarget {
  children = [];
  style = { removeProperty() {} };
  dataset = {};
  classList = new Set();
  constructor(text = "") { super(); this.textContent = text; }
  append(...nodes) { this.children.push(...nodes); }
  prepend(...nodes) { this.children.unshift(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(key, value) { this[key] = value; }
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

const activity = waitForRequest();
const cold = await boot([
  preview([{ date: "2026-12-14", asleep: 450, resting_hr: 60 }, { date: "2026-12-15" }]),
  activity.pending,
]);
assert.match(cold.main.text, /14 Dec.*7\.5.*–.*60.*Loading steps/);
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
assert.match(revoked.main.text, /No recent recovery/);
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
let scrolled;
Element.prototype.querySelector = function (selector) {
  return all(this).find(node => node.className === selector.slice(1));
};
Element.prototype.scrollIntoView = function () { scrolled = this.className; };
const meals = { meals: { rows: [
  { id: 5, name: "Rice", date: "2026-10-05", kcal: 250, protein: 8 },
  { id: null, source: "google_health", name: "Recorded in Fitbit", date: "2026-10-05", kcal: 150 },
] } };
const foodWidgets = [
  widget("Slider", { label: "Protein", var: "goal", min: 60, max: 240, step: 5, unit: "g" }),
  widget("Button", { label: "Save protein", action: { a: "SaveTarget", args: { kind: "protein_g", value: { k: "var", n: "goal" } } } }),
  widget("MealLog", { data: "meals" }),
];
const food = renderWidgets("food", foodWidgets, meals);
await tap(byText(food, "Adjust goals"));
assert.equal(scrolled, "slider");
await tap(byLabel(food, "Increase Protein"));
accept = false;
await tap(byText(food, "Save protein"));
assert.equal(posted.length, 0);
accept = true;
await tap(byText(food, "Save protein"));
assert.deepEqual(posted.pop().args, { kind: "protein_g", value: 145 });
await tap(byText(food, "Correct a meal"));
assert.equal(scrolled, "meal-wrap");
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
const lifting = renderWidgets("training", [widget("SetLogger", { exercise: "Back squat", sets: [[55, 5]] })]);
await tap(byText(lifting, "Log a lift"));
assert.equal(scrolled, "ex");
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
