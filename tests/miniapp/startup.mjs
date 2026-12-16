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
  append(...nodes) { this.children.push(...nodes); }
  prepend(...nodes) { this.children.unshift(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(key, value) { this[key] = value; }
  showModal() { this.open = true; }
  close() { this.open = false; this.dispatchEvent(new Event("close")); }
  remove() { document.body.children = document.body.children.filter(c => c !== this); }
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
    createElement: () => new Element(), createTextNode: text => new Element(text),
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
const all = node => [node, ...node.children.flatMap(all)];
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
const save = all(editor.main).find(node => node.type === "button");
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
const personal = { id: "my-sleep", title: "My <sleep>", kind: "agent", pinned: true };
const personalPage = { ...page(personal.id), ...personal, version: 4 };
personalPage.ir.queries = { nights: { source: "health.sleep", params: { days: 7 } } };
const updatedNav = { pages: [...nav.pages, forYou, personal] };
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
assert.deepEqual(myHome.requests[7].body, { action: "page.pin", page: personal.id, args: { pinned: false } });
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
