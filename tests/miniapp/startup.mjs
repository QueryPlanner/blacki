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
