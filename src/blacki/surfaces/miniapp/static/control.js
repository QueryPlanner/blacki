// Private read-only activity. Deliberately outside the agent-authored page language.
import { h } from "./render.js";

function when(instant, zone) {
  const date = new Date(typeof instant === "number" ? instant * 1000 : instant);
  if (Number.isNaN(date.getTime())) return "Time unavailable";
  const options = { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZoneName: "short" };
  try {
    return date.toLocaleString("en-GB", { ...options, timeZone: zone || undefined });
  } catch {
    return date.toLocaleString("en-GB", options);
  }
}

function copyCommand(text, ui) {
  return h("button", {
    type: "button", class: "control-copy", "aria-label": "Copy " + text,
    onclick: async () => {
      try {
        await navigator.clipboard.writeText(text);
        ui.toast("Copied. Send it in the main chat with Blacki.");
      } catch {
        ui.toast("Long-press the command to copy it.");
      }
    },
  }, h("code", {}, text), "Copy");
}

const note = text => h("p", { class: "sub" }, text);
const line = (title, ...children) => h("li", {}, h("h3", {}, title), children);
const section = (name, entries, empty) => h("section", {},
  h("h2", {}, name, h("span", {}, entries.length)),
  entries.length ? h("ul", {}, entries) : note(empty));

function taskRow(task, ui) {
  const { id, version, status, goal, result, step, decision, due, attempts, budget, deadline } = task;
  const watch = due != null;
  const active = status === "active";
  const command = active ? "pause" : ["paused", "blocked"].includes(status) ? "resume" : null;
  return line(goal,
    note([watch ? "Price watch" : "Task", status, "#" + id + " v" + version].join(" · ")),
    decision && h("p", { class: "control-decision" }, decision),
    result && h("p", {}, "Last result · " + result),
    step && note(step),
    watch && note(attempts + " of " + budget + " checks used"),
    watch && active && note(due < deadline && attempts < budget
      ? "Next check · " + when(due) : "No further checks scheduled"),
    h("div", { class: "row-actions" },
      copyCommand("/task show " + id, ui),
      command && copyCommand("/task " + command + " " + id + " v" + version, ui)));
}

function reminderRow(reminder) {
  return line(reminder.message, note(reminder.recurrence_text || "Repeating reminder"),
    h("p", {}, "Next · " + when(reminder.trigger_time, reminder.timezone_name)));
}

function outcome(state) {
  return ["unknown", "uncertain"].includes(state) ? "Delivery unconfirmed" : "Delivery " + state;
}

export function renderControl(data, ui) {
  const review = data.skills.map(skill => line(
    skill.kind === "app" ? "App price watch template" : "Crypto price watch template",
    note("Private skill · v" + skill.version + " · Every " + skill.minutes + " min, up to " + skill.checks + " checks"),
    note("Review in Telegram before approving this version."),
    copyCommand("/skill show " + skill.source, ui)));
  const problems = data.failures.map(run => line(run.message,
    note("Reminder · " + when(run.trigger_time)), h("p", {}, outcome(run.state))));
  for (const delivery of data.deliveries) {
    problems.push(line(outcome(delivery.state),
      note(delivery.total + (delivery.total === 1 ? " recent Telegram reply" : " recent Telegram replies"))));
  }
  const open = [];
  for (const task of data.tasks) {
    const group = ["blocked", "expired", "exhausted"].includes(task.status) ? problems : task.decision ? review : open;
    group.push(taskRow(task, ui));
  }
  return h("div", { class: "wrap control-view" },
    h("div", { class: "page-head" }, h("div", { class: "control-head" },
      h("h1", {}, "Agent activity"),
      h("button", { type: "button", class: "btn ghost", onclick: () => ui.reload() }, "Refresh")),
      note("Main private chat only. Copy a command and send it in Telegram to act.")),
    section("For your review", review, "No pending decisions or skill reviews."),
    section("Needs attention", problems, "No recent failures or blocked tasks."),
    section("Active and paused", open, "No open tasks or price watches."),
    section("Recurring reminders", data.reminders.map(reminderRow), "No verified recurring reminders."),
    note("Shows up to 30 tasks and 30 reminders, 20 pending skills and the last 20 reminder issues from the past week."));
}
