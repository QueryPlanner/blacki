// Private owner controls. Deliberately outside the agent-authored page language.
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

function editButton(item, target, action, ui, api, clock) {
  const label = { pause: "Pause", resume: "Resume", time: "Change time" }[action];
  const title = target === "task" ? item.goal : item.message;
  const button = h("button", { type: "button", class: "btn ghost", "aria-label": label + " " + title }, label);
  button.addEventListener("click", async () => {
    if (button.disabled) return;
    const value = clock?.value;
    if (clock && (!value || value === item.clock)) {
      ui.toast("Choose a different time first.");
      return;
    }
    button.disabled = true;
    try {
      const prompt = clock
        ? "Move “" + title + "” to " + value + " " + item.timezone_name + " on the same days?" + (item.paused ? " It will stay paused." : "")
        : label + " “" + title + "”?" + (target === "reminder" && action === "resume" ? " Missed runs will be skipped." : "");
      if (!(await ui.confirm(prompt))) return;
      await api.control({ target, action, id: item.id, version: item.version, confirmed: true, ...(clock && { clock: value }) });
      ui.toast(clock ? "Time changed" : action === "pause" ? "Paused" : "Resumed");
      ui.reload();
    } catch (err) {
      ui.toast(err.message || "Refresh activity to check what changed.");
    } finally {
      button.disabled = false;
    }
  });
  return button;
}

function taskRow(task, ui, api) {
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
      command && editButton(task, "task", command, ui, api)));
}

function instructions(message, customRule) {
  const plain = message.trim().replace(/\s+/gu, " ");
  const characters = Array.from(plain);
  const clipped = characters.length > 120;
  let preview = plain;
  if (clipped) {
    const prefix = characters.slice(0, 120).join("");
    const boundary = prefix.lastIndexOf(" ");
    const whole = characters[120] === " " || boundary < 1 ? prefix : prefix.slice(0, boundary);
    preview = whole.trimEnd() + "…";
  }
  const disclosure = (clipped || customRule) && h("details", { class: "reminder-details" },
    h("summary", {}, clipped ? "Full instructions" : "Schedule details"),
    clipped && h("p", {}, message),
    customRule && h("code", {}, "Schedule rule · " + customRule));
  return { preview, disclosure };
}

function reminderRow(reminder, ui, api) {
  const rule = reminder.custom_rule || reminder.recurrence_text?.match(/^cron:\s*(.+)$/i)?.[1];
  const cadence = rule ? "Custom schedule" : reminder.recurrence_text || "Repeating reminder";
  const schedule = cadence + (reminder.clock ? " at " + reminder.clock : "");
  const { preview, disclosure } = instructions(reminder.message, rule);
  const item = { ...reminder, message: preview };
  const clock = reminder.clock && h("input", {
    type: "time", value: reminder.clock, "aria-label": "Time for " + preview,
  });
  return line(schedule, h("p", { class: "reminder-preview" }, preview), disclosure,
    note([reminder.paused ? "Paused" : "Next · " + when(reminder.trigger_time, reminder.timezone_name),
      reminder.timezone_name].filter(Boolean).join(" · ")),
    h("div", { class: "row-actions" }, clock,
      clock && editButton(item, "reminder", "time", ui, api, clock),
      editButton(item, "reminder", reminder.paused ? "resume" : "pause", ui, api)));
}

function outcome(state) {
  return ["unknown", "uncertain"].includes(state) ? "Delivery unconfirmed" : "Delivery " + state;
}

export function renderControl(data, ui, api) {
  const review = data.skills.map(skill => line(
    skill.kind === "app" ? "App price watch template" : "Crypto price watch template",
    note("Private skill · v" + skill.version + " · Every " + skill.minutes + " min, up to " + skill.checks + " checks"),
    note("Review in Telegram before approving this version."),
    copyCommand("/skill show " + skill.source, ui)));
  const problems = data.failures.map(run => {
    const { preview, disclosure } = instructions(run.message);
    return line(preview, disclosure, note("Reminder · " + when(run.trigger_time)), h("p", {}, outcome(run.state)));
  });
  for (const delivery of data.deliveries) {
    problems.push(line(outcome(delivery.state),
      note(delivery.total + (delivery.total === 1 ? " recent Telegram reply" : " recent Telegram replies"))));
  }
  const open = [];
  for (const task of data.tasks) {
    const group = ["blocked", "expired", "exhausted"].includes(task.status) ? problems : task.decision ? review : open;
    group.push(taskRow(task, ui, api));
  }
  return h("div", { class: "wrap control-view" },
    h("div", { class: "page-head" }, h("div", { class: "control-head" },
      h("h1", {}, "Agent activity"),
      h("button", { type: "button", class: "btn ghost", onclick: () => ui.reload() }, "Refresh")),
      note("Main private chat only. Review skill proposals in Telegram.")),
    section("For your review", review, "No pending decisions or skill reviews."),
    section("Needs attention", problems, "No recent failures or blocked tasks."),
    section("Active and paused", open, "No open tasks or price watches."),
    section("Recurring reminders", data.reminders.map(reminder => reminderRow(reminder, ui, api)), "No verified recurring reminders."),
    note("Shows up to 30 tasks and 30 reminders, 20 pending skills and the last 20 reminder issues from the past week."));
}
