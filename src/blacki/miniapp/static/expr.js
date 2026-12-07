// Interpreter for compiled Blacki UI expressions. Walks the IR tree; never evals.

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const truthy = (v) => v === true || (isNum(v) && v !== 0) || (typeof v === "string" && v !== "");
const rowsOf = (env, q) => (Array.isArray(env.data[q]?.rows) ? env.data[q].rows : []);

const CMP = {
  "<": (a, b) => a < b,
  "<=": (a, b) => a <= b,
  ">": (a, b) => a > b,
  ">=": (a, b) => a >= b,
  "==": (a, b) => a === b,
  "!=": (a, b) => a !== b,
};
const ARITH = {
  "+": (a, b) => a + b,
  "-": (a, b) => a - b,
  "*": (a, b) => a * b,
  "/": (a, b) => (b === 0 ? null : a / b),
};

function reduce(node, env) {
  const all = rowsOf(env, node.q);
  const rows = node.where ? all.filter((row) => truthy(evaluate(node.where, env, row))) : all;
  if (node.f === "count") return rows.length;
  if (node.f === "percent") return all.length ? Math.round((rows.length / all.length) * 100) : 0;
  if (node.f === "latest") {
    for (let i = rows.length - 1; i >= 0; i -= 1) {
      const v = rows[i][node.field];
      if (v != null && v !== "") return v;
    }
    return null;
  }
  const values = rows.map((r) => r[node.field]).filter(isNum);
  if (!values.length) return null;
  if (node.f === "sum") return values.reduce((t, v) => t + v, 0);
  if (node.f === "avg") return values.reduce((t, v) => t + v, 0) / values.length;
  if (node.f === "min") return Math.min(...values);
  if (node.f === "max") return Math.max(...values);
  return null;
}

export function evaluate(node, env, row = null) {
  if (!node || typeof node !== "object") return null;
  switch (node.k) {
    case "lit": return node.v;
    case "var": return env.vars[node.n] ?? null;
    case "row": return row ? row[node.f] ?? null : null;
    case "neg": { const v = evaluate(node.a, env, row); return isNum(v) ? -v : null; }
    case "bin": {
      const a = evaluate(node.l, env, row);
      const b = evaluate(node.r, env, row);
      if (CMP[node.o]) return a == null || b == null ? false : CMP[node.o](a, b);
      if (node.o === "+" && (typeof a === "string" || typeof b === "string")) return `${a ?? ""}${b ?? ""}`;
      return isNum(a) && isNum(b) && ARITH[node.o] ? ARITH[node.o](a, b) : null;
    }
    case "fn": {
      if (node.f === "round") {
        const v = evaluate(node.a, env, row);
        if (!isNum(v)) return null;
        const p = 10 ** (node.d || 0);
        return Math.round(v * p) / p;
      }
      if (node.f === "or") {
        for (const arg of node.a) {
          const v = evaluate(arg, env, row);
          if (v != null && v !== "") return v;
        }
        return null;
      }
      return reduce(node, env);
    }
    default: return null;
  }
}

export function formatValue(v) {
  if (v == null || v === "") return "–";
  if (typeof v === "boolean") return v ? "Yes" : "No";
  if (isNum(v)) {
    const rounded = Math.abs(v) >= 100 ? Math.round(v) : Math.round(v * 10) / 10;
    return rounded.toLocaleString("en-GB");
  }
  return String(v);
}

export function initialVars(vars, env) {
  const out = {};
  for (const [name, spec] of Object.entries(vars || {})) {
    out[name] = spec.init ? (evaluate(spec.init, { vars: {}, data: env.data }, null) ?? 0) : spec.value;
  }
  return out;
}
