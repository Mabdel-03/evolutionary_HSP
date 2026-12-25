#!/usr/bin/env node
/* build-results-page.mjs — generates results-site/index.html, a fully self-contained
 * static results page for the synaptic learning-rule sweep.
 *
 *   node analysis/build-results-page.mjs results/<dirA> results/<dirB> ...
 *
 * Zero dependencies. Deterministic: identical inputs produce byte-identical output
 * (the only date on the page is the `generated` stamp read from summary.json).
 * Each run dir must contain summary.json + manifest.resolved.json + meta.json and
 * usually gate.md; a dir whose summary.json is missing (e.g. a Mode II run still
 * being written) is skipped with a warning and its sections are omitted.
 */
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join, resolve, dirname, basename } from "node:path";
import { fileURLToPath } from "node:url";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const OUT_DIR = join(REPO, "results-site");
const OUT = join(OUT_DIR, "index.html");
const SPEC_FILE = "synaptic_learning_rules_implementation_spec.md";

/* ---------------------------------------------------------------- rule registry */

const RULES = {
  frozen: { c: "C0", code: "C0", name: "Frozen weights", short: "frozen (C0)", family: "control" },
  oracle_gradient: { c: "C1", code: "C1", name: "True-gradient oracle", short: "oracle (C1)", family: "oracle" },
  hebbian: { c: "C2", code: "C2", name: "Pure Hebbian", short: "Hebbian (C2)", family: "classical" },
  oja: { c: "C3", code: "C3", name: "Oja-normalized Hebbian", short: "Oja (C3)", family: "classical" },
  bcm: { c: "C4", code: "C4", name: "BCM / metaplastic", short: "BCM (C4)", family: "classical" },
  stdp_pair: { c: "C5", code: "C5", name: "Pair-based STDP", short: "STDP (C5)", family: "classical" },
  hsp_first_last: { c: "C6", code: "C6", name: "First–last HSP (legacy formula)", short: "legacy HSP (C6)", family: "hsp" },
  hsp_first_last_legacy_projected: { c: "C6", code: "C6p", name: "Legacy HSP + W≥0 projection", short: "legacy+projection", family: "control" },
  hsp_first_last_projected: { c: "C6", code: "C6*", name: "Pipeline HSP (projected) — baseline", short: "pipeline HSP (C6)", family: "hsp" },
  hsp_first_last_reserved_injection: { c: "C6", code: "C6r", name: "Reserved-injection control", short: "reserved-injection", family: "control" },
  hsp_late_only: { c: "C7", code: "C7", name: "Late-only HSP", short: "late-only HSP (C7)", family: "hsp" },
  hsp_late_minus_early: { c: "C8", code: "C8", name: "Late-minus-early HSP", short: "late−early HSP (C8)", family: "hsp" },
  eligibility_three_factor: { c: "C9", code: "C9", name: "Three-factor eligibility", short: "eligibility (C9)", family: "classical" },
  hsp_error_gated: { c: "C10", code: "C10", name: "Error-gated HSP", short: "error-gated HSP (C10)", family: "hsp" },
  random_norm_matched: { c: "—", code: "Rnd", name: "Norm-matched random control", short: "random norm-matched", family: "control" },
  hsp_first_last_effective: { c: "C6e", code: "C6e", name: "First–last HSP, effective-weight space", short: "effective HSP (C6e)", family: "hsp" },
  hsp_error_gated_effective: { c: "C10e", code: "C10e", name: "Error-gated HSP, effective-weight space", short: "effective gated (C10e)", family: "hsp" },
  hsp_dale_typed: { c: "C11", code: "C11", name: "Type-conditioned HSP", short: "type-conditioned (C11)", family: "dale" },
  inhibitory_homeostatic: { c: "C12", code: "C12", name: "Inhibitory homeostatic (Vogels-style)", short: "inhib. homeostatic (C12)", family: "dale" },
  late_D2D3: { c: "§32-10", code: "D10", name: "C7 + D2/D3 development", short: "C7+D2D3 (§32-10)", family: "hsp" },
  late_fulldev: { c: "§32-11", code: "D11", name: "C7 + full development", short: "C7+fulldev (§32-11)", family: "hsp" },
};
/* A Dale arm is `<ruleId>__dale[...]`: it inherits its rule's metadata and is marked, so
 * the same rule appears under both constraints with one recognisable label. */
const ruleOf = (id) => {
  if (RULES[id]) return RULES[id];
  const m = /^(.*?)__dale(.*)$/.exec(id);
  if (m && RULES[m[1]]) {
    const b = RULES[m[1]], tag = m[2] ? m[2].replace(/^_/, " ") : "";
    return { ...b, code: b.code + "ᴰ", name: `${b.name} under Dale's law${tag}`,
      short: `${b.short} · Dale${tag}` };
  }
  return { c: "—", code: id.slice(0, 4), name: id, short: id, family: "other" };
};

/* Series styling. Solid categorical hues were validated (CVD ΔE, normal-vision floor,
 * 3:1 contrast) against the chart surface #111725; controls/reference arms are dashed
 * so dash pattern is a second identity channel on top of hue. */
const SERIES = {
  oracle_gradient: { color: "#e8edf5", dash: "7 4", width: 2 },
  hsp_late_minus_early: { color: "#14a371", dash: "", width: 2 },
  hsp_first_last: { color: "#9085e9", dash: "", width: 2 },
  hsp_error_gated: { color: "#c98500", dash: "", width: 2 },
  hsp_late_only: { color: "#d55181", dash: "5 4", width: 2 },
  hsp_first_last_projected: { color: "#3987e5", dash: "", width: 2.6 },
  hsp_first_last_legacy_projected: { color: "#8091ab", dash: "6 3", width: 1.5 },
  hsp_first_last_reserved_injection: { color: "#62a0a8", dash: "6 3", width: 1.5 },
  random_norm_matched: { color: "#a89968", dash: "2 3", width: 1.5 },
  frozen: { color: "#8a99b0", dash: "2 4", width: 1.7 },
  stdp_pair: { color: "#d95926", dash: "", width: 1.7 },
  hebbian: { color: "#17a2b8", dash: "", width: 1.7 },
  oja: { color: "#e66767", dash: "", width: 1.7 },
  bcm: { color: "#c26ad2", dash: "", width: 1.7 },
  eligibility_three_factor: { color: "#7aa444", dash: "", width: 1.7 },
};
const FALLBACK_COLORS = ["#3987e5", "#d95926", "#14a371", "#c98500", "#d55181", "#9085e9", "#17a2b8", "#e66767"];
function seriesOf(armId) {
  if (SERIES[armId]) return SERIES[armId];
  // deterministic fallback for unknown arms
  let h = 0;
  for (const ch of armId) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return { color: FALLBACK_COLORS[h % FALLBACK_COLORS.length], dash: "3 3", width: 1.5 };
}
const FAMILY_COLORS = { hsp: "#3987e5", classical: "#d95926", control: "#8a99b0", oracle: "#e8edf5", dale: "#2fa88a", other: "#c26ad2" };

/* ---------------------------------------------------------------- tiny helpers */

const isNum = (x) => typeof x === "number" && Number.isFinite(x);
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const pct = (x, d = 1) => (isNum(x) ? (x * 100).toFixed(d) + "%" : "—");
const pp = (x, d = 1) => (isNum(x) ? (x >= 0 ? "+" : "") + (x * 100).toFixed(d) + "pp" : "—");
const sigf = (x) => (isNum(x) ? x.toFixed(2) : "—");
const f3 = (x) => (isNum(x) ? x.toFixed(3) : "—");
const ciPP = (ci) => (ci && isNum(ci.lo) && isNum(ci.hi)
  ? `[${(ci.lo * 100).toFixed(1)}, ${(ci.hi * 100).toFixed(1)}]` : "—");
const shortGit = (g) => (typeof g === "string" ? g.slice(0, 9) : "—");
const byNum = (a, b) => a - b;

function sortedEntries(obj) { return Object.keys(obj || {}).sort().map((k) => [k, obj[k]]); }

/* -------------------------------------------------------------------- loading */

function readJSON(p) { return JSON.parse(readFileSync(p, "utf8")); }

function loadRun(dirArg) {
  const dir = resolve(dirArg);
  const need = (f) => join(dir, f);
  const hasSummary = existsSync(need("summary.json"));
  const hasFactorial = existsSync(need("factorial.json"));
  const hasDiag36 = existsSync(need("diagnostics36.md"));
  if (!hasSummary && !hasFactorial && !hasDiag36) {
    console.warn(`[skip] ${dirArg}: no summary.json / factorial.json / diagnostics36.md yet (run still executing/aggregating?) — omitted from page`);
    return null;
  }
  const run = {
    dir,
    id: basename(dir),
    summary: hasSummary ? readJSON(need("summary.json")) : null,
    factorial: hasFactorial ? readJSON(need("factorial.json")) : null,
    diag36md: hasDiag36 ? readFileSync(need("diagnostics36.md"), "utf8") : null,
    robustness: existsSync(need("robustness.json")) ? readJSON(need("robustness.json")) : null,
    manifest: existsSync(need("manifest.resolved.json")) ? readJSON(need("manifest.resolved.json")) : null,
    meta: existsSync(need("meta.json")) ? readJSON(need("meta.json")) : null,
    gate: existsSync(need("gate.md")) ? readFileSync(need("gate.md"), "utf8") : null,
  };
  const name = run.manifest?.experiment?.name || "";
  /* Dale runs are classified FIRST. Without this a Dale Mode II run falls through to
   * `run.summary?.mode2 ? "mode2"` below, collides with the published Mode II run, and
   * whichever was listed later on the command line is silently dropped from the page —
   * gate green, run complete, section missing. */
  run.kind = /^dale/.test(name)
    ? (run.summary?.transfer ? "daleTransfer"
      /* Each Dale co-evolution run gets its own kind. They all carry summary.mode2, so a
       * single shared kind would make byKind first-wins on argument order and silently
       * drop every run but one -- the same trap that used to hide a Dale run behind the
       * published Mode II run. */
      : /_p2$/.test(name) ? "daleP2"
      : /_ei80$/.test(name) ? "daleEI"
      : /_floor$/.test(name) ? "daleFloor"
      : /_screen$/.test(name) ? "daleScreen"
      : /_sanity$/.test(name) ? "daleSanity"
      : run.summary?.mode2 ? "dale2" : "dale1")
    : run.summary?.transfer ? "transfer"
    : /devarms/.test(name) ? (run.summary?.mode2 ? "devarms2" : "devarms1")
    : /composites/.test(name) ? "composites"
    : /diagnostics36/.test(name) || (run.diag36md && !run.summary) ? "diag36"
    : (run.factorial || /factorial/.test(name)) ? "factorial"
    : run.summary?.mode2 ? "mode2"
    : /stage0/.test(name) ? "stage0"
    : /screen/.test(name) ? "screen"
    : /confirm/.test(name) ? "confirm"
    : /mode2/.test(name) ? "mode2" : "other";
  return run;
}

const KIND_LABEL = {
  stage0: "Stage 0 sanity", screen: "Stage 1 screen", confirm: "Stage 1 confirm",
  mode2: "Mode II co-evolution", devarms1: "Dev arms (§32), Mode I", devarms2: "Dev arms (§32), Mode II",
  transfer: "Mode III transfer", factorial: "Stage 2 factorial",
  composites: "Composites (Part III)", diag36: "Dev diagnostics (§36)",
  dale1: "Dale's law (§59), Mode I", dale2: "Dale's law (§59), Mode II",
  daleP2: "Dale's law (§59), weight-space control", daleEI: "Dale's law (§59), E/I ratio",
  daleFloor: "Dale's law (§59), floor modes", daleTransfer: "Dale's law (§59), transfer",
  daleScreen: "Dale's law (§59), tuning screen", daleSanity: "Dale's law (§59), enforcement gate",
};

function gateVerdict(gateMd) {
  const m = gateMd && gateMd.match(/Verdict:\s*\*\*(\w+)\*\*/);
  return m ? m[1] : null;
}
function gateName(gateMd) {
  const m = gateMd && gateMd.match(/^# Gate (\S+)/);
  return m ? m[1] : null;
}

/* Parse "- <rule>: selected <armId> (acc ...%, AULC ...; searched N configs)" lines. */
function parseSelections(gateMd) {
  const sel = {};
  if (!gateMd) return sel;
  for (const m of gateMd.matchAll(/^- ([a-z0-9_]+): selected (\S+) \(/gm)) sel[m[1]] = m[2];
  return sel;
}

/* ----------------------------------------------------------------- SVG charts */

function niceCeil(x, step) { return Math.ceil(x / step) * step; }
function niceFloor(x, step) { return Math.floor(x / step) * step; }

/* Generic line chart. series: [{sid,label,color,dash,width,pts:[{x,y,tip}]}] in draw
 * order (last on top). xTicks/yTicks: [{v,label}]. */
function lineChart({ w = 900, h = 430, padL = 58, padR = 16, padT = 14, padB = 44,
  xDomain, yDomain, xTicks, yTicks, xLabel, yLabel, series, markerR = 3 }) {
  const X = (v) => (padL + (v - xDomain[0]) / (xDomain[1] - xDomain[0]) * (w - padL - padR)).toFixed(1);
  const Y = (v) => (h - padB - (v - yDomain[0]) / (yDomain[1] - yDomain[0]) * (h - padT - padB)).toFixed(1);
  let s = `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="${esc(yLabel)} vs ${esc(xLabel)}" font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace">\n`;
  // grid + axes
  for (const t of yTicks) {
    s += `<line x1="${padL}" y1="${Y(t.v)}" x2="${w - padR}" y2="${Y(t.v)}" stroke="#1f2a3d" stroke-width="1"/>` +
      `<text x="${padL - 8}" y="${Y(t.v)}" dy="3.5" text-anchor="end" font-size="10.5" fill="#5c6a82">${esc(t.label)}</text>\n`;
  }
  for (const t of xTicks) {
    s += `<line x1="${X(t.v)}" y1="${h - padB}" x2="${X(t.v)}" y2="${h - padB + 4}" stroke="#5c6a82" stroke-width="1"/>` +
      `<text x="${X(t.v)}" y="${h - padB + 16}" text-anchor="middle" font-size="10.5" fill="#5c6a82">${esc(t.label)}</text>\n`;
  }
  s += `<line x1="${padL}" y1="${h - padB}" x2="${w - padR}" y2="${h - padB}" stroke="#2a3850" stroke-width="1"/>`;
  s += `\n<text x="${(padL + w - padR) / 2}" y="${h - 8}" text-anchor="middle" font-size="11" fill="#8a99b0">${esc(xLabel)}</text>\n`;
  s += `<text x="14" y="${(padT + h - padB) / 2}" text-anchor="middle" font-size="11" fill="#8a99b0" transform="rotate(-90 14 ${(padT + h - padB) / 2})">${esc(yLabel)}</text>\n`;
  // series
  for (const ser of series) {
    const pts = ser.pts.filter((p) => isNum(p.x) && isNum(p.y));
    if (!pts.length) continue;
    const d = pts.map((p, i) => `${i ? "L" : "M"}${X(p.x)} ${Y(p.y)}`).join(" ");
    s += `<g class="series" data-sid="${esc(ser.sid)}">`;
    s += `<path d="${d}" fill="none" stroke="${ser.color}" stroke-width="${ser.width}"` +
      (ser.dash ? ` stroke-dasharray="${ser.dash}"` : "") + ` stroke-linecap="round" stroke-linejoin="round"/>`;
    for (const p of pts) {
      s += `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="${markerR}" fill="${ser.color}">` +
        (p.tip ? `<title>${esc(p.tip)}</title>` : "") + `</circle>`;
    }
    // wide invisible hover target carrying the series name
    s += `<path d="${d}" fill="none" stroke="#000" stroke-opacity="0" stroke-width="11" pointer-events="stroke" class="hit"><title>${esc(ser.label)}</title></path>`;
    s += `</g>\n`;
  }
  return s + `</svg>`;
}

/* Scatter with deterministic greedy label placement. pts: [{x,y,label,color,tip}] */
function scatterChart({ w = 900, h = 400, padL = 58, padR = 20, padT = 16, padB = 46,
  xDomain, yDomain, xTicks, yTicks, xLabel, yLabel, pts, guides = [] }) {
  const X = (v) => padL + (v - xDomain[0]) / (xDomain[1] - xDomain[0]) * (w - padL - padR);
  const Y = (v) => h - padB - (v - yDomain[0]) / (yDomain[1] - yDomain[0]) * (h - padT - padB);
  let s = `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="${esc(yLabel)} vs ${esc(xLabel)}" font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace">\n`;
  for (const t of yTicks) {
    s += `<line x1="${padL}" y1="${Y(t.v).toFixed(1)}" x2="${w - padR}" y2="${Y(t.v).toFixed(1)}" stroke="#1f2a3d"/>` +
      `<text x="${padL - 8}" y="${Y(t.v).toFixed(1)}" dy="3.5" text-anchor="end" font-size="10.5" fill="#5c6a82">${esc(t.label)}</text>\n`;
  }
  for (const t of xTicks) {
    s += `<line x1="${X(t.v).toFixed(1)}" y1="${padT}" x2="${X(t.v).toFixed(1)}" y2="${h - padB}" stroke="#151d2e"/>` +
      `<text x="${X(t.v).toFixed(1)}" y="${h - padB + 16}" text-anchor="middle" font-size="10.5" fill="#5c6a82">${esc(t.label)}</text>\n`;
  }
  for (const g of guides) {
    s += `<line x1="${X(g.x).toFixed(1)}" y1="${padT}" x2="${X(g.x).toFixed(1)}" y2="${h - padB}" stroke="#3a4a63" stroke-dasharray="3 4"/>` +
      `<text x="${(X(g.x) + 5).toFixed(1)}" y="${padT + 11}" font-size="10" fill="#5c6a82">${esc(g.label)}</text>\n`;
  }
  s += `<line x1="${padL}" y1="${h - padB}" x2="${w - padR}" y2="${h - padB}" stroke="#2a3850"/>`;
  s += `\n<text x="${(padL + w - padR) / 2}" y="${h - 8}" text-anchor="middle" font-size="11" fill="#8a99b0">${esc(xLabel)}</text>\n`;
  s += `<text x="14" y="${(padT + h - padB) / 2}" text-anchor="middle" font-size="11" fill="#8a99b0" transform="rotate(-90 14 ${(padT + h - padB) / 2})">${esc(yLabel)}</text>\n`;
  const placed = [];
  const ordered = [...pts].sort((a, b) => (a.x - b.x) || (a.y - b.y) || (a.label < b.label ? -1 : 1));
  for (const p of ordered) { // pass 1: all marks
    s += `<circle cx="${X(p.x).toFixed(1)}" cy="${Y(p.y).toFixed(1)}" r="4.5" fill="${p.color}" stroke="#111725" stroke-width="1.5">` +
      (p.tip ? `<title>${esc(p.tip)}</title>` : "") + `</circle>\n`;
  }
  for (const p of ordered) { // pass 2: labels on top, so no mark can cover them
    const cx = X(p.x), cy = Y(p.y);
    if (!p.labeled) continue; // unlabeled points carry their identity in the hover tooltip
    // greedy label placement: to the right; push down while colliding; flip left at edge;
    // clamp inside the plot area
    let lx = cx + 8, ly = Math.min(cy + 3.5, h - padB - 5), anchor = "start";
    if (lx + p.label.length * 5.6 > w - padR) { lx = cx - 8; anchor = "end"; }
    let tries = 0;
    while (tries < 8 && placed.some((q) => Math.abs(q.y - ly) < 11 &&
      (anchor === "start" ? (lx < q.x2 + 4 && lx + p.label.length * 5.6 > q.x1 - 4)
                          : (lx - p.label.length * 5.6 < q.x2 + 4 && lx > q.x1 - 4)))) {
      ly = ly + 11 > h - padB - 5 ? ly - 11 : ly + 11; tries++;
    }
    placed.push(anchor === "start"
      ? { x1: lx, x2: lx + p.label.length * 5.6, y: ly }
      : { x1: lx - p.label.length * 5.6, x2: lx, y: ly });
    s += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-size="9.5" fill="#8a99b0" stroke="#111725" stroke-width="3" paint-order="stroke">${esc(p.label)}</text>\n`;
  }
  return s + `</svg>`;
}

function legendHTML(items, chartId) {
  const rows = items.map((it) => {
    const st = it.style;
    const line = `<svg width="26" height="10" aria-hidden="true"><line x1="1" y1="5" x2="25" y2="5" stroke="${st.color}" stroke-width="${Math.max(2, st.width)}"${st.dash ? ` stroke-dasharray="${st.dash}"` : ""} stroke-linecap="round"/></svg>`;
    return `<button class="lg" data-sid="${esc(it.sid)}" data-chart="${chartId}" type="button">${line}<span>${esc(it.label)}</span></button>`;
  });
  return `<div class="legend2" role="list">${rows.join("")}</div>`;
}

/* ------------------------------------------------------------- section builders */

function rankArms(arms) {
  return sortedEntries(arms).sort(([ida, a], [idb, b]) =>
    ((b.final_acc ?? -1) - (a.final_acc ?? -1)) || (ida < idb ? -1 : 1));
}

/* ------------------------------------------------------- Dale's law (spec §59) */

/* The genome-Dale x signed-W factorial. Only the bottom-right cell is Dale's law: the
 * top-right has a column-uniform genome but a rule that inverts effective signs within the
 * lifetime, so its circuit is not Dale-compliant. */
function daleTwoByTwo(arms) {
  const a = (id) => arms[id]?.final_acc;
  const g0s = a("hsp_first_last"), g0p = a("hsp_first_last_legacy_projected");
  const gds = a("hsp_first_last__dale"), gdp = a("hsp_first_last_legacy_projected__dale");
  if (![g0s, g0p, gds, gdp].every(isNum)) return "";
  const inter = (gds - gdp) - (g0s - g0p);
  const cell = (v, note) => `<td class="num">${pct(v)}${note ? `<span class="dim"> ${note}</span>` : ""}</td>`;
  return `
  <div class="card tight">
    <table class="tbl">
      <thead><tr><th>within-lifetime constraint</th><th>genome: signs free</th>
        <th>genome: Dale (column-uniform)</th><th>cost of Dale</th></tr></thead>
      <tbody>
        <tr><td><b>W signed</b> <span class="dim">(sign flips allowed)</span></td>
          ${cell(g0s, "published")}${cell(gds)}<td class="num">${pp(gds - g0s, 2)}</td></tr>
        <tr class="hl-decomp"><td><b>W &ge; 0</b> <span class="dim">(no sign flips)</span></td>
          ${cell(g0p, "published")}${cell(gdp, "&larr; Dale's law")}<td class="num">${pp(gdp - g0p, 2)}</td></tr>
        <tr><td><b>value of flip freedom</b></td>
          <td class="num">${pp(g0s - g0p, 2)}</td><td class="num">${pp(gds - gdp, 2)}</td>
          <td class="num"><b>${pp(inter, 2)}</b><span class="dim"> interaction</span></td></tr>
      </tbody>
    </table>
  </div>`;
}

/* The three companion Dale runs, tabulated rather than charted: each isolates one axis
 * and none of them is the headline. */
function daleCompanionSection(p2, ei, floor, num) {
  if (!p2 && !ei && !floor) return "";
  const acc = (r, id) => r?.summary?.mode2?.arms?.[id]?.final_acc;
  const pr = (r, base, id) => r?.summary?.mode2?.paired?.[base]?.[id];
  const blocks = [];

  if (p2) {
    const fam = [["hsp_first_last_projected", "hsp_first_last_effective", "C6 first-last"],
      ["hsp_error_gated", "hsp_error_gated_effective", "C10 error-gated"]];
    const rows = fam.map(([mag, eff, name]) => {
      const free = acc(p2, eff) - acc(p2, mag);
      const dale = acc(p2, eff + "__dale") - acc(p2, mag + "__dale");
      const pf = pr(p2, mag, eff), pd = pr(p2, mag + "__dale", eff + "__dale");
      return `<tr><td>${esc(name)}</td><td class="num">${pp(free, 2)}</td>` +
        `<td class="num dim">${ciPP(pf?.ci)}</td><td class="num">${pp(dale, 2)}</td>` +
        `<td class="num dim">${ciPP(pd?.ci)}</td><td class="num"><b>${pp(dale - free, 2)}</b></td></tr>`;
    }).join("\n");
    blocks.push(`<h3>Is effective-weight space a Dale result?</h3>
    <p class="sdesc">"Helps under Dale" only means something if it helps <i>more</i> under Dale.
    {magnitude, effective} &times; {free signs, Dale} at identical &eta;, two rule families.</p>
    <div class="card tight"><div class="scrollx"><table class="tbl"><thead><tr>
      <th>rule family</th><th>effect, signs free</th><th>95% CI</th>
      <th>effect, Dale</th><th>95% CI</th><th>interaction</th></tr></thead>
      <tbody>${rows}</tbody></table></div></div>
    <p class="sdesc">Both families agree in sign and effective space is worth about three times as
    much under Dale. No interval clears zero at 16 runs: the direction is established, the magnitude
    is not.</p>`);
  }

  if (ei) {
    const arms = ei.summary.mode2.arms;
    const rows = Object.entries(arms).filter(([id]) => id.endsWith("_e80")).map(([id, a]) => {
      const b = arms[id.replace(/_e80$/, "")];
      const d = a.dale || {};
      return `<tr><td class="mono">${esc(id.replace(/__dale_e80$/, ""))}</td>` +
        `<td class="num">${pct(b?.final_acc)}</td><td class="num">${pct(a.final_acc)}</td>` +
        `<td class="num">${pp(a.final_acc - (b?.final_acc ?? 0), 2)}</td>` +
        `<td class="num">${pct(d.exc_frac_neurons, 0)}</td></tr>`;
    }).join("\n");
    blocks.push(`<h3>The cortical 4:1 E/I ratio &mdash; a null, and a design lesson</h3>
    <div class="card tight"><div class="scrollx"><table class="tbl"><thead><tr>
      <th>rule</th><th>50/50 init</th><th>80/20 init</th><th>&Delta;</th>
      <th>evolved E fraction</th></tr></thead><tbody>${rows}</tbody></table></div></div>
    <p class="sdesc">The initialised ratio does not survive. Every arm ends near balance,
    <b>including frozen</b>, which does no learning at all: under Dale a sign flip flips a whole
    neuron chosen uniformly, so the operator is symmetric, its stationary distribution is 50/50, and
    200 generations relaxes there from anywhere. An <span class="m">excitatory_fraction</span> arm
    therefore tests a founder effect, not a sustained ratio, and this design cannot ask whether a 4:1
    ratio helps. Doing so needs a ratio-preserving operator &mdash; a type <i>swap</i> rather than a
    free flip.</p>`);
  }

  if (floor) {
    const arms = floor.summary.mode2.arms;
    const bases = ["hsp_first_last_projected__dale", "hsp_error_gated__dale",
      "hsp_first_last_effective__dale"];
    const rows = bases.filter((b) => arms[b]).map((b) => {
      const cell = (suf) => {
        const a = arms[b + suf];
        if (!a) return '<td class="num">—</td>';
        const p = pr(floor, b, b + suf);
        return `<td class="num">${pct(a.final_acc)}<span class="dim"> ${suf ? pp(p?.md, 2) : ""}</span></td>`;
      };
      return `<tr><td class="mono">${esc(b.replace(/__dale$/, ""))}</td>` +
        cell("") + cell("_sf3") + cell("_sf2") + "</tr>";
    }).join("\n");
    blocks.push(`<h3>How the mandatory floor is implemented</h3>
    <p class="sdesc">Under Dale the <span class="m">W&nbsp;&ge;&nbsp;0</span> projection is not
    optional, so how the barrier works becomes a question. <span class="m">soft_floor</span> raises
    the absorbing barrier off zero so a synapse cannot die outright, and is exactly the current
    <span class="m">clamp</span> in the limit <span class="m">w_floor &rarr; 0</span>.</p>
    <div class="card tight"><div class="scrollx"><table class="tbl"><thead><tr>
      <th>rule</th><th>clamp (current)</th><th>soft floor 1e&minus;3</th>
      <th>soft floor 1e&minus;2</th></tr></thead><tbody>${rows}</tbody></table></div></div>`);
  }

  return `
<section id="dale-companions">
  <div class="shead"><span class="snum">§${num}</span><h2>Dale's law &mdash; the three controls</h2></div>
  <p class="sdesc">Each isolates one axis the headline run confounds.</p>
  ${blocks.join("\n")}
</section>`;
}

function daleSection(run2, run1, num) {
  if (!run2 || !run2.summary?.mode2) return "";
  const m2 = run2.summary.mode2, arms = m2.arms || {};
  const baseId = "hsp_first_last_projected__dale";
  const paired = (m2.paired || {})[baseId] || {};
  const G = run2.manifest?.sweep?.generations;
  const ranked = rankArms(arms);

  const sub = (traj) => {
    const t = (traj || []).filter((p) => isNum(p.gen) && isNum(p.err));
    if (t.length <= 28) return t;
    const stride = Math.ceil(t.length / 28), out = [];
    for (let i = 0; i < t.length; i += stride) out.push(t[i]);
    if (out[out.length - 1] !== t[t.length - 1]) out.push(t[t.length - 1]);
    return out;
  };
  const errVals = [], genVals = [];
  const series = ranked.map(([id, a]) => {
    const st = seriesOf(id);
    const pts = sub(a.trajectory).map((p) => ({ x: p.gen, y: p.err,
      tip: `${ruleOf(id).short} — gen ${p.gen}: err ${pct(p.err)}` }));
    for (const p of pts) { errVals.push(p.y); genVals.push(p.x); }
    return { sid: id, label: ruleOf(id).short, color: st.color, dash: st.dash, width: st.width, pts };
  }).reverse();
  if (!errVals.length) return "";
  const yLo = niceFloor(Math.min(...errVals) - 0.01, 0.05);
  const yHi = niceCeil(Math.max(...errVals) + 0.01, 0.05);
  const gMax = G ?? Math.max(...genVals);
  const xStep = gMax > 120 ? 50 : 25;
  const xTicks = []; for (let g = 0; g <= gMax; g += xStep) xTicks.push({ v: g, label: String(g) });
  const yTicks = []; for (let v = yLo; v <= yHi + 1e-9; v += 0.05) yTicks.push({ v, label: (v * 100).toFixed(0) + "%" });
  const chart = lineChart({ xDomain: [0, gMax], yDomain: [yLo, yHi], xTicks, yTicks,
    xLabel: "generation", yLabel: "champion held-out error  (lower is better)",
    series, markerR: 2.2 });
  const legend = legendHTML(ranked.map(([id]) => ({ sid: id, label: ruleOf(id).short,
    style: seriesOf(id) })), "c-dale");

  const rows = ranked.map(([id, a]) => {
    const p = paired[id], isBase = id === baseId, d = a.dale || {};
    const ciPos = p && isNum(p.ci?.lo) ? (p.ci.lo > 0 ? "YES" : "no") : "—";
    return `<tr${isBase ? ' class="hl-decomp"' : ""}><td class="mono">${esc(id)}` +
      `${isBase ? ' <span class="tag">baseline</span>' : ""}` +
      `${d.enabled ? "" : ' <span class="tag">free signs</span>'}</td>` +
      `<td class="num">${pct(a.final_acc)}</td><td class="num">${isBase ? "—" : pp(p?.md, 2)}</td>` +
      `<td class="num">${isBase ? "—" : sigf(p?.sig)}</td><td class="num">${isBase ? "—" : ciPP(p?.ci)}</td>` +
      `<td class="num">${isBase ? "—" : ciPos}</td>` +
      `<td class="num">${pct(a.mean_final_density, 0)}</td>` +
      `<td class="num">${pct(d.exc_frac, 0)}</td>` +
      `<td class="num">${d.enabled ? pct(d.inhibitory_root_frac, 0) : "—"}</td>` +
      `<td class="num">${isNum(d.inverter_paths) ? d.inverter_paths.toFixed(2) : "—"}</td></tr>`;
  }).join("\n");

  /* the Mode I confirmation table, compact: it is a tuning/screening result, not a ranking */
  let modeI = "";
  if (run1 && run1.summary?.arms) {
    const a1 = run1.summary.arms;
    const b1 = (run1.summary.paired || {})["hsp_first_last_projected"] || {};
    const r1 = rankArms(a1).map(([id, a]) => {
      const p = b1[id];
      return `<tr><td class="mono">${esc(id)}</td><td class="num">${pct(a.final_acc)}</td>` +
        `<td class="num">${id === "hsp_first_last_projected" ? "—" : pp(p?.md, 2)}</td>` +
        `<td class="num">${id === "hsp_first_last_projected" ? "—" : ciPP(p?.ci)}</td></tr>`;
    }).join("\n");
    modeI = `
  <details class="card tight"><summary>Mode I under Dale (${esc(String(run1.summary.n_rows))} lifetimes,
    40 fresh paired seeds) — no rule clears the bar, exactly as on free-sign random masks</summary>
    <div class="scrollx"><table class="tbl"><thead><tr><th>arm</th><th>final acc</th>
      <th>&Delta; vs Dale baseline</th><th>95% CI</th></tr></thead><tbody>${r1}</tbody></table></div>
  </details>`;
  }

  return `
<section id="dale">
  <div class="shead"><span class="snum">§${num}</span><h2>Dale's law — does a sign-constrained circuit still learn?</h2></div>
  <p class="sdesc">Dale's law says a neuron is excitatory or inhibitory and its whole fan-out carries
  that type. Here the sender is the column of <span class="m">M</span>, so the law has two halves:
  <b>structural</b> (every column sign-uniform) and <b>plastic</b> (no synapse's effective coefficient
  <span class="m">M·W</span> may change sign within a lifetime). Every pipeline rule already satisfies
  the second by the <span class="m">W&nbsp;&ge;&nbsp;0</span> projection; the verbatim legacy rule does
  not, and that violation is the published +13.3pp. Crossing the two constraints separates them.
  Projection only rewrites the signs of already-live cells, so a Dale arm and its free-sign twin share
  their edge set, initial weights, tasks and samples bit-exactly and differ only in the sign pattern.</p>
  ${daleTwoByTwo(arms)}
  <p class="sdesc" style="margin-top:14px">Champion held-out error per generation over
  ${esc(String(gMax))} generations. All arms share initial populations and task schedules with the
  Mode II run above by stream construction; the two free-sign arms reproduce it bit-for-bit.</p>
  <div class="card tight chartwrap" data-chart="c-dale"><div class="scrollx"><div class="chartmin">${chart}</div></div>
  ${legend}</div>
  <p class="sdesc" style="margin-top:14px">Final scores against the Dale pipeline baseline
  (<span class="m">${esc(baseId)}</span>). <b>exc</b> is the excitatory share of a champion's live
  synapses; <b>inh root</b> the share of champions whose ROOT neuron evolved inhibitory, which under
  Dale commits its entire fan-out; <b>inv</b> the mean count of disynaptic sign inverters
  <span class="m">input &rarr; latent &rarr; OUT</span>, the detour a Dale circuit must build to reach
  a coefficient whose sign its sender's type forbids.</p>
  <div class="card tight"><div class="scrollx"><table class="tbl">
    <thead><tr><th>arm</th><th>final acc</th><th>&Delta;</th><th>sig</th><th>95% CI</th><th>CI&gt;0</th>
      <th>dens</th><th>exc</th><th>inh root</th><th>inv</th></tr></thead>
    <tbody>${rows}</tbody></table></div></div>
  ${modeI}
</section>`;
}

function runId(r) { return r.summary?.run_id || r.factorial?.run_id || r.meta?.run_id || r.id; }

function headerSection(runs, insights, generatedBullets) {
  const provRows = runs.map((r) => {
    const verdict = gateVerdict(r.gate);
    const stage = KIND_LABEL[r.kind] || r.kind;
    const rows = r.summary?.n_rows ?? r.factorial?.n_rows;
    return `<tr><td>${esc(stage)}</td><td class="mono">${esc(runId(r))}</td>` +
      `<td class="mono">${esc(shortGit(r.meta?.git))}${r.meta?.gitDirty ? '<span class="dim">*</span>' : ""}</td>` +
      `<td class="mono">${esc(r.meta?.node ?? "—")}</td>` +
      `<td class="num">${isNum(rows) ? rows.toLocaleString("en-US") : "—"}</td>` +
      `<td>${verdict ? `<span class="chip ${verdict === "PASS" ? "ok" : "bad"}">${esc(verdict)}</span>`
        : gateName(r.gate) ? `<span class="chip mut">${esc(gateName(r.gate))}</span>` : '<span class="dim">—</span>'}</td></tr>`;
  }).join("\n");
  const bullets = [
    ...generatedBullets.map((b) => `<li>${b}</li>`),
    ...insights.map((b) => `<li>${esc(b)}</li>`),
  ].join("\n");
  return `
<header>
  <div class="eyebrow"><span class="dot"></span> learning-rule sweep · Mode I fixed-mask · Mode II co-evolution · Mode III transfer
    <a class="backlink" href="../">&larr; back to the simulator</a></div>
  <h1>Synaptic learning-rule sweep — results</h1>
  <p class="thesis">The simulator's evolved circuits learn within a lifetime using a single legacy two-signal
  heterosynaptic rule. This sweep asks whether that formula is special: it runs the spec's candidate rules
  <b>C0–C10</b> — frozen weights, a true-gradient oracle, classical rules (Hebbian, Oja, BCM, STDP,
  three-factor eligibility) and heterosynaptic variants (first–last, late-only, late-minus-early, error-gated) —
  through one shared update pipeline, under paired random streams. <b>Mode I</b> trains on fixed random masks
  (rule quality in isolation); <b>Mode II</b> lets each rule co-evolve with topology over generations;
  <b>Mode III</b> re-trains every evolved champion under every other rule to ask whether champions are
  rule-specific teaching circuits. Later phases add the spec §32 developmental composite arms and a Stage 2
  factorial over structural modules. Accuracy is held-out; comparisons are paired with bootstrap CIs.</p>
  <div class="scrollx"><table class="res prov">
    <thead><tr><th>run</th><th>run id</th><th>git</th><th>node</th><th>rows</th><th>gate</th></tr></thead>
    <tbody>${provRows}</tbody>
  </table></div>
  <p class="hint">* working tree dirty at run time (staged sweep amendments; manifests are committed with results).</p>
</header>

<section id="findings">
  <div class="shead"><span class="snum">§1</span><h2>Headline findings</h2></div>
  <ul class="findings">
${bullets}
  </ul>
</section>`;
}

function stage0Section(run, num) {
  if (!run) return "";
  const arms = run.summary.arms || {};
  const decomp = new Set(["hsp_first_last", "hsp_first_last_legacy_projected", "hsp_first_last_projected"]);
  const rows = rankArms(arms).map(([id, a]) => {
    const cls = decomp.has(id) ? ' class="hl-decomp"' : id === "oracle_gradient" ? ' class="hl-oracle"' : id === "frozen" ? ' class="hl-floor"' : "";
    const tag = decomp.has(id) ? ' <span class="tag">decomposition</span>' : "";
    return `<tr${cls}><td class="mono">${esc(id)}${tag}</td><td>${esc(ruleOf(a.rule_id || id).name)}</td>` +
      `<td class="num">${pct(a.final_acc)}</td><td class="num">${pct(a.aulc)}</td>` +
      `<td class="num">${f3(a.align)}</td><td class="num">${pct(a.root_injection_rate, 0)}</td>` +
      `<td class="num">${pct(a.clip_rate, 1)}</td><td class="num dim">${a.n_lifetimes ?? "—"}</td></tr>`;
  }).join("\n");
  return `
<section id="stage0">
  <div class="shead"><span class="snum">§${num}</span><h2>Stage 0 — sanity gate on fixed random masks</h2></div>
  <p class="sdesc">Eight arms, ${esc(String(Object.values(arms)[0]?.n_lifetimes ?? "—"))} paired lifetimes each,
  50 training samples per lifetime. The gate asks three things: does a learning signal exist at all
  (oracle vs frozen), is the shared pipeline faithful to the legacy formula, and does update <i>energy</i>
  alone explain the legacy rule (norm-matched random control)? The highlighted rows are the three-baseline
  decomposition: legacy formula &rarr; + W&ge;0 projection &rarr; + shared pipeline/streams.</p>
  <div class="card tight"><div class="scrollx"><table class="res">
    <thead><tr><th>arm</th><th>rule</th><th>final acc</th><th>AULC</th><th>align</th><th>inj rate</th><th>clip rate</th><th>n</th></tr></thead>
    <tbody>${rows}</tbody>
  </table></div></div>
  <div class="note goodb"><b>Gate 0 verdict: PASS.</b> Oracle&gt;frozen holds (+4.9pp, sig 3.3, CI&gt;0);
  the projection and pipeline steps are free (both +1.7pp n.s. vs legacy, and bit-identical to each other);
  the random control is indistinguishable from the legacy formula on these masks. Random unevolved topology is a
  floor-effect testbed — even the oracle only reaches 48%.</div>
</section>`;
}

function confirmSection(run, num) {
  if (!run) return "";
  const arms = run.summary.arms || {};
  const ranked = rankArms(arms);
  const baseId = Object.keys(run.summary.paired || {})[0] || "hsp_first_last_projected";
  const paired = (run.summary.paired || {})[baseId] || {};

  // ----- learning-curve chart
  const accVals = [];
  for (const [, a] of ranked) for (const c of a.checkpoints || []) if (isNum(c.acc)) accVals.push(c.acc);
  const yLo = niceFloor(Math.min(...accVals) - 0.005, 0.01);
  const yHi = niceCeil(Math.max(...accVals) + 0.005, 0.01);
  const cpNs = (ranked[0]?.[1]?.checkpoints || []).map((c) => c.n);
  const xTicks = cpNs.map((n) => ({ v: Math.log10(n), label: String(n) }));
  const yTicks = [];
  for (let v = yLo; v <= yHi + 1e-9; v += 0.02) yTicks.push({ v, label: (v * 100).toFixed(0) + "%" });
  const series = ranked.map(([id, a]) => {
    const st = seriesOf(id);
    return {
      sid: id, label: ruleOf(id).short, color: st.color, dash: st.dash, width: st.width,
      pts: (a.checkpoints || []).filter((c) => isNum(c.acc)).map((c) => ({
        x: Math.log10(c.n), y: c.acc,
        tip: `${ruleOf(id).short} — n=${c.n}: ${pct(c.acc)}` +
          (c.acc_ci && isNum(c.acc_ci.lo) && isNum(c.acc_ci.hi)
            ? ` (95% CI ${pct(c.acc + c.acc_ci.lo)}–${pct(c.acc + c.acc_ci.hi)})` : ""),
      })),
    };
  }).reverse(); // draw best-ranked last (on top)
  const chart = lineChart({
    xDomain: [Math.log10(cpNs[0] ?? 1) - 0.06, Math.log10(cpNs[cpNs.length - 1] ?? 50) + 0.06],
    yDomain: [yLo, yHi], xTicks, yTicks,
    xLabel: "training samples seen (log scale)", yLabel: "held-out accuracy", series,
  });
  const legend = legendHTML(ranked.map(([id]) => ({ sid: id, label: ruleOf(id).short, style: seriesOf(id) })), "c-curves");

  // ----- ranking table vs pipeline baseline
  const tblRows = ranked.map(([id, a]) => {
    const p = paired[id];
    const isBase = id === baseId;
    const bitIdentical = p && p.md === 0 && p.sdd === 0;
    const ciPos = p && isNum(p.ci?.lo) ? (p.ci.lo > 0 ? "YES" : "no") : "—";
    return `<tr${isBase ? ' class="hl-decomp"' : ""}><td class="mono">${esc(id)}${isBase ? ' <span class="tag">baseline</span>' : ""}${bitIdentical && !isBase ? ' <span class="tag warn">bit-identical</span>' : ""}</td>` +
      `<td class="num">${pct(a.final_acc)}</td><td class="num">${pct(a.aulc)}</td>` +
      `<td class="num">${isBase ? "—" : pp(p?.md, 2)}</td><td class="num">${isBase ? "—" : sigf(p?.sig)}</td>` +
      `<td class="num">${isBase ? "—" : ciPP(p?.ci)}</td><td class="num">${isBase ? "—" : ciPos}</td></tr>`;
  }).join("\n");

  return `
<section id="confirm">
  <div class="shead"><span class="snum">§${num}</span><h2>Stage 1 — confirm run: learning curves &amp; ranking</h2></div>
  <p class="sdesc">The 15 arms selected by the screen, re-run on <b>40 fresh paired seeds</b>
  (${esc(String(ranked[0]?.[1]?.n_lifetimes ?? "—"))} lifetimes per arm). Held-out accuracy vs training samples seen;
  the oracle (long dash) is the attainable ceiling and frozen weights (dots) the floor. Dashed series are
  controls/ablations. <span class="m">late-only HSP (C7)</span> is <b>bit-identical</b> to the pipeline baseline
  on every one of its 120 paired lifetimes, so its dashed magenta curve lies exactly on the blue baseline.
  Hover a legend entry or a line to isolate a series.</p>
  <div class="card tight chartwrap" data-chart="c-curves"><div class="scrollx"><div class="chartmin">${chart}</div></div>
  ${legend}</div>
  <p class="sdesc" style="margin-top:14px">Paired deltas vs the pipeline baseline
  (<span class="m">${esc(baseId)}</span>), final checkpoint (50 samples), bootstrap 95% CIs.
  No local rule clears the CI&gt;0 bar; the ranking below is by point estimate.</p>
  <div class="card tight"><div class="scrollx"><table class="res">
    <thead><tr><th>arm</th><th>final acc</th><th>AULC</th><th>&Delta; vs baseline</th><th>sig</th><th>95% CI (pp)</th><th>CI&gt;0</th></tr></thead>
    <tbody>${tblRows}</tbody>
  </table></div></div>
</section>`;
}

function screenSection(run, num) {
  if (!run) return "";
  const arms = run.summary.arms || {};
  const sel = parseSelections(run.gate);
  // group tunable arms by base rule
  const grids = new Map(); const fixed = [];
  for (const [armId, a] of sortedEntries(arms)) {
    const m = armId.match(/^(.+?)__e([0-9.]+)_([a-z]+)([0-9.]+)$/);
    if (!m) { fixed.push([armId, a]); continue; }
    const [, rule, eta, pName, pVal] = m;
    if (!grids.has(rule)) grids.set(rule, []);
    grids.get(rule).push({ armId, eta: +eta, pName, pVal: +pVal, acc: a.final_acc, aulc: a.aulc });
  }
  const P_LABEL = { g: "γ (decay)", tr: "θ-rate", tau: "τ", l: "λ" };
  const order = ["oracle_gradient", "hebbian", "oja", "bcm", "stdp_pair", "hsp_first_last_projected",
    "hsp_late_only", "hsp_late_minus_early", "eligibility_three_factor", "hsp_error_gated", "random_norm_matched"];
  const ruleKeys = [...grids.keys()].sort((a, b) => {
    const ia = order.indexOf(a), ib = order.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || (a < b ? -1 : 1);
  });
  const cards = ruleKeys.map((rule) => {
    const cfgs = grids.get(rule);
    const etas = [...new Set(cfgs.map((c) => c.eta))].sort(byNum);
    const pVals = [...new Set(cfgs.map((c) => c.pVal))].sort(byNum);
    const pName = cfgs[0].pName;
    const accs = cfgs.map((c) => c.acc).filter(isNum);
    const lo = Math.min(...accs), hi = Math.max(...accs);
    const cell = (eta, pv) => {
      const c = cfgs.find((q) => q.eta === eta && q.pVal === pv);
      if (!c || !isNum(c.acc)) return `<td class="num dim">—</td>`;
      const t = hi > lo ? (c.acc - lo) / (hi - lo) : 0;
      const bg = `rgba(57,135,229,${(0.06 + 0.34 * t).toFixed(3)})`;
      const isSel = sel[rule] === c.armId;
      return `<td class="num${isSel ? " selcell" : ""}" style="background:${bg}"` +
        ` title="${esc(c.armId)} — acc ${pct(c.acc)}, AULC ${pct(c.aulc)}">${(c.acc * 100).toFixed(1)}${isSel ? "&#9679;" : ""}</td>`;
    };
    const head = `<tr><th>${esc(P_LABEL[pName] || pName)} \\ η</th>${etas.map((e) => `<th class="num">${e}</th>`).join("")}</tr>`;
    const body = pVals.map((pv) => `<tr><td class="mono">${pv}</td>${etas.map((e) => cell(e, pv)).join("")}</tr>`).join("\n");
    const selNote = sel[rule]
      ? `<div class="hint">selected: <span class="m">${esc(sel[rule])}</span> &#9679;</div>`
      : `<div class="hint">no selection recorded in gate.md</div>`;
    return `<div class="gridcard"><div class="glab">${esc(ruleOf(rule).short)}</div>
      <table class="res mini"><thead>${head}</thead><tbody>${body}</tbody></table>${selNote}</div>`;
  }).join("\n");
  const fixedNote = fixed.length
    ? `<p class="hint">fixed single-config arms in the same screen: ${fixed.map(([id, a]) =>
        `<span class="m">${esc(id)}</span> ${pct(a.final_acc)}`).join(" · ")}</p>` : "";
  return `
<section id="screen">
  <div class="shead"><span class="snum">§${num}</span><h2>Stage 1 — screen: tuning grids (spec §51 transparency)</h2></div>
  <p class="sdesc">Every tunable rule searched a 12-point grid (learning-rate multiplier η × one rule-specific
  parameter) at ${esc(String(Object.values(arms)[0]?.n_lifetimes ?? "—"))} lifetimes per config
  (${esc(String(Object.keys(arms).length))} arms, ${esc(String(run.summary.n_rows ?? "—"))} lifetimes total).
  Cells show final held-out accuracy (%); tint is scaled within each rule; &#9679; marks the config selected for
  the confirm run (best final acc, tiebreak AULC). Selection happened once, before confirm data existed.</p>
  <div class="gridwrap">${cards}</div>
  ${fixedNote}
</section>`;
}

function mode2Section(run, num) {
  if (!run || !run.summary.mode2) return "";
  const m2 = run.summary.mode2;
  const arms = m2.arms || {};
  const baseId = Object.keys(m2.paired || {})[0] || "hsp_first_last_projected";
  const paired = (m2.paired || {})[baseId] || {};
  const G = run.manifest?.sweep?.generations;
  const ranked = rankArms(arms);
  // chart: champion held-out error vs generation
  const errVals = [], genVals = [];
  const sub = (traj) => {
    const t = (traj || []).filter((p) => isNum(p.gen) && isNum(p.err));
    if (t.length <= 28) return t;
    const stride = Math.ceil(t.length / 28), out = [];
    for (let i = 0; i < t.length; i += stride) out.push(t[i]);
    if (out[out.length - 1] !== t[t.length - 1]) out.push(t[t.length - 1]);
    return out;
  };
  const series = ranked.map(([id, a]) => {
    const st = seriesOf(id);
    const pts = sub(a.trajectory).map((p) => ({ x: p.gen, y: p.err, tip: `${ruleOf(id).short} — gen ${p.gen}: err ${pct(p.err)}` }));
    for (const p of pts) { errVals.push(p.y); genVals.push(p.x); }
    return { sid: id, label: ruleOf(id).short, color: st.color, dash: st.dash, width: st.width, pts };
  }).reverse();
  if (!errVals.length) return "";
  const yLo = niceFloor(Math.min(...errVals) - 0.01, 0.05);
  const yHi = niceCeil(Math.max(...errVals) + 0.01, 0.05);
  const gMax = G ?? Math.max(...genVals);
  const xStep = gMax > 120 ? 50 : 25;
  const xTicks = []; for (let g = 0; g <= gMax; g += xStep) xTicks.push({ v: g, label: String(g) });
  const yTicks = []; for (let v = yLo; v <= yHi + 1e-9; v += 0.05) yTicks.push({ v, label: (v * 100).toFixed(0) + "%" });
  const chart = lineChart({
    xDomain: [0, gMax], yDomain: [yLo, yHi], xTicks, yTicks,
    xLabel: "generation", yLabel: "champion held-out error  (lower is better)", series, markerR: 2.2,
  });
  const legend = legendHTML(ranked.map(([id]) => ({ sid: id, label: ruleOf(id).short, style: seriesOf(id) })), "c-mode2");
  const rows = ranked.map(([id, a]) => {
    const p = paired[id]; const isBase = id === baseId;
    const ciPos = p && isNum(p.ci?.lo) ? (p.ci.lo > 0 ? "YES" : "no") : "—";
    return `<tr${isBase ? ' class="hl-decomp"' : ""}><td class="mono">${esc(id)}${isBase ? ' <span class="tag">baseline</span>' : ""}</td>` +
      `<td class="num">${pct(a.final_acc)}</td><td class="num">${isBase ? "—" : pp(p?.md, 2)}</td>` +
      `<td class="num">${isBase ? "—" : sigf(p?.sig)}</td><td class="num">${isBase ? "—" : ciPP(p?.ci)}</td>` +
      `<td class="num">${isBase ? "—" : ciPos}</td><td class="num">${pct(a.mean_final_density, 0)}</td><td class="num dim">${a.n_runs ?? "—"}</td></tr>`;
  }).join("\n");
  return `
<section id="mode2">
  <div class="shead"><span class="snum">§${num}</span><h2>Mode II — co-evolution with topology</h2></div>
  <p class="sdesc">Each rule now rides inside the evolutionary loop: populations of masks evolve for
  ${esc(String(gMax))} generations while the rule trains every candidate's weights within each lifetime.
  All arms share initial populations, task schedules, and mutation-seed schedules by paired stream construction.
  Lines are champion held-out <b>error</b> per generation, mean over runs (subsampled for legibility).
  The score is the last-quarter mean champion accuracy, paired per (evo seed, family) run.</p>
  <div class="card tight chartwrap" data-chart="c-mode2"><div class="scrollx"><div class="chartmin">${chart}</div></div>
  ${legend}</div>
  <p class="sdesc" style="margin-top:14px">Final scores vs the baseline (<span class="m">${esc(baseId)}</span>),
  with the mean final champion density — sparse evolved circuits are where C6 and C7 can finally differ.</p>
  <div class="card tight"><div class="scrollx"><table class="res">
    <thead><tr><th>arm</th><th>final acc (last-quarter champions)</th><th>&Delta; vs baseline</th><th>sig</th><th>95% CI (pp)</th><th>CI&gt;0</th><th>final density</th><th>runs</th></tr></thead>
    <tbody>${rows}</tbody>
  </table></div></div>
</section>`;
}

function diagnosticsSection(run, num) {
  if (!run) return "";
  const arms = run.summary.arms || {};
  const withAlign = sortedEntries(arms).filter(([, a]) => isNum(a.align) && isNum(a.final_acc));
  // Direct-label only the landmarks; the dense align≈0 cluster is identified by hover.
  const labeled = new Set(["oracle_gradient", "hsp_first_last_projected"]);
  const nonOracle = withAlign.filter(([id]) => id !== "oracle_gradient");
  for (const [id] of [...nonOracle].sort(([, a], [, b]) => b.final_acc - a.final_acc).slice(0, 2)) labeled.add(id);
  if (nonOracle.length) {
    labeled.add([...nonOracle].sort(([, a], [, b]) => a.align - b.align)[0][0]); // most anti-aligned
    labeled.add([...nonOracle].sort(([, a], [, b]) => b.align - a.align)[0][0]); // most aligned local rule
  }
  const pts = withAlign.map(([id, a]) => ({
    x: a.align, y: a.final_acc, label: ruleOf(id).short, labeled: labeled.has(id),
    color: FAMILY_COLORS[ruleOf(id).family] || FAMILY_COLORS.other,
    tip: `${id} — align ${f3(a.align)}, final acc ${pct(a.final_acc)}`,
  }));
  let scatter = "";
  if (pts.length >= 3) {
    const ys = pts.map((p) => p.y);
    const yLo = niceFloor(Math.min(...ys) - 0.005, 0.01), yHi = niceCeil(Math.max(...ys) + 0.005, 0.01);
    const yTicks = []; for (let v = yLo; v <= yHi + 1e-9; v += 0.02) yTicks.push({ v, label: (v * 100).toFixed(0) + "%" });
    const xTicks = [0, 0.25, 0.5, 0.75, 1].map((v) => ({ v, label: v.toFixed(2) }));
    scatter = scatterChart({
      xDomain: [-0.09, 1.06], yDomain: [yLo, yHi], xTicks, yTicks,
      xLabel: "cosine alignment with the true gradient (final quarter of lifetime)",
      yLabel: "final held-out accuracy", pts,
      guides: [{ x: 0, label: "align = 0" }],
    });
  }
  const famLegend = `<div class="legend2">${["hsp", "classical", "control", "oracle"].map((f) =>
    `<span class="lg static"><svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="5" fill="${FAMILY_COLORS[f]}"/></svg><span>${f}</span></span>`).join("")}</div>`;
  const famOrder = { oracle: 0, hsp: 1, classical: 2, control: 3, other: 4 };
  const diagRows = sortedEntries(arms)
    .sort(([a], [b]) => (famOrder[ruleOf(a).family] - famOrder[ruleOf(b).family]) || (a < b ? -1 : 1))
    .map(([id, a]) =>
      `<tr><td>${esc(ruleOf(id).family)}</td><td class="mono">${esc(id)}</td>` +
      `<td class="num">${pct(a.root_injection_rate, 0)}</td><td class="num">${pct(a.clip_rate, 1)}</td>` +
      `<td class="num">${f3(a.sign_agree)}</td><td class="num">${isNum(a.w_mass) ? a.w_mass.toFixed(1) : "—"}</td></tr>`).join("\n");
  return `
<section id="diag">
  <div class="shead"><span class="snum">§${num}</span><h2>Diagnostics</h2></div>
  <p class="sdesc"><b>Alignment is diagnostic only, never fitness.</b> Cosine alignment between each rule's update
  and the true gradient (confirm run). The oracle sits at 1.0 by construction; every local rule sits at
  ≈&thinsp;0 — whatever the better HSP variants are doing, it is not gradient imitation on random masks.</p>
  <div class="card tight"><div class="scrollx"><div class="chartmin">${scatter}</div></div>${famLegend}</div>
  <p class="sdesc" style="margin-top:14px">Pipeline health by arm family: root-injection success (share of samples
  whose input actually fired into the circuit), update-clip rate, and sign agreement with the gradient.
  Blank cells: the arm bypasses that instrumentation (pure-legacy arms) or the quantity has no meaning there (frozen).</p>
  <div class="card tight"><div class="scrollx"><table class="res">
    <thead><tr><th>family</th><th>arm</th><th>inj rate</th><th>clip rate</th><th>sign agree</th><th>w mass</th></tr></thead>
    <tbody>${diagRows}</tbody>
  </table></div></div>
</section>`;
}

/* --------------------------------------- §32 developmental composite arms */

/* Verified paired numbers for the §32 arms. Their pairing partners live in the
 * stage1_confirm / stage1_mode2 runs at the same stream contexts; the deltas were
 * computed and verified there, so they are rendered as-is rather than recomputed. */
const DEVARMS_VERIFIED = {
  mode1: [ // vs plain C7 (hsp_late_only), Mode I fixed masks
    { arm: "late_D2D3", delta: "+0.50pp", sig: "1.08", ci: "[-0.40, 1.46]" },
    { arm: "late_fulldev", delta: "+1.28pp", sig: "1.43", ci: "[-0.43, 3.09]" },
  ],
  mode2: [ // vs plain C7, Mode II co-evolution
    { arm: "late_D2D3", delta: "−0.71pp", sig: "—", ci: "[-4.4, 2.9]" },
    { arm: "late_fulldev", delta: "−2.60pp", sig: "—", ci: "[-5.7, 0.5]" },
  ],
};
const DEVARMS_CALLOUT = "Within-lifetime structural development is flat on fixed masks and trends negative under co-evolution — evolution already performs the structural search, so per-lifetime pruning mostly adds destruction (the same lesson as the page's α-protection null).";

function devarmsSection(run1, run2, num) {
  if (!run1 && !run2) return "";
  const acc1 = (arm) => run1?.summary?.arms?.[arm]?.final_acc;
  const m2arm = (arm) => run2?.summary?.mode2?.arms?.[arm];
  const rows = [];
  if (run1) for (const r of DEVARMS_VERIFIED.mode1) {
    rows.push(`<tr><td class="mono">${esc(r.arm)}</td><td>${esc(ruleOf(r.arm).name)}</td><td>Mode I</td>` +
      `<td class="num">${pct(acc1(r.arm))}</td><td class="num">${esc(r.delta)}</td>` +
      `<td class="num">${esc(r.sig)}</td><td class="num">${esc(r.ci)}</td><td class="num dim">—</td></tr>`);
  }
  if (run2) for (const r of DEVARMS_VERIFIED.mode2) {
    const a = m2arm(r.arm);
    rows.push(`<tr><td class="mono">${esc(r.arm)}</td><td>${esc(ruleOf(r.arm).name)}</td><td>Mode II</td>` +
      `<td class="num">${pct(a?.final_acc)}</td><td class="num">${esc(r.delta)}</td>` +
      `<td class="num">${esc(r.sig)}</td><td class="num">${esc(r.ci)}</td><td class="num">${pct(a?.mean_final_density, 0)}</td></tr>`);
  }
  if (!rows.length) return "";
  return `
<section id="devarms">
  <div class="shead"><span class="snum">§${num}</span><h2>The developmental composite arms (spec §32 arms 10–11)</h2></div>
  <p class="sdesc">Late-only HSP (C7) combined with within-lifetime structural development:
  <span class="m">late_D2D3</span> adds activity-dependent pruning and takeover (spec D2/D3);
  <span class="m">late_fulldev</span> runs the full developmental program (~20 structural events per lifetime,
  0 diverged). Deltas are paired against plain C7 at the same stream contexts in the Stage 1 confirm
  (Mode I) and Mode II runs, and are rendered here as verified — not recomputed.</p>
  <div class="card tight"><div class="scrollx"><table class="res">
    <thead><tr><th>arm</th><th>rule</th><th>mode</th><th>final acc</th><th>&Delta; vs plain C7</th><th>sig</th><th>95% CI (pp)</th><th>final density</th></tr></thead>
    <tbody>${rows.join("\n")}</tbody>
  </table></div></div>
  <p class="hint">Mode II context: both composites also sit &asymp; &minus;12 to &minus;14pp below the exact legacy rule's 73.7%.</p>
  <div class="note warnb">${esc(DEVARMS_CALLOUT)}</div>
</section>`;
}

/* ---------------------------------------------- Mode III transfer heatmap */

const TRANSFER_CALLOUTS = [
  "The legacy rule evolves specialized teaching circuits: +5.5pp self-advantage (76.2% self vs 70.8% best-other).",
  "Transfer is asymmetric: legacy champions transfer to the oracle (70.8%) but oracle champions collapse under legacy (47.5% — below frozen-evolved masks). Oracle-evolved topologies are pure function approximators with no teaching structure.",
];

function transferSection(run, num) {
  const t = run?.summary?.transfer;
  if (!t || !t.matrix) return "";
  const sources = [...(t.sources || Object.keys(t.matrix))].sort();
  const targets = [...(t.targets || [])].sort();
  if (!sources.length || !targets.length) return "";
  let lo = Infinity, hi = -Infinity;
  for (const s of sources) for (const g of targets) {
    const c = t.matrix?.[s]?.[g];
    if (c && isNum(c.acc)) { lo = Math.min(lo, c.acc); hi = Math.max(hi, c.acc); }
  }
  if (!isFinite(lo)) return "";
  const head = `<tr><th>evolved under \\ trained with</th>${targets.map((g) =>
    `<th class="num" title="${esc(g)}">${esc(ruleOf(g).code)}</th>`).join("")}</tr>`;
  const rows = sources.map((s) => {
    const cells = targets.map((g) => {
      const c = t.matrix?.[s]?.[g];
      if (!c || !isNum(c.acc)) return `<td class="num dim">—</td>`;
      const v = hi > lo ? (c.acc - lo) / (hi - lo) : 0;
      const bg = `rgba(57,135,229,${(0.04 + 0.5 * v).toFixed(3)})`;
      return `<td class="num${s === g ? " diagcell" : ""}" style="background:${bg}"` +
        ` title="evolved under ${esc(s)}, trained with ${esc(g)}: ${pct(c.acc)} (n=${c.n ?? "—"})">${(c.acc * 100).toFixed(1)}</td>`;
    }).join("");
    return `<tr><td class="mono">${esc(s)} <span class="dim">${esc(ruleOf(s).code)}</span></td>${cells}</tr>`;
  }).join("\n");
  const spec = sortedEntries(t.specialization || {})
    .filter(([, v]) => v && isNum(v.selfAdvantage))
    .sort(([ida, a], [idb, b]) => (b.selfAdvantage - a.selfAdvantage) || (ida < idb ? -1 : 1));
  const specRows = spec.map(([id, v]) =>
    `<tr><td class="mono">${esc(id)}</td><td class="num">${pct(v.self)}</td>` +
    `<td class="num">${pct(v.bestOther)}</td><td class="mono">${esc(v.bestOtherArm ?? "—")}</td>` +
    `<td class="num">${pp(v.selfAdvantage)}</td></tr>`).join("\n");
  return `
<section id="transfer">
  <div class="shead"><span class="snum">§${num}</span><h2>Mode III — transfer matrix: are champions rule-specific?</h2></div>
  <p class="sdesc">Every Mode II champion topology (rows: the rule it <b>evolved under</b>, from run
  <span class="m">${esc(t.source_run ?? "—")}</span>) is re-trained from scratch under every rule
  (columns: the rule it is <b>trained with</b>). Cells are mean held-out accuracy; the outlined diagonal is
  each champion under its own rule. A rule whose column is uniformly strong is a general learner; a row that
  is only strong on the diagonal is a specialized circuit. Column codes match the C-numbers
  (C6p = legacy+projection, C6* = pipeline baseline, C6r = reserved-injection, Rnd = random control).</p>
  <div class="card tight"><div class="scrollx"><table class="res mini heat">
    <thead>${head}</thead><tbody>${rows}</tbody>
  </table></div></div>
${TRANSFER_CALLOUTS.map((c) => `  <div class="note goodb">${esc(c)}</div>`).join("\n")}
  <p class="sdesc" style="margin-top:14px">Specialization score per source: own-rule accuracy minus the best
  any <i>other</i> rule achieves on the same champions.</p>
  <div class="card tight"><div class="scrollx"><table class="res">
    <thead><tr><th>champions evolved under</th><th>self acc</th><th>best other</th><th>best other rule</th><th>self-advantage</th></tr></thead>
    <tbody>${specRows}</tbody>
  </table></div></div>
</section>`;
}

/* ------------------------------------------------ Stage 2 factorial forest */

function forestSVG(items, { w = 470 } = {}) {
  const rowH = 27, padT = 10, padB = 32, padL = 128, padR = 52;
  const h = padT + padB + items.length * rowH;
  const vals = items.flatMap((it) => [it.lo, it.hi, it.effect]).filter(isNum);
  if (!vals.length) return "";
  let x0 = Math.min(0, ...vals), x1 = Math.max(0, ...vals);
  const span = (x1 - x0) || 1; x0 -= span * 0.1; x1 += span * 0.1;
  const X = (v) => (padL + (v - x0) / (x1 - x0) * (w - padL - padR)).toFixed(1);
  const step = [0.2, 0.5, 1, 2, 5, 10, 20].find((s) => (x1 - x0) / s <= 7) ?? 50;
  let s = `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="factor main effects" font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace">\n`;
  for (let v = Math.ceil(x0 / step) * step; v <= x1 + 1e-9; v += step) {
    const xx = X(v);
    s += `<line x1="${xx}" y1="${padT}" x2="${xx}" y2="${h - padB}" stroke="#1f2a3d"/>`;
    if (+xx <= w - padR - 8) // keep tick labels clear of the value column
      s += `<text x="${xx}" y="${h - padB + 14}" text-anchor="middle" font-size="9.5" fill="#5c6a82">${v.toFixed(Math.abs(step) < 1 ? 1 : 0)}</text>`;
    s += "\n";
  }
  s += `<line x1="${X(0)}" y1="${padT}" x2="${X(0)}" y2="${h - padB}" stroke="#5c6a82" stroke-dasharray="3 3"/>\n`;
  s += `<text x="${(padL + w - padR) / 2}" y="${h - 6}" text-anchor="middle" font-size="10" fill="#8a99b0">effect on final accuracy (pp)</text>\n`;
  items.forEach((it, i) => {
    const cy = padT + i * rowH + rowH / 2;
    s += `<text x="${padL - 8}" y="${cy + 3.5}" text-anchor="end" font-size="10.5" fill="#8a99b0">${esc(it.label)}</text>`;
    if (isNum(it.lo) && isNum(it.hi)) {
      s += `<line x1="${X(it.lo)}" y1="${cy}" x2="${X(it.hi)}" y2="${cy}" stroke="#3987e5" stroke-width="1.6"/>` +
        `<line x1="${X(it.lo)}" y1="${cy - 4}" x2="${X(it.lo)}" y2="${cy + 4}" stroke="#3987e5" stroke-width="1.6"/>` +
        `<line x1="${X(it.hi)}" y1="${cy - 4}" x2="${X(it.hi)}" y2="${cy + 4}" stroke="#3987e5" stroke-width="1.6"/>`;
    }
    if (isNum(it.effect)) {
      const solid = isNum(it.lo) && isNum(it.hi) && (it.lo > 0 || it.hi < 0);
      s += `<rect x="${(+X(it.effect) - 3.5).toFixed(1)}" y="${(cy - 3.5).toFixed(1)}" width="7" height="7"` +
        ` fill="${solid ? "#3987e5" : "#111725"}" stroke="#3987e5" stroke-width="1.6"><title>${esc(it.label)}: ${it.effect >= 0 ? "+" : ""}${it.effect.toFixed(2)}pp${isNum(it.lo) ? ` [${it.lo.toFixed(2)}, ${it.hi.toFixed(2)}]` : ""}</title></rect>`;
      s += `<text x="${w - padR + 6}" y="${cy + 3.5}" font-size="10" fill="#e6edf6">${it.effect >= 0 ? "+" : ""}${it.effect.toFixed(1)}</text>`;
    }
    s += "\n";
  });
  return s + `</svg>`;
}

function decodeMask(mask, factors) {
  const bits = String(mask).match(/^[01]+$/) ? String(mask).split("").map(Number)
    : Number.isInteger(+mask) ? factors.map((_, i) => (+mask >> i) & 1) : null;
  if (!bits) return String(mask);
  const on = factors.filter((f, i) => bits[i]);
  return on.length ? on.join("+") : "all off";
}

function factorialSection(run, num) {
  const f = run?.factorial;
  if (!f || !f.rules || !Object.keys(f.rules).length) return "";
  const factors = Array.isArray(f.factors) ? f.factors : [];
  const cards = sortedEntries(f.rules).map(([ruleId, r]) => {
    const main = r?.effects?.main || {};
    const items = factors.filter((fa) => main[fa]).map((fa) => ({
      label: fa,
      effect: isNum(main[fa]?.effect) ? main[fa].effect * 100 : null,
      lo: isNum(main[fa]?.ci?.lo) ? main[fa].ci.lo * 100 : null,
      hi: isNum(main[fa]?.ci?.hi) ? main[fa].ci.hi * 100 : null,
    }));
    for (const [fa, m] of sortedEntries(main)) { // factors not in the declared list
      if (!factors.includes(fa)) items.push({ label: fa, effect: isNum(m?.effect) ? m.effect * 100 : null,
        lo: isNum(m?.ci?.lo) ? m.ci.lo * 100 : null, hi: isNum(m?.ci?.hi) ? m.ci.hi * 100 : null });
    }
    const inter = sortedEntries(r?.effects?.interactions || {})
      .filter(([, v]) => v && isNum(v.ci?.lo) && isNum(v.ci?.hi) && (v.ci.lo > 0 || v.ci.hi < 0))
      .map(([k, v]) => `<span class="m">${esc(k.replace(/x/g, "×"))}</span> ${pp(v.effect, 2)} [${(v.ci.lo * 100).toFixed(1)}, ${(v.ci.hi * 100).toFixed(1)}]`);
    const cells = sortedEntries(r?.cells || {}).filter(([, c]) => c && isNum(c.acc));
    let bestLine = "";
    if (cells.length) {
      const best = cells.reduce((a, b) => (b[1].acc > a[1].acc ? b : a));
      const allOff = cells.find(([k]) => /^0+$/.test(String(k)) || +k === 0);
      // cells carry md/sig vs the all-off reference; when no explicit all-off cell
      // exists, base_acc IS that reference
      const refAcc = allOff && isNum(allOff[1].acc) ? allOff[1].acc : isNum(r?.base_acc) ? r.base_acc : null;
      const delta = allOff && isNum(allOff[1].acc) ? best[1].acc - allOff[1].acc : isNum(best[1].md) ? best[1].md : null;
      bestLine = `<div class="hint">best cell: <span class="m">${esc(decodeMask(best[0], factors))}</span> — ${pct(best[1].acc)}` +
        (isNum(refAcc) && isNum(delta) ? ` (${pp(delta)} vs all-off ${pct(refAcc)}` +
          (isNum(best[1].sig) ? `, sig ${sigf(best[1].sig)}` : "") + `)` : "") + `</div>`;
    }
    return `<div class="gridcard"><div class="glab">${esc(ruleOf(ruleId).short)}${isNum(r?.base_acc) ? ` — base ${pct(r.base_acc)}` : ""}${isNum(r?.effects?.n_runs) ? ` · ${r.effects.n_runs} runs` : ""}</div>
      ${forestSVG(items)}
      <div class="hint">${inter.length ? "interactions with CI excluding 0: " + inter.join(" · ") : "no interaction CI excludes 0"}</div>
      ${bestLine}</div>`;
  }).join("\n");
  return `
<section id="factorial">
  <div class="shead"><span class="snum">§${num}</span><h2>Stage 2 — structural-module factorial</h2></div>
  <p class="sdesc">A 2<sup>${factors.length || "k"}</sup> factorial over the structural modules
  (${esc(factors.join(", ") || "—")}) around each headline rule. Squares are main effects on final accuracy
  (pp), whiskers the 95% CI; filled squares have CI excluding 0. The zero line is the rule with all
  modules off.</p>
  <div class="gridwrap">${cards}</div>
</section>`;
}

/* --------------------------------------------- composites (spec Part III) */

/* Verified paired numbers for the Part III composite candidates. Their all-off
 * pairing partners live in the stage1_mode2 run at the same stream contexts; the
 * deltas were computed and verified there, so they are rendered as-is. */
const COMPOSITES_VERIFIED = [
  {
    arm: "candidateA", base: "late-only HSP (C7)",
    modules: "D1 scaling + D2 competition + D3 budgets + D4 pruning + D5 takeover + D7 critical period",
    vsBaseline: "+3.41pp", vsBaselineCI: "[0.6, 6.6]", vsBaselineCIpos: "YES",
    vsPlain: "+1.32pp", vsPlainCI: "[-1.4, 4.3]", vsPlainCIpos: "no",
  },
  {
    arm: "candidateB", base: "three-factor eligibility (C9)",
    modules: "same developmental modules",
    vsBaseline: "−2.99pp", vsBaselineCI: "[-6.3, 0.2]", vsBaselineCIpos: "no",
    vsPlain: "+0.54pp", vsPlainCI: "n.s.", vsPlainCIpos: "no",
  },
];
const COMPOSITES_CALLOUT = "Candidate A is the first developmental configuration to clear a significance bar — but its edge comes mostly from the late-only credit rule; the developmental stack itself adds a non-significant +1.3pp. Adding homeostatic scaling (D1) flipped the stack's sign relative to the D1-less arm 11.";

function compositesSection(run, num) {
  const arms = run?.summary?.mode2?.arms;
  if (!arms) return "";
  const rows = COMPOSITES_VERIFIED.filter((v) => arms[v.arm]).map((v) => {
    const a = arms[v.arm];
    return `<tr><td class="mono">${esc(v.arm)}</td><td>${esc(v.base)}</td>` +
      `<td class="num">${pct(a.final_acc)}</td>` +
      `<td class="num">${esc(v.vsBaseline)} ${esc(v.vsBaselineCI)}</td><td class="num">${esc(v.vsBaselineCIpos)}</td>` +
      `<td class="num">${esc(v.vsPlain)} ${esc(v.vsPlainCI)}</td>` +
      `<td class="num">${pct(a.mean_final_density, 0)}</td><td class="num dim">${a.n_runs ?? "—"}</td></tr>`;
  });
  if (!rows.length) return "";
  return `
<section id="composites">
  <div class="shead"><span class="snum">§${num}</span><h2>Composites (spec Part III)</h2></div>
  <p class="sdesc">The full developmental stack (${esc(COMPOSITES_VERIFIED[0].modules)}) mounted on the two
  most promising credit rules, run under Mode II co-evolution (8 evo seeds × wedge+teacher, last-quarter
  champion score). Deltas are paired against the pipeline baseline and against each candidate's plain credit
  rule at the same stream contexts in the Stage 1 Mode II run, and are rendered here as verified — not
  recomputed.</p>
  <div class="card tight"><div class="scrollx"><table class="res">
    <thead><tr><th>candidate</th><th>credit rule</th><th>final acc</th><th>&Delta; vs pipeline baseline (95% CI)</th><th>CI&gt;0</th><th>&Delta; vs plain rule</th><th>final density</th><th>runs</th></tr></thead>
    <tbody>${rows.join("\n")}</tbody>
  </table></div></div>
  <div class="note goodb">${esc(COMPOSITES_CALLOUT)}</div>
</section>`;
}

/* -------------------------------------- developmental diagnostics (§36) */

/* Parses "0.127 -> 0.084 -> ..." arrow series out of diagnostics36.md. */
function parseArrowSeries(md, label) {
  const m = md.match(new RegExp(`${label}:\\s*([0-9. \\->]+)`));
  if (!m) return null;
  const vals = m[1].split("->").map((s) => parseFloat(s)).filter(isNum);
  return vals.length >= 2 ? vals : null;
}

function diag36Section(run, num) {
  const md = run?.diag36md;
  if (!md) return "";
  const stability = parseArrowSeries(md, "stability score");
  const magnitude = parseArrowSeries(md, "magnitude");
  const pruneEvents = md.match(/prune events:\s*(\d+)/)?.[1];
  const takeoverEvents = md.match(/takeover events:\s*(\d+)/)?.[1];
  const branchPct = md.match(/(\d+)% of senders/)?.[1];
  const conserve = md.match(/max \|[^|]*\|\s*=\s*([0-9.e-]+)/)?.[1];
  const lifetimes = md.match(/(\d+)\s+lifetimes/)?.[1];
  let chart = "";
  if (stability && magnitude) {
    const n = Math.min(stability.length, magnitude.length);
    const mk = (vals, sid, label, color) => ({
      sid, label, color, dash: "", width: 2,
      pts: vals.slice(0, n).map((v, i) => ({ x: n - i, y: v, tip: `${label}, ${n - i} check${n - i > 1 ? "s" : ""} before deletion: ${v.toFixed(3)}` })),
    });
    const all = [...stability.slice(0, n), ...magnitude.slice(0, n)];
    const yHi = niceCeil(Math.max(...all) + 0.02, 0.05);
    const series = [mk(stability, "d36-stab", "stability score", "#3987e5"), mk(magnitude, "d36-mag", "|weight| magnitude", "#d95926")];
    chart = lineChart({
      w: 640, h: 280, padL: 62,
      xDomain: [n + 0.15, 0.85], yDomain: [0, yHi],
      xTicks: Array.from({ length: n }, (_, i) => ({ v: n - i, label: String(n - i) })),
      yTicks: Array.from({ length: Math.round(yHi / 0.05) + 1 }, (_, i) => ({ v: i * 0.05, label: (i * 0.05).toFixed(2) })),
      xLabel: "checks before deletion (time → deletion)", yLabel: "mean over prune events", series,
    });
    chart = `<div class="card tight chartwrap" data-chart="c-diag36"><div class="scrollx"><div class="chartmin" style="min-width:540px;max-width:660px">${chart}</div></div>` +
      legendHTML(series.map((s) => ({ sid: s.sid, label: s.label, style: { color: s.color, dash: "", width: 2 } })), "c-diag36") + `</div>`;
  }
  const bullets = [
    stability && magnitude ? `<li><b>Weakening precedes deletion (§36.2):</b> over the last ${Math.min(stability.length, magnitude.length)} checks before a prune event, the relative-efficacy stability score decays (${stability.map((v) => v.toFixed(3)).join(" → ")}) while absolute weight magnitude does not (${magnitude.map((v) => v.toFixed(3)).join(" → ")}).</li>` : "",
    branchPct ? `<li><b>Branch-specificity (§36.4):</b> ${esc(branchPct)}% of senders that lost a branch kept at least one other branch alive — deletion is branch-level, not neuron-level.</li>` : "",
    conserve ? `<li><b>Takeover conservation (§36.3):</b> redistribution conserves R = ρ·lostMagnitude exactly — max error ${esc(conserve)}${takeoverEvents ? ` over ${esc(takeoverEvents)} takeover events` : ""}.</li>` : "",
  ].filter(Boolean).join("\n");
  return `
<section id="diag36">
  <div class="shead"><span class="snum">§${num}</span><h2>Developmental diagnostics (spec §36)</h2></div>
  <p class="sdesc">Instrumented Candidate-A lifetimes (${esc(lifetimes ?? "—")} lifetimes,
  ${esc(pruneEvents ?? "—")} prune events) asking <i>what the pruning rule actually keys on</i>, parsed from the
  committed <span class="m">diagnostics36.md</span>.</p>
  ${chart}
  <ul class="findings" style="margin-top:14px">
${bullets}
  </ul>
  <div class="note goodb">${esc("Functional weakening precedes structural deletion — and the signal is RELATIVE efficacy, not absolute magnitude: pruned synapses were not weak in weight, they were weak relative to their siblings. The Buffelli/Lichtman relative-efficacy principle, reproduced in the computational realization.")}</div>
</section>`;
}

/* ------------------------------------------------------- robustness table */

function robustnessSection(run, num) {
  const res = run?.robustness?.results;
  if (!Array.isArray(res) || !res.length) return "";
  const rows = res.filter((r) => r && typeof r.arm_id === "string" && isNum(r.delta));
  if (!rows.length) return "";
  const PREF = ["hsp_first_last", "oracle_gradient", "hsp_error_gated", "hsp_first_last_reserved_injection",
    "hsp_late_only", "hsp_first_last_projected", "frozen"];
  const present = [...new Set(rows.map((r) => r.arm_id))].sort();
  let arms = PREF.filter((a) => present.includes(a));
  if (!arms.length) arms = present;
  const variants = [...new Set(rows.map((r) => String(r.variant)))].sort();
  const levels = [...new Set(rows.map((r) => String(r.level)))].sort();
  const agg = new Map();
  for (const r of rows) {
    const k = `${r.arm_id}|${r.level}|${r.variant}`;
    if (!agg.has(k)) agg.set(k, { sum: 0, n: 0 });
    const a = agg.get(k); a.sum += r.delta; a.n++;
  }
  const cell = (arm, level, variant) => {
    const a = agg.get(`${arm}|${level}|${variant}`);
    if (!a || !a.n) return `<td class="num dim">—</td>`;
    const m = a.sum / a.n;
    return `<td class="num" title="${esc(arm)} · level ${esc(level)} · ${esc(variant)}: mean Δ ${pp(m, 2)} over ${a.n} runs">${pp(m)}</td>`;
  };
  const lvLabel = (lv) => (isNum(+lv) && +lv > 0 && +lv < 1 ? (+lv * 100).toFixed(0) + "%" : String(lv));
  const body = arms.map((arm) => levels.map((lv, i) =>
    `<tr>${i === 0 ? `<td class="mono" rowspan="${levels.length}">${esc(arm)}</td>` : ""}` +
    `<td class="mono dim">${esc(lvLabel(lv))}</td>${variants.map((v) => cell(arm, lv, v)).join("")}</tr>`).join("\n")).join("\n");
  return `
<section id="robustness">
  <div class="shead"><span class="snum">§${num}</span><h2>Robustness — perturbed champions</h2></div>
  <p class="sdesc">Mode II champions re-evaluated under perturbations. Cells are the mean change in held-out
  accuracy vs the unperturbed reference (&Delta;pp, mean over evo seeds), by perturbation variant and level,
  for the headline arms.</p>
  <div class="card tight"><div class="scrollx"><table class="res">
    <thead><tr><th>arm</th><th>level</th>${variants.map((v) => `<th class="num">${esc(v)}</th>`).join("")}</tr></thead>
    <tbody>${body}</tbody>
  </table></div></div>
</section>`;
}

function footerSection(runs, generatedStamp) {
  const gateFor = { stage0: "stage0", screen: "stage1-select", confirm: "stage1-rank", mode2: "stage1-mode2" };
  const recipes = runs.map((r) => {
    const manifest = r.meta?.argv?.[0] ?? `sweep/manifests/${r.manifest?.experiment?.name ?? "…"}.json`;
    const flags = (r.meta?.argv ?? []).slice(1).join(" ");
    const rid = runId(r);
    const lines = [
      `# ${KIND_LABEL[r.kind] || r.kind}  (git ${shortGit(r.meta?.git)})`,
      `node sweep/run.mjs ${manifest}${flags ? " " + flags : ""}`,
    ];
    if (r.summary) lines.push(`node analysis/aggregate.mjs results/${rid}`);
    if (gateFor[r.kind]) lines.push(`node analysis/gate.mjs results/${rid} --gate ${gateFor[r.kind]}`);
    return lines.join("\n");
  }).join("\n\n");
  return `
<footer>
  <div class="glab">Reproduction</div>
  <pre class="repro">${esc(recipes)}

# then rebuild this page:
node analysis/build-results-page.mjs ${runs.map((r) => `results/${runId(r)}`).join(" \\\n    ")}</pre>
  <p>Rules, pipeline, controls, and gates are specified in <span class="m">${esc(SPEC_FILE)}</span> (C0–C10, spec §29 sanity
  controls, §32 developmental arms, §46 Mode II, §51 tuning transparency; Mode III transfer and the Stage 2
  factorial follow the same pre-registered plan). This page is generated from the committed
  <span class="m">summary.json</span> / <span class="m">factorial.json</span> files only — no raw shard is
  re-read and, apart from the verified §32 deltas rendered verbatim, no statistic is recomputed here.
  Latest summary stamp: <span class="m">${esc(generatedStamp || "—")}</span>.
  <a href="../">Back to the simulator</a>.</p>
</footer>`;
}

/* ------------------------------------------------------------------ headline */

function generatedBullets(byKind) {
  const out = [];
  const conf = byKind.confirm;
  if (conf) {
    const arms = conf.summary.arms || {};
    const o = arms.oracle_gradient, base = arms.hsp_first_last_projected, fr = arms.frozen;
    const ranked = rankArms(arms).filter(([id]) => !["oracle_gradient", "frozen", "hsp_first_last_projected",
      "hsp_first_last_legacy_projected", "hsp_first_last_reserved_injection", "random_norm_matched"].includes(id));
    const best = ranked[0];
    if (o && base && fr && best) {
      const p = (conf.summary.paired?.hsp_first_last_projected || {})[best[0]];
      out.push(`Confirm run (${best[1].n_lifetimes} paired lifetimes/arm, 40 fresh seeds): the oracle reaches <b>${pct(o.final_acc)}</b> at 50 samples vs <b>${pct(base.final_acc)}</b> for the pipeline baseline and <b>${pct(fr.final_acc)}</b> for frozen weights. The best local rule, <span class="m">${esc(best[0])}</span>, reaches ${pct(best[1].final_acc)} (${pp(p?.md)} vs baseline, sig ${sigf(p?.sig)}) — no local rule clears the CI&gt;0 bar on random masks.`);
    }
  }
  const scr = byKind.screen;
  if (scr) {
    const grids = new Map();
    for (const [armId, a] of sortedEntries(scr.summary.arms || {})) {
      const m = armId.match(/^(.+?)__e/);
      if (!m || !isNum(a.final_acc)) continue;
      if (!grids.has(m[1])) grids.set(m[1], []);
      grids.get(m[1]).push(a.final_acc);
    }
    let worst = null;
    for (const [rule, accs] of grids) {
      const spread = Math.max(...accs) - Math.min(...accs);
      if (!worst || spread > worst.spread) worst = { rule, spread };
    }
    if (worst) {
      out.push(`The screen searched ${Object.keys(scr.summary.arms || {}).length} arm-configs over ${scr.summary.n_rows.toLocaleString("en-US")} lifetimes; tuning matters — within a single rule the η×parameter grid moves final accuracy by up to ${pp(worst.spread)} (<span class="m">${esc(worst.rule)}</span>).`);
    }
  }
  const m2r = byKind.mode2;
  if (m2r?.summary?.mode2) {
    const m2 = m2r.summary.mode2;
    const baseId = Object.keys(m2.paired || {})[0];
    const ranked = rankArms(m2.arms || {}).filter(([id]) => id !== "oracle_gradient");
    const best = ranked[0];
    if (best && baseId) {
      const p = (m2.paired[baseId] || {})[best[0]];
      const dens = Object.values(m2.arms).map((a) => a.mean_final_density).filter(isNum);
      out.push(`Mode II co-evolution (${m2r.manifest?.sweep?.generations ?? "—"} generations): best non-oracle arm <span class="m">${esc(best[0])}</span> reaches ${pct(best[1].final_acc)} last-quarter champion accuracy${p ? ` (${pp(p.md)} vs baseline, sig ${sigf(p.sig)}${p.ci?.lo > 0 ? ", CI&gt;0" : ""})` : ""}; evolved champions thin out to ~${pct(dens.length ? dens.reduce((s, v) => s + v, 0) / dens.length : null, 0)} density — the sparse regime where C6 and C7 can finally differ.`);
    }
  }
  return out;
}

const INSIGHTS = [
  "Gate 0 PASS: the true-gradient oracle beats frozen weights by +4.9pp (paired sig 3.3) — a learning signal exists, but random unevolved masks are a floor-effect testbed (oracle ceiling 48%).",
  "The W>=0 projection is free: legacy vs projected-legacy differ by +1.7pp (n.s.), and the shared-pipeline variant is bit-identical to projected-legacy under paired streams.",
  "Root-firing exhaustion is not a bottleneck: forcing injection (94% vs 77% success) changes nothing (-0.1pp).",
  "The norm-matched random control matches the legacy rule's formula on random masks (+0.2pp n.s.): on unevolved topology, the legacy credit CONTENT adds nothing over update energy.",
  "At density 0.5 with ReLU, late-only HSP (C7) is bit-identical to the legacy formula: neurons transmitting a nonzero first value always fire twice, so the one-firing Hebbian component is a null set in dense circuits. Sparse evolved circuits are the discriminating test.",
  "Best local rules on random masks: late-minus-early HSP (+1.6pp vs baseline, n.s.), error-gated HSP; classical families (Hebbian, Oja, BCM, STDP) all rank at or below frozen.",
  "C6 ≡ C7 held only in dense circuits: under co-evolution (champions at 13–30% density) they separate, late-only trending +2.1pp over the W≥0 baseline.",
  "Error-gated HSP is the best W≥0-pipeline rule under co-evolution (+4.5pp, CI>0) and evolves the most rule-general topologies in the transfer matrix.",
  "Stage 2 factorial: at spec defaults no developmental factor improves any top rule under co-evolution; budgets and structural pruning significantly HARM the best rule (−1.8/−2.0pp). One positive interaction survives: pruning helps late-minus-early only when a critical period gates it (+0.66pp, CI>0).",
  "Robustness: error-gated champions shrug off random deletion (5–10% ≈ free); legacy champions carry load-bearing teaching edges (−14.8pp targeted); oracle champions are fragile everywhere.",
  "Dale's law (§59) is nearly free structurally: forcing every neuron's fan-out to one sign costs 1.6pp when within-lifetime sign flips are allowed and is slightly positive without them. The expensive constraint is the flip itself, still worth +10.0pp even under a Dale genome — so the pre-registered prediction that Dale would make the flip MORE valuable is not supported (interaction −3.35pp).",
  "Under Dale, weight space is the lever a local rule still has: applying the same credit to the effective coefficient M·W rather than the magnitude is the best Dale-legal rule (+7.9pp over frozen, CI>0, vs +2.4pp for its magnitude-space twin). A separate control puts the effect at +2.4pp under Dale against +0.9pp without it in two independent rule families — the direction is consistent, the magnitude is not established at 16 runs.",
  "One column explains the Dale ranking: whether evolution builds the instructive edge OUT←ROOT at all. 13% of champions under the magnitude-space baseline, 69–75% under effective space, and 91–100% of those make it inhibitory — which under Dale commits the whole ROOT neuron.",
  "Softening the mandatory W≥0 barrier makes things worse, not better: a small positive floor costs 3.1–5.6pp and its champions build the teacher in 13–31% of runs against 69% under a hard floor. Unexplained by anything measured.",
  "The cortical 4:1 E/I ratio cannot be tested in this design: an 80/20 initialisation relaxes to ~50/50 in every arm including frozen, because the Dale sign-flip operator flips a whole neuron uniformly and is therefore symmetric. It measures a founder effect, not a ratio.",
];

/* ------------------------------------------------------------------ page shell */

const CSS = `
:root{
  --bg:#0a0e16; --panel:#111725; --panel2:#0e1420; --line:#1f2a3d;
  --ink:#e6edf6; --mut:#8a99b0; --dim:#5c6a82;
  --accent:#38bdf8; --accent2:#fb923c; --good:#34d399; --warn:#f472b6; --purple:#a78bfa;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --sans:system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:14px;-webkit-text-size-adjust:100%}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
.wrap{max-width:1080px;margin:0 auto;padding:22px 20px 80px}
header{border-bottom:1px solid var(--line);padding-bottom:20px}
.eyebrow{font-family:var(--mono);font-size:11.5px;letter-spacing:.14em;text-transform:uppercase;color:var(--dim);display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.eyebrow .dot{width:5px;height:5px;border-radius:50%;background:var(--accent);flex:0 0 auto}
.backlink{margin-left:auto;border:1px solid var(--line);background:var(--panel2);border-radius:8px;padding:5px 11px;color:var(--mut);letter-spacing:.04em}
.backlink:hover{border-color:var(--accent);color:var(--accent);text-decoration:none}
h1{font-size:clamp(22px,3.4vw,32px);margin:12px 0 10px;font-weight:680;letter-spacing:-.02em;line-height:1.15}
.thesis{font-size:14.5px;line-height:1.65;color:var(--mut);max-width:92ch;margin:0 0 16px}
.thesis b{color:var(--ink);font-weight:600}
section{margin-top:44px}
.shead{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:6px}
.snum{font-family:var(--mono);font-size:12px;color:var(--accent);border:1px solid var(--line);border-radius:6px;padding:2px 8px;flex:0 0 auto}
h2{font-size:19px;margin:0;font-weight:640;letter-spacing:-.01em}
.sdesc{color:var(--mut);font-size:13.5px;line-height:1.65;max-width:92ch;margin:8px 0 14px}
.sdesc b,.sdesc .m{color:var(--ink)}
.m{font-family:var(--mono);font-size:.94em}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px}
.card.tight{padding:12px}
.glab{font-family:var(--mono);font-size:10.5px;letter-spacing:.12em;text-transform:uppercase;color:var(--dim);margin-bottom:9px}
.note{background:var(--panel2);border:1px solid var(--line);border-left:3px solid var(--accent);border-radius:9px;padding:11px 13px;color:var(--mut);font-size:12.5px;line-height:1.6;margin-top:12px}
.note b{color:var(--ink)}
.note.goodb{border-left-color:var(--good)}
.hint{color:var(--dim);font-size:11.5px;font-family:var(--mono);margin-top:8px;line-height:1.6}
.scrollx{overflow-x:auto}
.chartmin{min-width:760px}
table.res{border-collapse:collapse;width:100%;font-size:12.5px}
table.res th,table.res td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);font-family:var(--mono);white-space:nowrap}
table.res th{color:var(--dim);font-weight:500;font-size:11px;letter-spacing:.06em;text-transform:uppercase}
table.res td.num,table.res th.num{text-align:right}
table.res td.mono{color:var(--ink)}
table.res tr:last-child td{border-bottom:0}
table.res .dim{color:var(--dim)}
tr.hl-decomp td{background:rgba(57,135,229,.09);border-left:0}
tr.hl-decomp td:first-child{box-shadow:inset 3px 0 0 var(--accent)}
tr.hl-oracle td{background:rgba(52,211,153,.07)}
tr.hl-oracle td:first-child{box-shadow:inset 3px 0 0 var(--good)}
tr.hl-floor td:first-child{box-shadow:inset 3px 0 0 var(--dim)}
.tag{font-family:var(--mono);font-size:9.5px;letter-spacing:.08em;text-transform:uppercase;color:var(--accent);border:1px solid var(--line);border-radius:5px;padding:1px 5px;vertical-align:1px}
.tag.warn{color:var(--warn)}
.chip{font-family:var(--mono);font-size:10.5px;letter-spacing:.08em;border-radius:6px;padding:2px 8px}
.chip.ok{color:var(--good);border:1px solid var(--good)}
.chip.bad{color:var(--warn);border:1px solid var(--warn)}
.chip.mut{color:var(--mut);border:1px solid var(--line)}
.prov{margin-top:14px}
ul.findings{margin:10px 0 0;padding:0 0 0 2px;list-style:none;max-width:96ch}
ul.findings li{position:relative;padding:9px 12px 9px 26px;color:var(--mut);font-size:13.5px;line-height:1.62;border-left:2px solid var(--line);margin-bottom:8px}
ul.findings li::before{content:"";position:absolute;left:-5px;top:16px;width:8px;height:8px;border-radius:50%;background:var(--accent);outline:3px solid var(--bg)}
ul.findings li b{color:var(--ink)}
ul.findings li .m{color:var(--ink)}
.legend2{display:flex;gap:4px 6px;flex-wrap:wrap;margin-top:10px}
.lg{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--line);background:var(--panel2);color:var(--mut);border-radius:7px;padding:4px 9px;font-family:var(--mono);font-size:11px;cursor:pointer}
.lg:hover{border-color:var(--accent);color:var(--ink)}
.lg.static{cursor:default}
.lg.static:hover{border-color:var(--line);color:var(--mut)}
.chartwrap.focus g.series{opacity:.13;transition:opacity .12s}
.chartwrap.focus g.series.on{opacity:1}
.gridwrap{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:14px}
.gridwrap>*{min-width:0}
.gridcard{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px}
table.res.mini{font-size:11.5px}
table.res.mini th,table.res.mini td{padding:5px 8px}
table.res.mini th{text-transform:none;letter-spacing:.02em}
td.selcell{outline:2px solid var(--good);outline-offset:-2px;color:var(--ink);font-weight:600}
table.res.heat td,table.res.heat th{padding:5px 7px}
td.diagcell{outline:2px solid var(--accent2);outline-offset:-2px;color:var(--ink);font-weight:600}
.note.warnb{border-left-color:var(--warn)}
footer{margin-top:56px;border-top:1px solid var(--line);padding-top:20px;color:var(--dim);font-size:12.5px;line-height:1.7}
footer p{max-width:96ch}
pre.repro{font-family:var(--mono);font-size:12px;line-height:1.7;color:var(--mut);background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:14px;overflow-x:auto;margin:0 0 14px}
@media(max-width:640px){.wrap{padding:18px 14px 70px}.backlink{margin-left:0}}
`;

const INTERACT = `
// Legend/series hover-highlight. The page data below is the exact input the charts
// and tables were generated from (distilled from the committed summary.json files).
(function () {
  "use strict";
  function wire(wrap) {
    var svgGroups = wrap.querySelectorAll("g.series");
    function focus(sid) {
      wrap.classList.add("focus");
      svgGroups.forEach(function (g) { g.classList.toggle("on", g.getAttribute("data-sid") === sid); });
    }
    function blur() {
      wrap.classList.remove("focus");
      svgGroups.forEach(function (g) { g.classList.remove("on"); });
    }
    wrap.querySelectorAll(".lg[data-sid]").forEach(function (btn) {
      btn.addEventListener("mouseenter", function () { focus(btn.getAttribute("data-sid")); });
      btn.addEventListener("focus", function () { focus(btn.getAttribute("data-sid")); });
      btn.addEventListener("mouseleave", blur);
      btn.addEventListener("blur", blur);
    });
    svgGroups.forEach(function (g) {
      g.addEventListener("mouseenter", function () { focus(g.getAttribute("data-sid")); });
      g.addEventListener("mouseleave", blur);
    });
  }
  document.querySelectorAll(".chartwrap[data-chart]").forEach(wire);
})();
`;

/* ------------------------------------------------------------------------ main */

function main() {
  const dirs = process.argv.slice(2);
  if (!dirs.length) {
    console.error("usage: node analysis/build-results-page.mjs results/<dirA> results/<dirB> ...");
    process.exit(1);
  }
  const runs = dirs.map(loadRun).filter(Boolean);
  if (!runs.length) {
    console.error("no run directory had a summary.json — nothing to build");
    process.exit(1);
  }
  const byKind = {};
  for (const r of runs) if (!byKind[r.kind]) byKind[r.kind] = r;
  // stable page order; anything unknown goes last
  const orderKinds = ["stage0", "screen", "confirm", "mode2", "devarms1", "devarms2", "transfer", "factorial", "composites", "diag36", "daleSanity", "daleScreen", "dale1", "dale2", "daleP2", "daleEI", "daleFloor",
    "daleTransfer"];
  const kindRank = (k) => { const i = orderKinds.indexOf(k); return i < 0 ? 99 : i; };
  const ordered = [...runs].sort((a, b) =>
    kindRank(a.kind) - kindRank(b.kind) || (a.id < b.id ? -1 : 1));

  const generatedStamp = runs.map((r) => r.summary?.generated || r.factorial?.generated)
    .filter(Boolean).sort().pop() || null;
  const hasMode2 = Boolean(byKind.mode2?.summary?.mode2);

  // findings is §1 (inside headerSection); the rest are numbered in page order,
  // skipping any section whose data is absent
  const parts = [headerSection(ordered, INSIGHTS, generatedBullets(byKind))];
  let num = 2;
  for (const build of [
    (n) => stage0Section(byKind.stage0, n),
    (n) => confirmSection(byKind.confirm, n),
    (n) => screenSection(byKind.screen, n),
    (n) => mode2Section(byKind.mode2, n),
    (n) => devarmsSection(byKind.devarms1, byKind.devarms2, n),
    (n) => transferSection(byKind.transfer, n),
    (n) => factorialSection(byKind.factorial, n),
    (n) => compositesSection(byKind.composites, n),
    (n) => diag36Section(byKind.diag36, n),
    (n) => robustnessSection(byKind.mode2, n),
    (n) => daleSection(byKind.dale2, byKind.dale1, n),
    (n) => daleCompanionSection(byKind.daleP2, byKind.daleEI, byKind.daleFloor, n),
    (n) => diagnosticsSection(byKind.confirm || byKind.stage0, n),
  ]) {
    const html = build(num);
    if (html) { parts.push(html); num++; }
  }
  parts.push(footerSection(ordered, generatedStamp));
  const body = parts.join("\n");

  // Embedded data: the distilled per-run numbers this page renders, as a JSON literal.
  const embed = {
    generated_from: ordered.map((r) => ({
      run_id: runId(r), kind: r.kind, git: r.meta?.git ?? null,
      node: r.meta?.node ?? null, n_rows: r.summary?.n_rows ?? r.factorial?.n_rows ?? null,
      summary_generated: r.summary?.generated ?? r.factorial?.generated ?? null,
    })),
    stage0: byKind.stage0 ? { arms: byKind.stage0.summary.arms, paired: byKind.stage0.summary.paired } : null,
    confirm: byKind.confirm ? { arms: byKind.confirm.summary.arms, paired: byKind.confirm.summary.paired } : null,
    screen: byKind.screen ? {
      selected: parseSelections(byKind.screen.gate),
      arms: Object.fromEntries(sortedEntries(byKind.screen.summary.arms || {}).map(([id, a]) =>
        [id, { final_acc: a.final_acc, aulc: a.aulc }])),
    } : null,
    mode2: hasMode2 ? byKind.mode2.summary.mode2 : null,
    devarms: (byKind.devarms1 || byKind.devarms2) ? {
      verified_paired_vs_C7: DEVARMS_VERIFIED,
      mode1_arms: byKind.devarms1?.summary?.arms ?? null,
      mode2_arms: byKind.devarms2?.summary?.mode2?.arms ?? null,
    } : null,
    transfer: byKind.transfer?.summary?.transfer ?? null,
    factorial: byKind.factorial?.factorial ?? null,
    composites: byKind.composites ? {
      verified_paired: COMPOSITES_VERIFIED,
      arms: byKind.composites.summary?.mode2?.arms ?? null,
    } : null,
    diag36: byKind.diag36?.diag36md ?? null,
    robustness: byKind.mode2?.robustness ?? null,
  };
  const dataJS = JSON.stringify(embed).replace(/</g, "\\u003c");

  const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Synaptic learning-rule sweep — results</title>
<style>${CSS}</style>
</head>
<body>
<div class="wrap">
${body}
</div>
<script>
var SWEEP_DATA = ${dataJS};
${INTERACT}
</script>
</body>
</html>
`;

  mkdirSync(OUT_DIR, { recursive: true });
  writeFileSync(OUT, html);
  const kinds = ordered.map((r) => r.kind).join(", ");
  const absent = ["mode2", "transfer", "factorial", "composites", "diag36"].filter((k) => !byKind[k]);
  if (byKind.mode2 && !byKind.mode2.robustness) absent.push("robustness");
  console.log(`wrote ${OUT} (${(html.length / 1024).toFixed(0)} KB; runs: ${kinds}` +
    (absent.length ? `; absent, omitted: ${absent.join(", ")}` : "") + `)`);
}

main();
