/* Exports every number, table body and figure data file the brief uses, from the
 * committed E1 summary (results/<date>_e1_geometry_<hash>/summary.json) and the Mode III
 * transfer summary. Deterministic; zero dependencies; exits non-zero on any assertion
 * failure. Usage: node export-brief.mjs
 *
 * Conventions: accuracies and shares are fractions in the summaries and printed as
 * percent; "final" means the last quarter of a run (generations >= 150) averaged per run,
 * then over the eight evolutionary seeds; SE is over seeds. */
import { readFileSync, writeFileSync, readdirSync, existsSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = join(HERE, "..", "..");
const OUT = join(HERE, "generated");
mkdirSync(OUT, { recursive: true });

function findRun(name) {
  const hits = readdirSync(join(REPO, "results")).filter((d) => new RegExp(`^[0-9]{8}_${name}_[0-9a-f]{16}$`).test(d));
  if (hits.length !== 1) throw new Error(`expected exactly one run for ${name}, found ${hits.length}`);
  return join(REPO, "results", hits[0]);
}
const readJson = (p) => (existsSync(p) ? JSON.parse(readFileSync(p, "utf8")) : null);
const E1_DIR = findRun("e1_geometry");
const S = readJson(join(E1_DIR, "summary.json"));
const MAN = readJson(join(E1_DIR, "manifest.resolved.json"));
const META = readJson(join(E1_DIR, "meta.json"));
const T3 = readJson(join(findRun("mode3_transfer"), "summary.json"));
const M2 = readJson(join(findRun("stage1_mode2"), "summary.json"));
const SIL = readJson(join(E1_DIR, "silence.json"));
if (!SIL) throw new Error("silence.json missing: run node sweep/e1/silence.mjs on the E1 run");
if (!S || !MAN || !T3) throw new Error("missing summaries");

/* ── rules (codes are TeX-safe) ─────────────────────────────────────────────── */
const RULES = [
  ["hsp_first_last", "C6", "First-last HSP, exact legacy, signed $W$", "source", "$\\eta\\,\\mathrm{last}_i\\,x_j$"],
  ["hsp_first_last_projected", "C6p", "First-last HSP, shared pipeline, $W\\ge0$", "baseline", "$\\eta\\,\\mathrm{last}_i\\,x_j$"],
  ["hsp_late_only", "C7", "Late-only HSP", "proposed", "$\\eta\\,z_i x_j\\,[n_i=2]$"],
  ["hsp_late_minus_early", "C8", "Late-minus-early HSP", "proposed", "$\\eta\\,(z_i-y_i)\\,x_j\\,[n_i=2]$"],
  ["hsp_error_gated", "C10", "Error-gated HSP", "proposed", "$\\eta\\,g_i z_i x_j$, $g_i=[n_i=2,\\ \\text{after root}]$"],
  ["oracle_gradient", "C1", "Gradient oracle", "oracle", "$-\\eta\\,\\partial\\ell/\\partial W_{ij}$"],
  ["hebbian", "C2", "Hebbian", "classical", "$\\eta\\,y_i x_j$"],
  ["frozen", "C0", "Frozen", "control", "$0$"],
];
const ORDER = RULES.map((r) => r[0]);
const CODE = Object.fromEntries(RULES.map((r) => [r[0], r[1]]));
const BASE = "hsp_first_last_projected";
const LATE = ["hsp_late_only", "hsp_late_minus_early", "hsp_error_gated"];

/* ── tasks: display order (the 3x3 grid reads row by row) ───────────────────── */
const TASKS = [
  ["w15", "wedge $15^\\circ$"], ["w30", "wedge $30^\\circ$"], ["w45", "wedge $45^\\circ$"],
  ["w60", "wedge $60^\\circ$"], ["w75", "wedge $75^\\circ$"], ["half", "half-plane"],
  ["nw60", "wedge $60^\\circ$ noisy"], ["teacher", "teacher"], ["xor", "xor"],
];
const TORDER = TASKS.map((t) => t[0]);
const TNAME = Object.fromEntries(TASKS);
const LADDER = ["w15", "w30", "w45", "w60", "w75", "half"];
const EXTRA = ["nw60", "teacher", "xor"];

/* ── formatting ─────────────────────────────────────────────────────────────── */
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const NA = "--";
const pct1 = (x) => (isNum(x) ? (x * 100).toFixed(1) : NA);
const pct0 = (x) => (isNum(x) ? (x * 100).toFixed(0) : NA);
const pp1 = (x) => (isNum(x) ? (x >= 0 ? "+" : "") + (x * 100).toFixed(1) : NA);
const ci1 = (ci) => (ci && isNum(ci.lo) ? `[${(ci.lo * 100).toFixed(1)}, ${(ci.hi * 100).toFixed(1)}]` : NA);
const f2 = (x) => (isNum(x) ? x.toFixed(2) : NA);
const f3 = (x) => (isNum(x) ? x.toFixed(3) : NA);
const texId = (s) => String(s).replace(/_/g, "\\_");

/* ── writers ────────────────────────────────────────────────────────────────── */
function writeDat(name, header, rows) {
  const cell = (v) => (v === null || v === undefined || (typeof v === "number" && !Number.isFinite(v))) ? "nan"
    : (typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(5)) : String(v));
  writeFileSync(join(OUT, name), [header.join(" "), ...rows.map((r) => r.map(cell).join(" "))].join("\n") + "\n");
}
function writeTex(name, lines) { writeFileSync(join(OUT, name), lines.join("\n") + "\n"); }
const DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"];
const macros = [];
function defNumber(key, value) {
  const name = "num" + key.split(/[^A-Za-z0-9]+/).filter(Boolean)
    .map((w) => w.replace(/[0-9]/g, (d) => DIGITS[+d])).map((w) => w[0].toUpperCase() + w.slice(1)).join("");
  if (macros.some((m) => m.name === name)) throw new Error(`duplicate macro ${name}`);
  macros.push({ name, value: String(value) });
}
function assert(cond, msg) { if (!cond) throw new Error("assertion failed: " + msg); }
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const camelTask = (t) => t[0].toUpperCase() + t.slice(1);
/* figure data are in percent for accuracies, shares and density; alignment is a cosine */
const SCALE = { acc: 100, hf_neuron: 100, hf_mass: 100, hf_cnt: 100, align: 1, dens: 100 };
const P = (v) => (isNum(v) ? v * 100 : null);
const sc = (q, v) => (isNum(v) ? v * SCALE[q] : null);

/* ── sanity: the run is complete and reproduces the published trajectories ──── */
/* BRIEF_PARTIAL=1 relaxes the completeness checks for trial compiles while a run is in
 * progress; the committed build never sets it. */
const PARTIAL = process.env.BRIEF_PARTIAL === "1";
const complete = PARTIAL ? (c, m) => { if (!c) console.warn("partial: " + m); } : assert;
assert(S.arms.length === ORDER.length && ORDER.every((a) => S.arms.includes(a)), "E1 arms");
assert(S.task_order.length === TORDER.length && TORDER.every((t) => S.task_order.includes(t)), "E1 tasks");
for (const a of ORDER) for (const t of TORDER) {
  complete(S.by_arm[a].by_task[t].n_runs === S.seeds, `${a}/${t}: ${S.by_arm[a].by_task[t].n_runs} runs`);
}
complete(S.reproduction.checked && S.reproduction.rows_compared > 0 && S.reproduction.mismatches === 0,
  `reproduction: ${JSON.stringify(S.reproduction).slice(0, 200)}`);
for (const [a, c] of Object.entries(S.reproduction.final_acc_check)) {
  complete(c.agree === true, `final_acc reproduction ${a}: ${JSON.stringify(c)}`);
}
const at = (a, t) => S.by_arm[a].by_task[t];
for (const a of ORDER) for (const t of TORDER) {
  const f = at(a, t).final;
  if (PARTIAL && !at(a, t).n_runs) continue;
  for (const q of ["hf_neuron", "hf_mass", "hf_cnt"]) {
    if (isNum(f[q].mean)) assert(f[q].mean >= 0 && f[q].mean <= 1, `${a}/${t}/${q} in [0,1]`);
  }
  if (LATE.includes(a)) assert(Math.abs(f.hf_mass.mean - 1) < 1e-12, `${a}/${t}: late-gated mass share is 1`);
  if (a === "frozen") assert(f.hf_mass.mean === null, "frozen has no mass share");
}

/* ── counts and provenance ──────────────────────────────────────────────────── */
defNumber("rules", ORDER.length);
defNumber("tasks", TORDER.length);
defNumber("seeds", S.seeds);
defNumber("generations", S.generations);
defNumber("runs", ORDER.length * TORDER.length * S.seeds);
defNumber("rows", S.n_rows);
defNumber("lastQuarterFrom", S.last_quarter_from);
defNumber("genLast", S.generations - 1);
defNumber("pop", MAN.sweep.evo.pop);
defNumber("restarts", MAN.sweep.evo.restarts);
defNumber("innerSteps", MAN.simulation.inner_steps);
defNumber("neurons", MAN.simulation.neurons);
defNumber("runId", texId(S.run_id));
defNumber("gitShort", (META?.git ?? "unknown").slice(0, 7) + (META?.gitDirty ? "*" : ""));
defNumber("repro.rows", S.reproduction.rows_compared);
defNumber("repro.runs", S.reproduction.runs_compared);
defNumber("repro.arms", S.reproduction.arms.length);
defNumber("repro.tasks", S.reproduction.tasks.map((t) => TNAME[t]).join(" and "));
defNumber("mode2.legacyAcc", pct1(M2?.mode2?.arms?.hsp_first_last?.final_acc));

/* ── tables ─────────────────────────────────────────────────────────────────── */
{
  const arms = Object.fromEntries(MAN.sweep.arms.map((a) => [a.arm_id, a]));
  writeTex("tab_rules.tex", RULES.map(([id, code, name, status, formula]) =>
    `\\code{${code}} & ${name} & ${formula} & ${status} & ${arms[id].rule.eta} & ${arms[id].rule.gamma} \\\\`));
  writeTex("tab_tasks.tex", TORDER.map((t) => {
    const T = S.tasks[t], g = T.geometry;
    const width = T.wedge_deg !== null ? `$${T.wedge_deg}^\\circ$` : (T.family === "half" ? "$90^\\circ$" : NA);
    const noise = T.noise !== null ? pct0(T.noise) : NA;
    return `${TNAME[t]} & ${T.family} & ${width} & ${noise} & ${f3(g.share)} & ${g.crossings.toFixed(1)} & ${pct1(g.majority)} & ${pct1(g.line_ceiling)} & ${pct1(g.angle_ceiling)} \\\\`;
  }));
  for (const t of TORDER) {
    const g = S.tasks[t].geometry;
    defNumber(`geom.${t}.majority`, pct1(g.majority));
    defNumber(`geom.${t}.line`, pct1(g.line_ceiling));
    defNumber(`geom.${t}.angle`, pct1(g.angle_ceiling));
    defNumber(`geom.${t}.share`, f3(g.share));
    defNumber(`geom.${t}.crossings`, g.crossings.toFixed(1));
  }
}

/* ── trajectories per task: means, and SE rings for the bands ───────────────── */
const QT = ["acc", "hf_neuron", "hf_mass", "align", "dens", "hf_cnt"];
const QSHORT = { acc: "acc", hf_neuron: "hfn", hf_mass: "hfm", align: "align", dens: "dens", hf_cnt: "hfc" };
let GENS = null;
for (const t of TORDER) {
  const gens = at(ORDER[0], t).trajectory.map((p) => p.gen);
  if (!GENS) GENS = gens;
  assert(JSON.stringify(gens) === JSON.stringify(GENS), `${t}: trajectory gens`);
  const g = S.tasks[t].geometry;
  const header = ["gen", "majority", "line", "angle"], rows = gens.map((x) => [x, P(g.majority), P(g.line_ceiling), P(g.angle_ceiling)]);
  const bheader = ["gen"], bring = [...gens, ...gens.slice().reverse()].map((x) => [x]);
  for (const a of ORDER) {
    const tr = at(a, t).trajectory.length ? at(a, t).trajectory
      : (PARTIAL ? gens.map((g) => ({ gen: g })) : []);
    assert(tr.length === gens.length, `${a}/${t}: trajectory length`);
    for (const q of QT) {
      header.push(`${CODE[a]}${QSHORT[q]}`);
      tr.forEach((p, i) => rows[i].push(sc(q, p[q])));
    }
    for (const q of ["acc", "hf_neuron", "hf_mass"]) {
      bheader.push(`${CODE[a]}${QSHORT[q]}`);
      const lo = tr.map((p) => (isNum(p[q]) ? sc(q, p[q] - (p[q + "_se"] ?? 0)) : null));
      const hi = tr.map((p) => (isNum(p[q]) ? sc(q, p[q] + (p[q + "_se"] ?? 0)) : null));
      [...lo, ...hi.slice().reverse()].forEach((v, i) => bring[i].push(v));
    }
  }
  writeDat(`traj_${t}.dat`, header, rows);
  writeDat(`band_${t}.dat`, bheader, bring);
}
/* smoothed learnability + population mean + majority band rings (figure 2 redesign) */
const GAIN_TASKS = ["w60", "w75", "half", "teacher", "nw60"];
for (const t of TORDER) {
  const gens = at(ORDER[0], t).smoothed.map((p) => p.gen);
  const g = S.tasks[t].geometry;
  const header = ["gen", "majority", "line"], rows = gens.map((x) => [x, P(g.majority), P(g.line_ceiling)]);
  const bheader = ["gen", "maj"], bring = [...gens, ...gens.slice().reverse()].map((x, i) => [x, i < gens.length ? P(g.majority) - 2 : P(g.majority) + 2]);
  for (const a of ORDER) {
    const sm = at(a, t).smoothed, pm = at(a, t).popmean;
    header.push(`${CODE[a]}s`, `${CODE[a]}p`);
    gens.forEach((x, i) => rows[i].push(P(sm[i].acc), P(pm[i].acc)));
    bheader.push(`${CODE[a]}s`);
    const lo = sm.map((q) => P(q.acc - (q.acc_se ?? 0)));
    const hi = sm.map((q) => P(q.acc + (q.acc_se ?? 0)));
    [...lo, ...hi.slice().reverse()].forEach((v, i) => bring[i].push(v));
  }
  writeDat(`trajS_${t}.dat`, header, rows);
  writeDat(`bandS_${t}.dat`, bheader, bring);
  /* replay checkpoints: a conditional include per task so partial data never breaks TeX */
  const rl = at("hsp_first_last", t).relearn;
  const full = rl && rl.n_seeds === S.seeds;
  if (!PARTIAL) assert(full, `relearn missing or partial for ${t}`);
  if (rl && rl.n_seeds >= 2) {
    writeDat(`ckpt_${t}.dat`, ["gen", "a", "e"],
      rl.gens.map((x, i) => [x, P(rl.acc[i]), P(rl.se[i] ?? 0)]));
    writeTex(`ckpt_${t}.tex`, [
      `\\addplot[colC6,only marks,mark=*,mark size=1.05pt,forget plot,error bars/.cd,y dir=both,y explicit,error bar style={colC6,line width=0.5pt}] table[x=gen,y=a,y error=e] {generated/ckpt_${t}.dat};`,
    ]);
  } else {
    writeTex(`ckpt_${t}.tex`, ["% no replay checkpoints available for this task"]);
  }
}
/* gain forest + timing macros (figure 3) */
for (const t of GAIN_TASKS) {
  writeDat(`gain_${t}.dat`, ["y", "md", "eml", "epl", "excl"],
    ORDER.map((a, i) => {
      const L = at(a, t).learning, gci = L.gain.ci;
      const excl = gci && (gci.lo > 0 || gci.hi < 0) ? 1 : 0;
      return [ORDER.length - 1 - i, P(L.gain.md),
        gci ? P(L.gain.md - gci.lo) : null, gci ? P(gci.hi - L.gain.md) : null, excl];
    }));
}
writeTex("gain_labels.tex", [
  `\\newcommand{\\gainRuleTicks}{${ORDER.map((a, i) => ORDER.length - 1 - i).join(",")}}`,
  `\\newcommand{\\gainRuleLabels}{${ORDER.map((a) => CODE[a]).join(",")}}`,
]);
for (const a of ORDER) {
  const c = CODE[a];
  for (const t of TORDER) {
    const L = at(a, t).learning;
    defNumber(`gainL.${c}.${t}`, pp1(L.gain.md));
    defNumber(`gainLci.${c}.${t}`, ci1(L.gain.ci));
    defNumber(`gainLup.${c}.${t}`, `${L.gain.seeds_up}/${L.gain.n}`);
    if (L.gain.vs_frozen) defNumber(`gainVsFrozen.${c}.${t}`, pp1(L.gain.vs_frozen.md));
    defNumber(`tFifty.${c}.${t}`, L.t50 ?? NA);
    defNumber(`tNinety.${c}.${t}`, L.t90 ?? NA);
    defNumber(`roomUsed.${c}.${t}`, isNum(L.room_used) ? pct0(L.room_used) : NA);
  }
}
{
  const rl = S.relearn;
  defNumber("relearn.draws", rl ? rl.draws : NA);
  defNumber("relearn.checkpoints", rl ? rl.checkpoints.length : NA);
  defNumber("relearn.runs", rl ? rl.runs : NA);
  const c6 = at("hsp_first_last", "half");
  if (c6.relearn && c6.relearn.n_seeds >= 2) {
    defNumber("relearn.C6.half.start", pct1(c6.relearn.acc[0]));
    defNumber("relearn.C6.half.end", pct1(c6.relearn.acc[c6.relearn.acc.length - 1]));
  }
  defNumber("maWindow", S.learning_def.ma_window);
  /* population mean for the text: single logged points jitter (for frozen on the
   * half-plane the three shared tasks swing one generation's mean by several points),
   * so start/end average the first and last three logged points */
  for (const a of ["hsp_first_last", "frozen", "hsp_first_last_projected"]) {
    for (const t of ["half", "teacher", "w15", "w60"]) {
      const pm = at(a, t).popmean;
      defNumber(`pop.${CODE[a]}.${t}.start`, pct1(mean(pm.slice(0, 3).map((q) => q.acc))));
      defNumber(`pop.${CODE[a]}.${t}.end`, pct1(mean(pm.slice(-3).map((q) => q.acc))));
    }
  }
}

/* task-averaged trajectories (mean of the nine task means at each generation) */
{
  const header = ["gen"], rows = GENS.map((g) => [g]);
  for (const a of ORDER) for (const q of QT) {
    header.push(`${CODE[a]}${QSHORT[q]}`);
    GENS.forEach((g, i) => {
      const vals = TORDER.map((t) => at(a, t).trajectory[i]?.[q]).filter(isNum);
      rows[i].push(vals.length ? sc(q, mean(vals)) : null);
    });
  }
  writeDat("traj_mean.dat", header, rows);
}

/* ── geometry figure: end-of-evolution shares against the task ladder ──────── */
const XLAB = { w15: "15", w30: "30", w45: "45", w60: "60", w75: "75", half: "90", nw60: "60n", teacher: "teacher", xor: "xor" };
const GH = ["x", "task", "deg", "share", "crossings", "majority", "line", "hfn", "hfnse", "hfm", "hfmse", "hfc", "hfcse",
  "acc", "accse", "accmaj", "hfnzero", "hfmzero", "dens", "align"];
function geomRow(a, t) {
  const T = S.tasks[t], g = T.geometry, f = at(a, t).final, z = at(a, t).gen0;
  return [XLAB[t], t, T.wedge_deg ?? (T.family === "half" ? 90 : null), g.share, g.crossings, P(g.majority), P(g.line_ceiling),
    P(f.hf_neuron.mean), P(f.hf_neuron.se), P(f.hf_mass.mean), P(f.hf_mass.se), P(f.hf_cnt.mean), P(f.hf_cnt.se),
    P(f.acc.mean), P(f.acc.se), P(f.acc.mean - g.majority), P(z.hf_neuron.mean), P(z.hf_mass.mean), P(f.dens.mean), f.align.mean];
}
for (const a of ORDER) {
  writeDat(`geom_${CODE[a]}.dat`, GH, LADDER.map((t) => geomRow(a, t)));
  writeDat(`geomx_${CODE[a]}.dat`, GH, EXTRA.map((t) => geomRow(a, t)));
}
/* the generation-0 band: the range over rules of the gen-0 per-neuron share, per task */
const gen0Row = (t) => {
  const n = ORDER.map((a) => at(a, t).gen0.hf_neuron.mean).filter(isNum);
  const m = ORDER.map((a) => at(a, t).gen0.hf_mass.mean).filter(isNum);
  return [XLAB[t], t, P(mean(n)), P(Math.min(...n)), P(Math.max(...n)), P(mean(m)), P(Math.min(...m)), P(Math.max(...m))];
};
const G0H = ["x", "task", "hfn", "hfnlo", "hfnhi", "hfm", "hfmlo", "hfmhi"];
writeDat("geom_gen0.dat", G0H, LADDER.map(gen0Row));
writeDat("geomx_gen0.dat", G0H, EXTRA.map(gen0Row));

/* ── scatter: one point per (rule, task) at the end of evolution ───────────── */
writeDat("scatter.dat", ["rule", "task", "code", "label", "acc", "accmaj", "align", "hfn", "hfm", "dens", "majority"],
  ORDER.flatMap((a, i) => TORDER.map((t, j) => {
    const f = at(a, t).final, g = S.tasks[t].geometry;
    return [i, j, CODE[a], t, P(f.acc.mean), P(f.acc.mean - g.majority), f.align.mean, P(f.hf_neuron.mean), P(f.hf_mass.mean), P(f.dens.mean), P(g.majority)];
  })));

/* ── rule x task matrix of accuracy minus majority, with paired significance ── */
{
  const rows = [], sig = [];
  ORDER.forEach((a, y) => TORDER.forEach((t, x) => {
    const f = at(a, t).final, g = S.tasks[t].geometry;
    const v = (f.acc.mean - g.majority) * 100;
    const p = a === BASE ? null : S.paired[t]?.[BASE]?.[a];
    const excl = p && (p.ci.lo > 0 || p.ci.hi < 0) ? 1 : 0;
    rows.push([x, y, v, excl, p ? p.md * 100 : null]);
    if (excl) sig.push(`\\sigcell{${x}}{${y}}`);
  }));
  writeDat("matrix.dat", ["x", "y", "v", "sig", "delta"], rows);
  writeTex("matrix_labels.tex", [
    `\\newcommand{\\matrixTasks}{${TORDER.map((t) => TNAME[t].replace(/wedge /, "")).join(",")}}`,
    `\\newcommand{\\matrixArms}{${ORDER.map((a) => CODE[a]).join(",")}}`,
    `\\newcommand{\\matrixTaskCount}{${TORDER.length}}`,
    `\\newcommand{\\matrixArmCount}{${ORDER.length}}`,
    `\\newcommand{\\matrixSigCells}{${sig.join("")}}`,
    `\\newcommand{\\matrixBaseRow}{${ORDER.indexOf(BASE)}}`,
  ]);
  defNumber("matrix.sigCells", sig.length);
}

/* ── transfer submatrix (Mode III, existing run) ────────────────────────────── */
{
  const M = T3.transfer.matrix, rows = [];
  ORDER.forEach((src, y) => ORDER.forEach((tgt, x) => {
    const c = M[src]?.[tgt];
    assert(c && isNum(c.acc), `transfer ${src}->${tgt}`);
    rows.push([x, y, c.acc * 100]);
  }));
  writeDat("transfer.dat", ["x", "y", "acc"], rows);
  writeTex("transfer_labels.tex", [
    `\\newcommand{\\transferLabels}{${ORDER.map((a) => CODE[a]).join(",")}}`,
    `\\newcommand{\\transferCount}{${ORDER.length}}`,
  ]);
  defNumber("transfer.n", M[ORDER[0]][ORDER[0]].n);
  const acc = (s, t) => M[s][t].acc;
  defNumber("transfer.legacySelf", pct1(acc("hsp_first_last", "hsp_first_last")));
  defNumber("transfer.legacyUnderOracle", pct1(acc("hsp_first_last", "oracle_gradient")));
  defNumber("transfer.oracleSelf", pct1(acc("oracle_gradient", "oracle_gradient")));
  defNumber("transfer.oracleUnderLegacy", pct1(acc("oracle_gradient", "hsp_first_last")));
  defNumber("transfer.frozenUnderLegacy", pct1(acc("frozen", "hsp_first_last")));
  defNumber("transfer.gatedSelf", pct1(acc("hsp_error_gated", "hsp_error_gated")));
  defNumber("transfer.gatedUnderLegacy", pct1(acc("hsp_error_gated", "hsp_first_last")));
  defNumber("transfer.gatedUnderOracle", pct1(acc("hsp_error_gated", "oracle_gradient")));
  defNumber("transfer.legacyUnderGated", pct1(acc("hsp_first_last", "hsp_error_gated")));
  defNumber("transfer.legacyUnderPipeline", pct1(acc("hsp_first_last", "hsp_first_last_projected")));
}

/* ── numbers for the text ───────────────────────────────────────────────────── */
const meanOrNull = (v) => (v.length ? mean(v) : null);
const pooled = (a, q) => meanOrNull(TORDER.map((t) => at(a, t).final[q].mean).filter(isNum));
const pooled0 = (a, q) => meanOrNull(TORDER.map((t) => at(a, t).gen0[q].mean).filter(isNum));
for (const a of ORDER) {
  const c = CODE[a];
  defNumber(`final.${c}.acc`, pct1(pooled(a, "acc")));
  defNumber(`final.${c}.accmaj`, pp1(meanOrNull(TORDER.map((t) => at(a, t).final.acc.mean - S.tasks[t].geometry.majority).filter(isNum))));
  defNumber(`final.${c}.hfn`, pct1(pooled(a, "hf_neuron")));
  defNumber(`gen0.${c}.hfn`, pct1(pooled0(a, "hf_neuron")));
  defNumber(`final.${c}.hfc`, pct1(pooled(a, "hf_cnt")));
  defNumber(`gen0.${c}.hfc`, pct1(pooled0(a, "hf_cnt")));
  if (a !== "frozen") {
    defNumber(`final.${c}.hfm`, pct1(pooled(a, "hf_mass")));
    defNumber(`gen0.${c}.hfm`, pct1(pooled0(a, "hf_mass")));
  }
  defNumber(`final.${c}.align`, f2(pooled(a, "align")));
  defNumber(`final.${c}.dens`, pct0(pooled(a, "dens")));
  defNumber(`gen0.${c}.dens`, pct0(pooled0(a, "dens")));
  defNumber(`final.${c}.fb`, pct0(pooled(a, "fb_present")));
  const p = S.paired_pooled[BASE][a];
  if (p) { defNumber(`pooled.${c}.delta`, pp1(p.md)); defNumber(`pooled.${c}.ci`, ci1(p.ci)); defNumber(`pooled.${c}.sig`, f2(p.sig)); }
  const pf = S.paired_pooled.frozen[a];
  if (pf) { defNumber(`vsFrozen.${c}.delta`, pp1(pf.md)); defNumber(`vsFrozen.${c}.ci`, ci1(pf.ci)); }
  for (const t of TORDER) {
    const f = at(a, t).final, z = at(a, t).gen0, g = S.tasks[t].geometry;
    defNumber(`acc.${c}.${t}`, pct1(f.acc.mean));
    defNumber(`accmaj.${c}.${t}`, pp1(f.acc.mean - g.majority));
    defNumber(`hfn.${c}.${t}`, pct1(f.hf_neuron.mean));
    defNumber(`hfnZero.${c}.${t}`, pct1(z.hf_neuron.mean));
    if (a !== "frozen") defNumber(`hfm.${c}.${t}`, pct1(f.hf_mass.mean));
    defNumber(`align.${c}.${t}`, f2(f.align.mean));
    defNumber(`dens.${c}.${t}`, pct0(f.dens.mean));
    defNumber(`fb.${c}.${t}`, pct0(f.fb_present.mean));
    const pt = a === BASE ? null : S.paired[t]?.[BASE]?.[a];
    if (pt) { defNumber(`delta.${c}.${t}`, pp1(pt.md)); defNumber(`ci.${c}.${t}`, ci1(pt.ci)); }
  }
}
/* silent outputs (sweep/e1/silence.mjs): the constant-answer mechanism on narrow cones */
{
  const narrow = ["w15", "w30", "w45"];
  let silentAll = 0, champAll = 0;
  for (const a of ORDER) {
    const c = CODE[a];
    for (const t of TORDER) {
      const r = SIL.by_arm[a][t];
      assert(r.champions === S.seeds, `silence ${a}/${t}`);
      defNumber(`silent.${c}.${t}`, `${r.silent_champions}/${r.champions}`);
      defNumber(`outFired.${c}.${t}`, pct0(r.out_fired_share));
      if (narrow.includes(t)) { silentAll += r.silent_champions; champAll += r.champions; }
    }
  }
  defNumber("silent.narrow.count", `${silentAll}/${champAll}`);
  defNumber("silent.narrow.pct", pct0(silentAll / champAll));
  const learn = ["w60", "w75", "half", "teacher"];
  const silentLearn = learn.reduce((s, t) => s + SIL.by_arm.hsp_first_last[t].silent_champions, 0);
  defNumber("silent.C6.learnable", `${silentLearn}/${learn.length * S.seeds}`);
}
/* rankings and spreads used in the prose */
{
  const byAcc = ORDER.slice().sort((x, y) => (pooled(y, "acc") ?? -1) - (pooled(x, "acc") ?? -1));
  defNumber("rank.best", `\\code{${CODE[byAcc[0]]}}`);
  defNumber("rank.second", `\\code{${CODE[byAcc[1]]}}`);
  defNumber("rank.order", byAcc.map((a) => `\\code{${CODE[a]}}`).join(", "));
  const hfnRange = (a) => { const v = TORDER.map((t) => at(a, t).final.hf_neuron.mean); return [Math.min(...v), Math.max(...v)]; };
  for (const a of ORDER) {
    const [lo, hi] = hfnRange(a);
    defNumber(`hfnRange.${CODE[a]}.lo`, pct1(lo)); defNumber(`hfnRange.${CODE[a]}.hi`, pct1(hi));
    const lad = LADDER.map((t) => at(a, t).final.hf_neuron.mean);
    defNumber(`ladder.${CODE[a]}.narrow`, pct1(lad[0])); defNumber(`ladder.${CODE[a]}.wide`, pct1(lad[lad.length - 1]));
    if (a !== "frozen") {
      const ladm = LADDER.map((t) => at(a, t).final.hf_mass.mean);
      defNumber(`ladderMass.${CODE[a]}.narrow`, pct1(ladm[0])); defNumber(`ladderMass.${CODE[a]}.wide`, pct1(ladm[ladm.length - 1]));
    }
  }
  /* gen-0 per-neuron share is the same for every rule at a task (shared populations, W0
   * and samples): report its spread across rules as a check */
  const g0spread = Math.max(...TORDER.map((t) => {
    const v = ORDER.map((a) => at(a, t).gen0.hf_neuron.mean).filter(isNum);
    return v.length ? Math.max(...v) - Math.min(...v) : 0;
  }));
  defNumber("gen0.hfn.spread", pct1(g0spread));
  defNumber("gen0.hfn.mean", pct1(meanOrNull(TORDER.map((t) => meanOrNull(ORDER.map((a) => at(a, t).gen0.hf_neuron.mean).filter(isNum))).filter(isNum))));
  defNumber("gen0.dens", pct0(meanOrNull(TORDER.map((t) => at(ORDER[0], t).gen0.dens.mean).filter(isNum))));
}

writeTex("numbers.tex", [
  "% generated by export-brief.mjs; do not edit",
  ...macros.map((m) => `\\newcommand{\\${m.name}}{${m.value}}`),
]);
writeTex("macros.md", ["# numbers.tex catalog", "", ...macros.map((m) => `- \\${m.name} = ${m.value}`)]);
console.log(`exported ${macros.length} macros to ${OUT}`);
