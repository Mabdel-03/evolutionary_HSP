/* Exports every number, table body and figure data file the horizon brief uses, from the
 * E2 run (summary.json, horizon.json, relearn.json, controls/) and the E1 summary.
 * Deterministic; zero dependencies; exits non-zero on any assertion failure.
 *   node export-horizon.mjs            (HORIZON_RUN=results/<dir> to point at another run,
 *                                       HORIZON_PARTIAL=1 to tolerate a partial run)
 * Conventions: accuracies and shares are fractions in the JSON and printed as percent;
 * "end" is the end window (last quarter of the run) unless a checkpoint quantity is named;
 * generation 0 is drawn at x = 1 on the log axes. */
import { readFileSync, writeFileSync, readdirSync, existsSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = join(HERE, "..", "..");
const OUT = join(HERE, "generated");
mkdirSync(OUT, { recursive: true });
const PARTIAL = process.env.HORIZON_PARTIAL === "1";

function findRun(name) {
  const hits = readdirSync(join(REPO, "results")).filter((d) => new RegExp(`^[0-9]{8}_${name}_[0-9a-f]{16}$`).test(d));
  if (hits.length !== 1) throw new Error(`expected exactly one run for ${name}, found ${hits.length}`);
  return join(REPO, "results", hits[0]);
}
const readJson = (p) => (existsSync(p) ? JSON.parse(readFileSync(p, "utf8")) : null);
const normalizeLabel = (t) => t.label;
const E2_DIR = process.env.HORIZON_RUN ? join(REPO, process.env.HORIZON_RUN) : findRun("e2_horizon");
const S = readJson(join(E2_DIR, "summary.json")), H = readJson(join(E2_DIR, "horizon.json"));
const MAN = readJson(join(E2_DIR, "manifest.resolved.json")), META = readJson(join(E2_DIR, "meta.json"));
const CONE = readJson(join(E2_DIR, "controls", "cone_control.json")), TR = readJson(join(E2_DIR, "controls", "transfer_nw60.json"));
const S1 = readJson(join(findRun("e1_geometry"), "summary.json"));
if (!S || !H || !MAN) throw new Error("missing summary.json / horizon.json / manifest in " + E2_DIR);
if (!S.e2) throw new Error("not an E2 summary");

/* ── rules, tasks, formatting ───────────────────────────────────────────────── */
const RULES = [
  ["hsp_first_last", "C6", "First-last HSP, signed $W$ (source rule)"],
  ["hsp_late_only_signed", "C7s", "Late-only HSP, signed $W$ (C6 without its one-firing branch)"],
  ["hsp_first_last_projected", "C6p", "First-last HSP, $W\\ge0$"],
  ["hsp_late_only", "C7", "Late-only HSP, $W\\ge0$"],
  ["hsp_error_gated", "C10", "Error-gated HSP"],
  ["oracle_gradient", "C1", "Gradient oracle"],
  ["hebbian", "C2", "Hebbian (first $\\times$ first)"],
  ["frozen", "C0", "Frozen"],
  ["hsp_late_minus_early", "C8", "Late-minus-early HSP"],
];
const ORDER = RULES.map((r) => r[0]).filter((a) => S.arms.includes(a));
const CODE = Object.fromEntries(RULES.map((r) => [r[0], r[1]]));
const TASKS = [["w45", "wedge $45^\\circ$"], ["nw60", "wedge $60^\\circ$ noisy"], ["xor", "xor"],
  ["w60", "wedge $60^\\circ$"], ["w75", "wedge $75^\\circ$"], ["teacher", "teacher"], ["half", "half-plane"]];
const fullCell = (t) => S.arms.every((a) => S.by_arm[a]?.by_task?.[t]?.n_runs === S.seeds);
const TORDER = TASKS.map((t) => t[0]).filter((t) => H.tasks.includes(t) && fullCell(t));
for (const t of H.tasks) if (!TORDER.includes(t) && TASKS.some((x) => x[0] === t)) console.warn(`partial: task ${t} is incomplete and is left out of every figure and table`);
const TNAME = Object.fromEntries(TASKS);
const TARGET = H.target_tasks.filter((t) => TORDER.includes(t));
if (!PARTIAL) assert(TARGET.length === H.target_tasks.length, "every target task complete");
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const NA = "--";
const pct1 = (x) => (isNum(x) ? (x * 100).toFixed(1) : NA);
const pct0 = (x) => (isNum(x) ? (x * 100).toFixed(0) : NA);
const pp1 = (x) => (isNum(x) ? (Math.abs(x * 100) < 0.05 ? "0.0" : (x >= 0 ? "+" : "") + (x * 100).toFixed(1)) : NA);
const z1 = (v) => (Math.abs(v * 100) < 0.05 ? "0.0" : (v * 100).toFixed(1));
const ci1 = (ci) => (ci && isNum(ci.lo) ? `[${z1(ci.lo)}, ${z1(ci.hi)}]` : NA);
const pf = (p) => (isNum(p) ? (p < 0.001 ? "$<0.001$" : p.toFixed(3)) : NA);
const P = (v) => (isNum(v) ? v * 100 : null);
const xg = (g) => g + 1;   // generation g is drawn at x = g + 1 on the log axes
const texId = (s) => String(s).replace(/_/g, "\\_");
const texBand = (b) => (b === null || b === undefined) ? NA : String(b).replace("H_user", "$H_{\\mathrm{user}}$").replace("H_alt", "$H_{\\mathrm{alt}}$");
const texTask = (t) => t.replace(/[0-9]/g, (d) => DIGITS[+d]);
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
const complete = PARTIAL ? (c, m) => { if (!c) console.warn("partial: " + m); } : assert;
const mean = (a) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : null);
const at = (a, t) => S.by_arm[a]?.by_task?.[t];
const cellOK = (a, t) => at(a, t) && at(a, t).n_runs > 0;

/* ── sanity ─────────────────────────────────────────────────────────────────── */
for (const a of ORDER) for (const t of TORDER) complete(at(a, t)?.n_runs === S.seeds, `${a}/${t}: ${at(a, t)?.n_runs} runs`);
complete(S.completeness.violations.length === 0, "completeness");
complete(S.provenance.code_hash !== null, "one code hash");
if (S.reproduction_e1) complete(S.reproduction_e1.checked && S.reproduction_e1.mismatches === 0 && S.reproduction_e1.rows_compared > 0, "reproduction vs E1");

/* ── counts and provenance ──────────────────────────────────────────────────── */
const SKIP = (() => { const i = META?.argv?.indexOf("--skip-tasks") ?? -1; return i >= 0 ? META.argv[i + 1].split(",") : []; })();
const TDESIGN = MAN.sweep.tasks.map((t) => normalizeLabel(t)).filter((t) => !SKIP.includes(t));
const JOBS = S.arms.length * TDESIGN.length * S.seeds;
if (isNum(META?.jobs_to_run)) assert(META.jobs_to_run === JOBS, `jobs_to_run ${META.jobs_to_run} != ${JOBS}`);
defNumber("arms", ORDER.length);
defNumber("tasksRun", TDESIGN.length);
defNumber("tasksSkipped", SKIP.length);
defNumber("tasksComplete", TORDER.length);
defNumber("seeds", S.seeds);
defNumber("generations", S.generations);
defNumber("genLast", S.generations - 1);
defNumber("jobs", JOBS);
defNumber("runsDone", ORDER.reduce((c, a) => c + TORDER.reduce((d, t) => d + (at(a, t)?.n_runs ?? 0), 0), 0));
defNumber("rows", S.n_rows);
defNumber("checkpoints", H.checkpoints.length);
defNumber("draws", S.relearn?.draws ?? NA);
defNumber("logStride", S.log_stride);
defNumber("denseUntil", S.log_dense_until);
defNumber("runId", texId(S.run_id));
defNumber("gitShort", (META?.git ?? "unknown").slice(0, 7) + (META?.gitDirty ? "*" : ""));
defNumber("codeHash", S.provenance.code_hash ?? NA);
defNumber("jumpMargin", pct0(H.jump_margin));
defNumber("endWindowFrom", S.windows.end.lo);
complete(!!S.reproduction_e1?.checked, "reproduction against E1 was checked (aggregate with the E1 raw shards present)");
{
  const r = S.reproduction_e1?.checked ? S.reproduction_e1 : null;
  defNumber("repro.runs", r ? r.runs_compared : NA);
  defNumber("repro.rows", r ? r.rows_compared : NA);
  defNumber("repro.mismatches", r ? r.mismatches : NA);
  defNumber("repro.fields", r ? (r.fields_compared?.length ?? NA) : NA);
  defNumber("repro.ckpts", r ? (r.relearn?.checkpoints_compared ?? NA) : NA);
  defNumber("repro.ckptMismatches", r ? (r.relearn?.mismatches ?? NA) : NA);
}
defNumber("e1.seeds", S1?.seeds ?? NA);
defNumber("e1.generations", S1?.generations ?? NA);

/* ── geometry anchors ───────────────────────────────────────────────────────── */
for (const t of TORDER) {
  const g = S.tasks[t].geometry;
  defNumber(`geom.${t}.majority`, pct1(g.majority));
  defNumber(`geom.${t}.line`, pct1(g.line_ceiling));
  defNumber(`geom.${t}.angle`, pct1(g.angle_ceiling));
  defNumber(`geom.${t}.threshold`, pct1(g.majority + H.jump_margin));
}
if (TR) for (const a of ORDER) if (TR.by_arm[a]) defNumber(`transfer.${CODE[a]}`, pct1(TR.by_arm[a].transfer_level));
if (CONE) {
  for (const [c, r] of Object.entries(CONE.cones)) {
    defNumber(`cone.${c}.majority`, pct1(r.majority));
    defNumber(`cone.${c}.ideal`, pct1(r.ideal));
    for (const arm of ["oracle_gradient", "hsp_first_last", "frozen"]) {
      for (const s of CONE.steps) defNumber(`cone.${c}.${CODE[arm]}.random.${s}`, pct1(r.trained.random[arm][s]));
      defNumber(`cone.${c}.${CODE[arm]}.idealTrained`, pct1(r.ideal_trained[arm]));
    }
  }
}

/* ── tables ─────────────────────────────────────────────────────────────────── */
writeTex("tab_rules.tex", RULES.filter((r) => ORDER.includes(r[0])).map(([id, code, name]) => {
  const arm = MAN.sweep.arms.find((a) => a.arm_id === id);
  return `\\code{${code}} & ${name} & ${arm.rule.eta} & ${arm.rule.gamma} \\\\`;
}));
/* classification: rows = arms, columns = target tasks (k at 200 -> k at end [frozen k]; class) */
const CLASS_ABBR = { "learned by 200": "L200", "learned by 200, still improving": "L200+", "learned late": "LATE", "solved by wiring": "WIRE", "not learned": "no" };
const CLASS_TASKS = [...TARGET, ...TORDER.filter((t) => !TARGET.includes(t))];
writeTex("tab_classes_header.tex", [`Rule & ${CLASS_TASKS.map((t) => TNAME[t].replace(/wedge /, "")).join(" & ")} \\\\`]);
writeTex("tab_classes_cols.tex", [`\\newcommand{\\classCols}{l${"c".repeat(CLASS_TASKS.length)}}`]);
writeTex("tab_classes.tex", ORDER.map((a) => {
  const cells = CLASS_TASKS.map((t) => {
    const j = H.jumps[a]?.[t], c = H.classes[`${a}/${t}`];
    if (!j || !j.n) return NA;
    return `${j.milestones[200]?.k_by ?? 0}$\\to$${j.k_end} ${CLASS_ABBR[c.class] ?? c.class}`;
  });
  return `\\code{${CODE[a]}} & ${cells.join(" & ")} \\\\`;
}));
for (const a of ORDER) for (const t of TORDER) {
  const j = H.jumps[a]?.[t], c = H.classes[`${a}/${t}`];
  if (!j || !j.n) continue;
  defNumber(`k200.${CODE[a]}.${t}`, j.milestones[200]?.k_by ?? 0);
  defNumber(`kStatus200.${CODE[a]}.${t}`, j.milestones[200]?.k_status ?? 0);
  if (j.k_end_transfer !== null && j.k_end_transfer !== undefined) defNumber(`kEndTransfer.${CODE[a]}.${t}`, j.k_end_transfer);
  defNumber(`medianJumpSustained.${CODE[a]}.${t}`, j.median_jump_gen_sustained ?? NA);
  defNumber(`kEnd.${CODE[a]}.${t}`, j.k_end);
  defNumber(`kN.${CODE[a]}.${t}`, j.n);
  defNumber(`kTransient.${CODE[a]}.${t}`, j.k_transient);
  defNumber(`kEndCi.${CODE[a]}.${t}`, j.cp_end ? `[${pct0(j.cp_end.lo)}, ${pct0(j.cp_end.hi)}]` : NA);
  defNumber(`class.${CODE[a]}.${t}`, c.class);
  defNumber(`medianJump.${CODE[a]}.${t}`, j.median_jump_gen ?? NA);
  const ends = Object.values(j.seeds).map((p) => p.end_acc).filter(isNum);
  defNumber(`ckEnd.${CODE[a]}.${t}`, pct1(mean(ends)));
  const h = at(a, t).horizon;
  if (h) {
    defNumber(`gainEnd.${CODE[a]}.${t}`, pp1(h.gain_200_end.md));
    defNumber(`gainEndCi.${CODE[a]}.${t}`, ci1(h.gain_200_end.ci_t));
    defNumber(`gainEndP.${CODE[a]}.${t}`, pf(h.gain_200_end.p_exact));
    defNumber(`aboveMajEnd.${CODE[a]}.${t}`, pp1(h.above_majority_end.md));
    defNumber(`aboveMajEndCi.${CODE[a]}.${t}`, ci1(h.above_majority_end.ci_t));
    if (h.gain_200_end.vs_frozen) defNumber(`gainEndVsFrozen.${CODE[a]}.${t}`, pp1(h.gain_200_end.vs_frozen.md));
    defNumber(`roomLine.${CODE[a]}.${t}`, isNum(h.room_used_line) ? pct0(h.room_used_line) : NA);
    defNumber(`roomAngle.${CODE[a]}.${t}`, isNum(h.room_used_angle) ? pct0(h.room_used_angle) : NA);
  }
  const f = at(a, t).final;
  defNumber(`acc.${CODE[a]}.${t}`, pct1(f.acc.mean));
  const w = at(a, t).windows;
  if (w?.at200) defNumber(`acc200.${CODE[a]}.${t}`, pct1(w.at200.acc.mean));
  for (const q of ["hf_neuron", "hf_mass", "hf_recv", "err_share_mass", "fired", "root_inj_share", "root_outdeg"]) {
    const nm = q.replace(/_(.)/g, (m, c) => c.toUpperCase());
    if (w?.end?.[q]) defNumber(`end.${nm}.${CODE[a]}.${t}`, q === "root_outdeg" ? (isNum(w.end[q].mean) ? w.end[q].mean.toFixed(2) : NA) : pct1(w.end[q].mean));
    if (w?.at200?.[q]) defNumber(`at200.${nm}.${CODE[a]}.${t}`, q === "root_outdeg" ? (isNum(w.at200[q].mean) ? w.at200[q].mean.toFixed(2) : NA) : pct1(w.at200[q].mean));
    const d = at(a, t).shares?.[q]?.delta_200_end;
    if (d) { defNumber(`delta.${nm}.${CODE[a]}.${t}`, pp1(d.md)); defNumber(`deltaCi.${nm}.${CODE[a]}.${t}`, ci1(d.ci_t)); }
  }
}
/* confirmatory family */
writeTex("tab_family.tex", H.confirmatory.family.map((f) =>
  `${TNAME[f.task]} & \\code{${f.label.replace(" - ", "}$-$\\code{")}} & ${pp1(f.md)} & ${ci1(f.ci_t)} & ${pf(f.p_exact)} & ${pf(f.p_holm)}${f.reject_holm ? "$^{*}$" : ""} & ${f.present ? "yes" : (f.class === "no gain" ? "no gain" : "$<3$\\pp")} & ${f.discordant_a_only}/${f.discordant_b_only} & ${pf(f.mcnemar_p_greater)} \\\\`));
defNumber("family.holmNotPresent", H.confirmatory.family.filter((f) => f.reject_holm && !f.present).length);
defNumber("family.tests", H.confirmatory.family.length);
defNumber("family.rejections", H.confirmatory.family.filter((f) => f.reject_holm).length);
for (const f of H.confirmatory.family) {
  const key = `${f.label.replace(" - ", "Minus").replace(/\s/g, "")}.${f.task}`;
  defNumber(`fam.${key}.md`, pp1(f.md)); defNumber(`fam.${key}.p`, pf(f.p_exact)); defNumber(`fam.${key}.holm`, pf(f.p_holm));
  defNumber(`fam.${key}.ci`, ci1(f.ci_t)); defNumber(`fam.${key}.class`, f.class); defNumber(`fam.${key}.present`, f.present ? "yes" : "no");
  defNumber(`fam.${key}.disc`, `${f.discordant_a_only}/${f.discordant_b_only}`);
}
for (const [k, v] of Object.entries(H.confirmatory.pooled_mcnemar)) {
  const key = k.replace(" - ", "Minus").replace(/\s/g, "");
  defNumber(`pooled.${key}.aOnly`, v.a_only); defNumber(`pooled.${key}.bOnly`, v.b_only); defNumber(`pooled.${key}.p`, pf(v.p_greater));
}
/* necessity */
const necRows = [];
for (const a of Object.keys(H.necessity)) for (const t of Object.keys(H.necessity[a])) {
  const r = H.necessity[a][t];
  if (!r.n_jumped) continue;
  defNumber(`nec.${CODE[a]}.${t}.n`, r.n_jumped);
  const ident = r.d_no_one.identical_by_construction;
  defNumber(`nec.${CODE[a]}.${t}.dOne`, ident ? "0 (by construction)" : pp1(r.d_no_one.mean)); defNumber(`nec.${CODE[a]}.${t}.dOneP`, ident ? NA : pf(r.d_no_one.p_sign));
  defNumber(`nec.${CODE[a]}.${t}.dOneFlipP`, ident ? NA : pf(r.d_no_one.p_flip));
  defNumber(`nec.${CODE[a]}.${t}.dTwo`, pp1(r.d_no_two.mean)); defNumber(`nec.${CODE[a]}.${t}.dTwoP`, pf(r.d_no_two.p_sign));
  defNumber(`nec.${CODE[a]}.${t}.dTwoSustained`, pp1(r.d_no_two_sustained?.mean));
  if (r.d_no_one.ci_t) { defNumber(`nec.${CODE[a]}.${t}.dOneCi`, ci1(r.d_no_one.ci_t)); defNumber(`nec.${CODE[a]}.${t}.dTwoCi`, ci1(r.d_no_two.ci_t)); }
  r.per_seed.forEach((p) => necRows.push([CODE[a], t, TORDER.indexOf(t), ORDER.indexOf(a), p.seed, P(p.final.own), P(p.final.no_one), P(p.final.no_two), P(p.d_no_one), P(p.d_no_two), p.jump_gen]));
}
writeDat("necessity.dat", ["code", "task", "ti", "ai", "seed", "own", "noone", "notwo", "done", "dtwo", "jump"], necRows);
for (const a of ["hsp_first_last", "hsp_first_last_projected", "hsp_late_only_signed"]) {
  const rows = necRows.filter((r) => r[0] === CODE[a]).map((r) => r.slice(2));
  const shifted = rows.map((r) => [r[0] - 0.22, r[0], r[0] + 0.22, ...r]);
  writeDat(`necessity_${CODE[a]}.dat`, ["xo", "xn", "xt", "ti", "ai", "seed", "own", "noone", "notwo", "done", "dtwo", "jump"],
    shifted.length ? shifted : [[0, 0, 0, 0, 0, -1, null, null, null, null, null, 0]]);
  writeTex(`necessity_${CODE[a]}.tex`, rows.length ? [
    `\\addplot[col${CODE[a]},only marks,mark=*,mark size=1.4pt] table[x=xo,y=own] {generated/necessity_${CODE[a]}.dat};`,
    `\\addplot[col${CODE[a]},only marks,mark=o,mark size=1.4pt] table[x=xn,y=noone] {generated/necessity_${CODE[a]}.dat};`,
    `\\addplot[col${CODE[a]},only marks,mark=x,mark size=1.8pt] table[x=xt,y=notwo] {generated/necessity_${CODE[a]}.dat};`,
  ] : [`% no jumped seeds for ${CODE[a]}`]);
}
writeTex("necessity_all.tex", ["hsp_first_last", "hsp_first_last_projected", "hsp_late_only_signed"].filter((a) => ORDER.includes(a))
  .map((a) => `\\input{generated/necessity_${CODE[a]}.tex}`));
writeTex("necessity_task_labels.tex", [`\\newcommand{\\necessityTaskTicks}{${TORDER.map((t, i) => i).join(",")}}`,
  `\\newcommand{\\necessityTaskLabels}{${TORDER.map((t) => TNAME[t].replace(/wedge /, "")).join(",")}}`,
  `\\newcommand{\\necessityTaskCount}{${TORDER.length}}`]);
writeTex("tab_necessity.tex", Object.keys(H.necessity).flatMap((a) => Object.keys(H.necessity[a]).filter((t) => H.necessity[a][t].n_jumped).map((t) => {
  const r = H.necessity[a][t];
  const ident = r.d_no_one.identical_by_construction;
  return `\\code{${CODE[a]}} & ${TNAME[t]} & ${r.n_jumped} & ${ident ? "0 (by constr.)" : pp1(r.d_no_one.mean) + " " + ci1(r.d_no_one.ci_t)} & ${ident ? NA : pf(r.d_no_one.p_sign)} & ${pp1(r.d_no_two.mean)} ${ci1(r.d_no_two.ci_t)} & ${pf(r.d_no_two.p_sign)} & ${pp1(r.d_no_two_sustained?.mean)} \\\\`;
})));
/* share levels in jumped seeds */
const LEVEL_ARMS = ["hsp_first_last", "hsp_late_only_signed", "hsp_first_last_projected"].filter((a) => ORDER.includes(a));
writeTex("tab_levels.tex", LEVEL_ARMS.flatMap((a) => TORDER.filter((t) => H.levels[a]?.[t]?.n_jumped).map((t) => {
  const r = H.levels[a][t];
  const v = (q) => pct0(r.jumped[q]?.mean), o = (q) => pct0(r.other[q]?.mean);
  return `\\code{${CODE[a]}} & ${TNAME[t]} & ${r.n_jumped} & ${v("err_share_mass")} & ${v("hf_mass")} & ${v("hf_recv")} & ${v("fired")} & ${v("root_inj_share")} & ${r.root_outdeg_positive}/${r.n_jumped} & ${r.n_other ? o("err_share_mass") : NA} & ${texBand(r.band)} \\\\`;
})));
for (const a of ORDER) for (const t of TORDER) {
  const r = H.levels[a]?.[t]; if (!r?.n_jumped) continue;
  defNumber(`lvl.${CODE[a]}.${t}.errMass`, pct0(r.jumped.err_share_mass?.mean)); defNumber(`lvl.${CODE[a]}.${t}.hfMass`, pct0(r.jumped.hf_mass?.mean));
  defNumber(`lvl.${CODE[a]}.${t}.band`, texBand(r.band)); defNumber(`lvl.${CODE[a]}.${t}.outdeg`, `${r.root_outdeg_positive}/${r.n_jumped}`);
  defNumber(`lvl.${CODE[a]}.${t}.errMassOther`, r.n_other ? pct0(r.other.err_share_mass?.mean) : NA); defNumber(`lvl.${CODE[a]}.${t}.hfMassOther`, r.n_other ? pct0(r.other.hf_mass?.mean) : NA);
  defNumber(`lvl.${CODE[a]}.${t}.zeroOutdegSeeds`, `${r.champion_outdeg.seeds_with_a_zero_outdeg_champion}/${r.champion_outdeg.seeds_checked}`);
  defNumber(`lvl.${CODE[a]}.${t}.zeroOutdegCkpts`, `${r.champion_outdeg.zero_outdeg_checkpoints}/${r.champion_outdeg.above_checkpoints}`);
}

/* question (a): the split over the horizon, generations 150-199 against the end window */
{
  const w = (a, t, win, q) => at(a, t)?.windows?.[win]?.[q]?.mean;
  const arrow = (a, t, q) => `${pct0(w(a, t, "at200", q))}$\\to$${pct0(w(a, t, "end", q))}`;
  const SH_TASKS = [...TARGET, ...TORDER.filter((t) => !TARGET.includes(t))];
  const has = (a) => ORDER.includes(a);
  writeTex("tab_shares.tex", SH_TASKS.map((t) => [
    TNAME[t],
    has("hsp_first_last") ? arrow("hsp_first_last", t, "hf_neuron") : NA,
    has("hsp_late_only_signed") ? arrow("hsp_late_only_signed", t, "hf_neuron") : NA,
    has("frozen") ? arrow("frozen", t, "hf_neuron") : NA,
    has("hsp_first_last") ? arrow("hsp_first_last", t, "hf_mass") : NA,
    has("hsp_first_last") ? arrow("hsp_first_last", t, "err_share_mass") : NA,
    has("hsp_late_only_signed") ? arrow("hsp_late_only_signed", t, "err_share_mass") : NA,
  ].join(" & ") + " \\\\"));
  for (const a of ORDER) for (const t of SH_TASKS) for (const q of ["hf_neuron", "hf_mass", "err_share_mass"]) {
    const d = at(a, t)?.shares?.[q]?.delta_200_end; if (!d) continue;
    const nm = q.replace(/_(.)/g, (m, c) => c.toUpperCase());
    defNumber(`shift.${nm}.${CODE[a]}.${t}.md`, pp1(d.md)); defNumber(`shift.${nm}.${CODE[a]}.${t}.ci`, ci1(d.ci_t));
  }
  /* ranges of the 200 -> end change over task groups, for the text */
  const learned = (a) => SH_TASKS.filter((t) => H.classes[`${a}/${t}`] && H.classes[`${a}/${t}`].class !== "not learned");
  const notLearned = (a) => SH_TASKS.filter((t) => H.classes[`${a}/${t}`]?.class === "not learned");
  const range = (a, ts, q) => { const v = ts.map((t) => at(a, t)?.shares?.[q]?.delta_200_end?.md).filter(isNum); return v.length ? `${pp1(Math.min(...v))} to ${pp1(Math.max(...v))}` : NA; };
  for (const a of ["hsp_first_last", "hsp_late_only_signed", "frozen", "hsp_first_last_projected"].filter(has)) {
    const all = SH_TASKS;
    defNumber(`shiftRange.hfNeuron.${CODE[a]}.all`, range(a, all, "hf_neuron"));
    defNumber(`shiftRange.errShareMass.${CODE[a]}.learned`, range(a, learned(a), "err_share_mass"));
    defNumber(`shiftRange.errShareMass.${CODE[a]}.notLearned`, range(a, notLearned(a), "err_share_mass"));
    defNumber(`shiftRange.hfMass.${CODE[a]}.learned`, range(a, learned(a), "hf_mass"));
    defNumber(`nLearned.${CODE[a]}`, learned(a).length);
  }
}
/* question (c) across tasks */
{
  const AT = H.spearman.across_tasks ?? {};
  for (const a of ["hsp_first_last", "hsp_late_only_signed"]) {
    const r = AT[a]; if (!r) continue;
    defNumber(`across.${CODE[a]}.nTasks`, r.n_tasks);
    defNumber(`across.${CODE[a]}.rhoErr`, isNum(r.rho_err_share) ? r.rho_err_share.toFixed(2) : NA);
    defNumber(`across.${CODE[a]}.rhoHebbMass`, isNum(r.rho_hebb_mass) ? r.rho_hebb_mass.toFixed(2) : NA);
    defNumber(`across.${CODE[a]}.rhoHebbNeuron`, isNum(r.rho_hebb_neuron) ? r.rho_hebb_neuron.toFixed(2) : NA);
    defNumber(`across.${CODE[a]}.detectable`, isNum(r.detectable_rho) ? r.detectable_rho.toFixed(2) : NA);
    for (const p of r.points) {
      defNumber(`across.${CODE[a]}.${p.task}.jump`, p.median_jump_gen);
      defNumber(`across.${CODE[a]}.${p.task}.err`, pct0(p.err_share_mass));
      defNumber(`across.${CODE[a]}.${p.task}.hebbMass`, pct1(p.hebb_mass));
    }
  }
  const pts6 = AT.hsp_first_last?.points ?? [], pts7 = AT.hsp_late_only_signed?.points ?? [];
  const order = [...pts6].sort((x, y) => x.median_jump_gen - y.median_jump_gen).map((p) => p.task);
  writeTex("tab_time.tex", order.map((t) => {
    const p6 = pts6.find((p) => p.task === t), p7 = pts7.find((p) => p.task === t);
    return `${TNAME[t]} & ${p6.k_end} & ${p6.median_jump_gen} & ${pct0(p6.err_share_mass)} & ${pct1(p6.hebb_mass)} & ${p7 ? p7.k_end : NA} & ${p7 ? p7.median_jump_gen : NA} & ${p7 ? pct0(p7.err_share_mass) : NA} \\\\`;
  }));
  /* necessity ranges over the tasks the signed rules learned */
  const necRange = (a, key) => { const v = Object.values(H.necessity[a] ?? {}).filter((r) => r.n_jumped >= 5).map((r) => r[key]?.mean).filter(isNum); return v.length ? `${pp1(Math.min(...v))} to ${pp1(Math.max(...v))}` : NA; };
  const necN = (a) => Object.values(H.necessity[a] ?? {}).filter((r) => r.n_jumped >= 5).length;
  for (const a of ["hsp_first_last", "hsp_late_only_signed"]) {
    defNumber(`necRange.${CODE[a]}.dOne`, necRange(a, "d_no_one")); defNumber(`necRange.${CODE[a]}.dTwo`, necRange(a, "d_no_two")); defNumber(`necRange.${CODE[a]}.nTasks`, necN(a));
  }
}
/* Spearman (descriptive) and DiD summaries */
for (const [k, v] of Object.entries(H.spearman.within_cell)) {
  const [a, t] = k.split("/"); if (!ORDER.includes(a) || !TORDER.includes(t)) continue;
  defNumber(`rho.${CODE[a]}.${t}`, isNum(v.rho) ? v.rho.toFixed(2) : NA); defNumber(`rhoN.${CODE[a]}.${t}`, v.n);
  defNumber(`rhoCi.${CODE[a]}.${t}`, v.ci ? `[${v.ci.lo.toFixed(2)}, ${v.ci.hi.toFixed(2)}]` : NA); defNumber(`rhoDet.${CODE[a]}.${t}`, isNum(v.detectable_rho) ? v.detectable_rho.toFixed(2) : NA);
}
for (const a of ORDER) for (const t of TORDER) {
  const rows = H.did?.[a]?.[t]; if (!rows) continue;
  const avail = rows.filter((r) => r.available);
  defNumber(`did.${CODE[a]}.${t}.n`, avail.length); defNumber(`did.${CODE[a]}.${t}.nJumped`, rows.length);
  if (avail.length) {
    defNumber(`did.${CODE[a]}.${t}.errDelta`, pp1(mean(avail.map((r) => r.delta.err_share_mass).filter(isNum))));
    defNumber(`did.${CODE[a]}.${t}.errDidOthers`, pp1(mean(avail.map((r) => r.did_others.err_share_mass).filter(isNum))));
    defNumber(`did.${CODE[a]}.${t}.errDidFrozen`, pp1(mean(avail.map((r) => r.did_frozen.err_share_mass).filter(isNum))));
  }
}
/* ── figure data ────────────────────────────────────────────────────────────── */
/* checkpoint curves per task: seed mean and SE ring per arm, majority / line / threshold columns */
const CURVE_ARMS = ORDER;
for (const t of TORDER) {
  const g = S.tasks[t].geometry;
  const gens = H.checkpoints;
  const header = ["x", "gen", "majority", "line", "thr"], rows = gens.map((x) => [xg(x), x, P(g.majority), P(g.line_ceiling), P(g.majority + H.jump_margin)]);
  const bheader = ["x"], bring = [...gens, ...gens.slice().reverse()].map((x) => [xg(x)]);
  for (const a of CURVE_ARMS) {
    const rl = cellOK(a, t) ? at(a, t).relearn : null;
    header.push(`${CODE[a]}a`, `${CODE[a]}e`);
    gens.forEach((x, i) => rows[i].push(rl ? P(rl.acc[i]) : null, rl ? P(rl.se[i] ?? 0) : null));
    bheader.push(`${CODE[a]}a`);
    const lo = gens.map((x, i) => (rl && isNum(rl.acc[i]) ? P(rl.acc[i] - (rl.se[i] ?? 0)) : null));
    const hi = gens.map((x, i) => (rl && isNum(rl.acc[i]) ? P(rl.acc[i] + (rl.se[i] ?? 0)) : null));
    [...lo, ...hi.slice().reverse()].forEach((v, i) => bring[i].push(v));
  }
  writeDat(`ckpt_${t}.dat`, header, rows);
  writeDat(`ckband_${t}.dat`, bheader, bring);
  /* per-seed curves and jump markers for the arms drawn in colour */
  for (const a of CURVE_ARMS) {
    const j = H.jumps[a]?.[t];
    const marks = j ? Object.entries(j.seeds).filter(([, p]) => p.jumped && p.jump_gen !== null).map(([s, p]) => {
      const seedRow = Object.values(j.seeds).indexOf(p);
      return [xg(p.jump_gen), p.jump_gen, +s, P(g.majority + H.jump_margin)];
    }) : [];
    writeDat(`jump_${t}_${CODE[a]}.dat`, ["x", "gen", "seed", "y"], marks.length ? marks : [[1, 0, -1, null]]);
    writeTex(`jump_${t}_${CODE[a]}.tex`, marks.length
      ? [`\\addplot[s${CODE[a]},only marks,mark=|,mark size=3pt,forget plot] table[x=x,y=y] {generated/jump_${t}_${CODE[a]}.dat};`]
      : [`% no jumped seeds for ${CODE[a]} on ${t}`]);
  }
  /* population mean (dense stride points + bins) per arm */
  const pmH = ["x", "gen"], pmRows = [];
  const refArm = CURVE_ARMS.find((a) => cellOK(a, t)) ?? CURVE_ARMS[0];
  const pm0 = cellOK(refArm, t) ? at(refArm, t).popmean : [];
  const pgens = pm0.filter((p) => p.binned || p.gen < S.log_dense_until).map((p) => p.gen).sort((a, b) => a - b);
  pgens.forEach((x) => pmRows.push([xg(x), x]));
  for (const a of CURVE_ARMS) {
    pmH.push(`${CODE[a]}p`);
    const pm = cellOK(a, t) ? at(a, t).popmean : [];
    pgens.forEach((x, i) => pmRows[i].push(P(pm.find((p) => p.gen === x)?.acc)));
  }
  writeDat(`pop_${t}.dat`, pmH, pmRows);
  /* share bins per task (dense trajectory below 200 at stride 5 + log bins above) */
  const shH = ["x", "gen"], shRows = [];
  const tr0 = cellOK(refArm, t) ? at(refArm, t) : null;
  const sgens = tr0 ? [...tr0.trajectory.map((p) => p.gen).filter((g) => g < S.log_dense_until), ...tr0.bins.map((b) => b.gen)].sort((a, b) => a - b) : [];
  sgens.forEach((x) => shRows.push([xg(x), x]));
  for (const a of CURVE_ARMS) {
    for (const q of ["err_share_mass", "hf_mass", "hf_recv", "hf_neuron", "fired", "root_inj_share"]) shH.push(`${CODE[a]}${q.replace(/_/g, "")}`);
    const c = cellOK(a, t) ? at(a, t) : null;
    sgens.forEach((x, i) => {
      const p = c ? (c.trajectory.find((q) => q.gen === x) ?? c.bins.find((b) => b.gen === x)) : null;
      for (const q of ["err_share_mass", "hf_mass", "hf_recv", "hf_neuron", "fired", "root_inj_share"]) shRows[i].push(P(p?.[q]));
    });
  }
  writeDat(`share_${t}.dat`, shH, shRows);
  /* jump-count ladder per task: milestones x arms (k_by, cumulative over final jumpers; and k_status) */
  const ms = Object.keys(H.jumps[refArm]?.[t]?.milestones ?? {}).map(Number).sort((a, b) => a - b);
  const lH = ["x", "gen"], lRows = ms.map((m) => [xg(m), m]);
  for (const a of CURVE_ARMS) {
    lH.push(`${CODE[a]}kby`, `${CODE[a]}kst`);
    ms.forEach((m, i) => { const j = H.jumps[a]?.[t]; lRows[i].push(j ? j.milestones[m].k_by : null, j ? j.milestones[m].k_status : null); });
  }
  writeDat(`ladder_${t}.dat`, lH, lRows);
  /* ablation forest at the end window */
  const F = H.forest[t] ?? {};
  const pairs = Object.keys(F);
  writeDat(`forest_${t}.dat`, ["y", "md", "eml", "epl", "present"], pairs.map((k, i) => {
    const v = F[k];
    return [pairs.length - 1 - i, P(v.md), v.ci_t ? P(v.md - v.ci_t.lo) : null, v.ci_t ? P(v.ci_t.hi - v.md) : null, v.present ? 1 : 0];
  }));
  writeTex(`forest_${t}_labels.tex`, [`\\newcommand{\\forestTicks${texTask(t)}}{${pairs.map((k, i) => pairs.length - 1 - i).join(",")}}`,
    `\\newcommand{\\forestLabels${texTask(t)}}{${pairs.map((k) => k.replace(" - ", "$-$")).join(",")}}`,
    `\\newcommand{\\forestCount${texTask(t)}}{${pairs.length}}`]);
  for (const k of pairs) {
    const key = k.replace(" - ", "Minus").replace(/\s/g, "");
    defNumber(`forest.${key}.${t}.md`, pp1(F[k].md)); defNumber(`forest.${key}.${t}.ci`, ci1(F[k].ci_t)); defNumber(`forest.${key}.${t}.p`, pf(F[k].p_exact));
  }
}
const COLORED = ["hsp_first_last", "hsp_late_only_signed", "hsp_first_last_projected", "oracle_gradient", "frozen"].filter((a) => ORDER.includes(a));
const GRAY = ["hsp_late_only", "hsp_error_gated", "hebbian", "hsp_late_minus_early"].filter((a) => ORDER.includes(a));
const MASS = ["hsp_first_last", "hsp_first_last_projected", "oracle_gradient", "hebbian"].filter((a) => ORDER.includes(a));
const ABL = ["hsp_first_last", "hsp_late_only_signed", "hsp_first_last_projected"].filter((a) => ORDER.includes(a));
const LEGNAME = { hsp_first_last: "signed-$W$ source rule", hsp_late_only_signed: "signed late-only", hsp_first_last_projected: "projected",
  oracle_gradient: "oracle", frozen: "frozen" };
{
  const entries = [...COLORED.map((a) => [`\\addlegendimage{s${CODE[a]}}`, `\\code{${CODE[a]}} ${LEGNAME[a]}`]),
    ...(GRAY.length ? [["\\addlegendimage{black!40,line width=0.5pt}", GRAY.map((a) => `\\code{${CODE[a]}}`).join("/")]] : []),
    ["\\addlegendimage{black!55,dashed,thin}", "majority"], ["\\addlegendimage{black!30,thin}", "majority $+5$\\pp"],
    ["\\addlegendimage{black!55,dotted,thin}", "best half-plane"], ["\\addlegendimage{colC6,only marks,mark=|,mark size=3pt}", "jump (per seed)"]];
  writeTex("legend_curves.tex", [
    `\\newcommand{\\legCurvesImages}{${entries.map(([img, txt]) => `${img}\\addlegendentry{${txt}}`).join("")}}`,
    `\\newcommand{\\legCurvesColumns}{${entries.length}}`,
  ]);
}
{
  const cols = Math.min(4, TORDER.length), rows = Math.ceil(TORDER.length / cols);
  writeTex("panels.tex", [
    `\\newcommand{\\panelGroup}{${cols} by ${rows}}`,
    `\\newcommand{\\panelLegendPath}{(group c1r${rows}.south west) -- (group c1r${rows}.south west -| group c${cols}r1.south east)}`,
    `\\newcommand{\\curvePanels}{${TORDER.map((t, i) => `\\curvepanel{${t}}{${TNAME[t]}}{${i === 0 ? `legend to name=legCurves,legend columns=${Math.min(5, COLORED.length + (GRAY.length ? 1 : 0) + 4)},legend style={font=\\scriptsize,draw=none,/tikz/every even column/.append style={column sep=0.2cm}}` : ""}}{${i === 0 ? "\\legCurvesImages" : ""}}`).join("")}}`,
    `\\newcommand{\\sharePanels}{${TORDER.map((t) => `\\sharepanel{${t}}{${TNAME[t]}}{}`).join("")}}`,
    `\\newcommand{\\forestPanels}{${TORDER.map((t, i) => `\\forestpanel{${t}}{${texTask(t)}}{${TNAME[t]}}{${[i % cols === 0 ? "" : "yticklabels={}", i >= (rows - 1) * cols ? "xlabel={difference (pp)}" : ""].filter(Boolean).join(",")}}`).join("")}}`,
    `\\newcommand{\\ladderPanels}{${TARGET.map((t) => `\\ladderpanel{${t}}{${TNAME[t]}}{}`).join("")}}`,
    `\\newcommand{\\ladderGroup}{${TARGET.length} by 1}`,
  ]);
}
writeTex("forest_labels.tex", TORDER.map((t) => `\\input{generated/forest_${t}_labels.tex}`));
writeTex("labels.tex", [
  `\\newcommand{\\horizonArms}{${ORDER.map((a) => CODE[a]).join(",")}}`,
  `\\newcommand{\\curveArms}{${COLORED.map((a) => CODE[a]).join(",")}}`,
  `\\newcommand{\\curveGray}{${GRAY.map((a) => CODE[a]).join(",")}}`,
  `\\newcommand{\\massArms}{${MASS.map((a) => CODE[a]).join(",")}}`,
  `\\newcommand{\\ablArms}{${ABL.map((a) => CODE[a]).join(",")}}`,
  `\\newcommand{\\numTargetTaskCount}{${TARGET.length}}`,
  `\\newcommand{\\horizonTasks}{${TORDER.join(",")}}`,
  `\\newcommand{\\horizonTargetTasks}{${TARGET.join(",")}}`,
]);

/* ── numbers.tex ────────────────────────────────────────────────────────────── */
writeFileSync(join(HERE, "generated", "numbers.tex"),
  macros.map((m) => `\\newcommand{\\${m.name}}{${m.value}}`).join("\n") + "\n");
writeFileSync(join(HERE, "generated", "macros.md"), macros.map((m) => `- \\${m.name} = ${m.value}`).join("\n") + "\n");
console.log(`exported ${macros.length} macros, ${TORDER.length} tasks, ${ORDER.length} arms from ${E2_DIR}${PARTIAL ? " (partial)" : ""}`);
