/* Exports every number, table body, and figure data file the report uses from the
 * committed results under results/. Deterministic; zero dependencies; exits non-zero on
 * any assertion failure. Usage: node export-data.mjs [--recompute-paired]
 *
 * Encoding rules (analysis/aggregate.mjs): Mode I checkpoint acc_ci is a zero-centered
 * offset; paired ci is absolute; root_injection_rate == null means uninstrumented (exact-
 * legacy arms); a null clip_rate/sign_agree on an instrumented arm means exactly zero;
 * factorial base_acc is wedge-only; Mode II score = last-quarter champion accuracy. */
import { readFileSync, writeFileSync, readdirSync, existsSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = join(HERE, "..");
const OUT = join(HERE, "generated");
mkdirSync(OUT, { recursive: true });
const RECOMPUTE = process.argv.includes("--recompute-paired");

/* ── run discovery ─────────────────────────────────────────────────────────── */
const RUN_KINDS = { stage0: "stage0_sanity", screen: "stage1_screen", confirm: "stage1_confirm",
  mode2: "stage1_mode2", devarms1: "sweep11_devarms", devarms2: "sweep11_devarms_mode2",
  transfer: "mode3_transfer", factorial: "stage2_factorial", composites: "composites",
  diag36: "diagnostics36",
  /* spec §59, the Dale's law sweep */
  daleSanity: "dale_sanity", daleScreen: "dale_screen", daleConfirm: "dale_confirm",
  daleMode2: "dale_mode2", daleP2: "dale_p2", daleEI: "dale_ei80", daleFloor: "dale_floor" };
/* The date prefix is part of a run id but not part of its identity; matching it exactly
 * would make every later experiment invisible to the exporter rather than an error. */
function findRun(name) {
  const hits = readdirSync(join(REPO, "results")).filter((d) => new RegExp(`^[0-9]{8}_${name}_[0-9a-f]{16}$`).test(d));
  if (hits.length !== 1) throw new Error(`expected exactly one run for ${name}, found ${hits.length}`);
  return join(REPO, "results", hits[0]);
}
const readJson = (p) => (existsSync(p) ? JSON.parse(readFileSync(p, "utf8")) : null);
const readText = (p) => (existsSync(p) ? readFileSync(p, "utf8") : null);
const R = {};
for (const [k, name] of Object.entries(RUN_KINDS)) {
  const dir = findRun(name);
  R[k] = { dir, id: dir.split("/").pop(), summary: readJson(join(dir, "summary.json")),
    factorial: readJson(join(dir, "factorial.json")), robustness: readJson(join(dir, "robustness.json")),
    manifest: readJson(join(dir, "manifest.resolved.json")), meta: readJson(join(dir, "meta.json")),
    gate: readText(join(dir, "gate.md")), diag: readText(join(dir, "diagnostics36.md")) };
}

/* ── arm registry (codes are TeX-safe) ─────────────────────────────────────── */
const RULES = [
  ["frozen", "C0", "Frozen weights", "control"],
  ["oracle_gradient", "C1", "True-gradient oracle", "oracle"],
  ["hebbian", "C2", "Hebbian", "classical"],
  ["oja", "C3", "Oja", "classical"],
  ["bcm", "C4", "BCM", "classical"],
  ["stdp_pair", "C5", "Pair STDP", "classical"],
  ["eligibility_three_factor", "C9", "Three-factor eligibility", "hsp"],
  ["random_norm_matched", "Rnd", "Norm-matched random", "control"],
  ["hsp_first_last", "C6", "First-last HSP, exact legacy", "hsp"],
  ["hsp_first_last_legacy_projected", "C6f", "Legacy with floor", "hsp"],
  ["hsp_first_last_projected", "C6p", "First-last HSP, pipeline", "hsp"],
  ["hsp_first_last_reserved_injection", "C6r", "Reserved injection", "control"],
  ["hsp_late_only", "C7", "Late-only HSP", "hsp"],
  ["hsp_late_minus_early", "C8", "Late-minus-early HSP", "hsp"],
  ["hsp_error_gated", "C10", "Error-gated HSP", "hsp"],
];
const ORDER = RULES.map((r) => r[0]);
const CODE = Object.fromEntries(RULES.map((r) => [r[0], r[1]]));
const NAME = Object.fromEntries(RULES.map((r) => [r[0], r[2]]));
const FAMILY = Object.fromEntries(RULES.map((r) => [r[0], r[3]]));
const BASE = "hsp_first_last_projected";

/* Dale arms (spec §59). Held apart from RULES/ORDER so that adding them cannot perturb a
 * single existing table or macro; the Dale block below is purely additive. */
const DALE_RULES = [
  ["hsp_first_last_effective", "C6e", "First-last HSP, effective space", "source variant"],
  ["hsp_error_gated_effective", "C10e", "Error-gated HSP, effective space", "proposed"],
  ["hsp_dale_typed", "C11", "Type-conditioned HSP", "proposed"],
  ["inhibitory_homeostatic", "C12", "Inhibitory homeostatic", "canonical"],
];
const DCODE = { ...CODE, ...Object.fromEntries(DALE_RULES.map((r) => [r[0], r[1]])) };
const DNAME = { ...NAME, ...Object.fromEntries(DALE_RULES.map((r) => [r[0], r[2]])) };
/* an arm id is `<ruleId>` or `<ruleId>__dale[...]`; the code carries a Dale superscript */
function daleCode(armId) {
  const m = /^(.*?)__dale(.*)$/.exec(armId);
  const sup = "$^{\\mathrm{D}}$";
  if (!m) return `\\code{${DCODE[armId] ?? armId}}`;
  const variant = m[2] ? `\\,${texId(m[2].replace(/^_/, ""))}` : "";
  return `\\code{${DCODE[m[1]] ?? m[1]}}${sup}${variant}`;
}

/* ── formatting ────────────────────────────────────────────────────────────── */
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const NA = "--";
const pct1 = (x) => (isNum(x) ? (x * 100).toFixed(1) : NA);
const pct0 = (x) => (isNum(x) ? (x * 100).toFixed(0) : NA);
const pp2 = (x) => (isNum(x) ? (x >= 0 ? "+" : "") + (x * 100).toFixed(2) : NA);
const pp1 = (x) => (isNum(x) ? (x >= 0 ? "+" : "") + (x * 100).toFixed(1) : NA);
const ci2 = (ci) => (ci && isNum(ci.lo) ? `[${(ci.lo * 100).toFixed(2)}, ${(ci.hi * 100).toFixed(2)}]` : NA);
const ci1 = (ci) => (ci && isNum(ci.lo) ? `[${(ci.lo * 100).toFixed(1)}, ${(ci.hi * 100).toFixed(1)}]` : NA);
const sig2 = (x) => (isNum(x) ? x.toFixed(2) : NA);
const f3 = (x) => (isNum(x) ? x.toFixed(3) : NA);
const texId = (s) => String(s).replace(/_/g, "\\_");
const sciTex = (x) => { const [m, e] = x.toExponential(2).split("e"); return `$${m}\\times10^{${+e}}$`; };

/* ── writers ───────────────────────────────────────────────────────────────── */
const written = [];
function writeDat(name, header, rows) {
  const lines = [header.join(" "), ...rows.map((r) => r.map((v) => (v === null || v === undefined ||
    (typeof v === "number" && !Number.isFinite(v))) ? "nan" : (typeof v === "number" ? v.toFixed(4) : String(v))).join(" "))];
  writeFileSync(join(OUT, name), lines.join("\n") + "\n"); written.push(name);
}
function writeTex(name, lines) { writeFileSync(join(OUT, name), lines.join("\n") + "\n"); written.push(name); }
const DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"];
const macros = [], macroCatalog = [];
function defNumber(key, value) {
  const name = "num" + key.split(/[^A-Za-z0-9]+/).filter(Boolean)
    .map((w) => w.replace(/[0-9]/g, (d) => DIGITS[+d])).map((w) => w[0].toUpperCase() + w.slice(1)).join("");
  if (macros.some((m) => m.name === name)) throw new Error(`duplicate macro ${name}`);
  macros.push({ name, value: String(value) });
  macroCatalog.push(`\\${name} = ${value}   (${key})`);
}
function assert(cond, msg) { if (!cond) throw new Error("assertion failed: " + msg); }
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;

/* ── Stage 0 ───────────────────────────────────────────────────────────────── */
{
  const S = R.stage0.summary, m = R.stage0.manifest;
  defNumber("stage0.arms", m.sweep.arms.length);
  defNumber("stage0.seeds", m.sweep.seeds);
  defNumber("stage0.lifetimes", S.n_rows);
  const vf = S.paired.frozen.oracle_gradient, vp = S.paired[BASE];
  defNumber("stage0.oracleVsFrozen.md", pp2(vf.md)); defNumber("stage0.oracleVsFrozen.sig", sig2(vf.sig));
  defNumber("stage0.oracleVsFrozen.ci", ci2(vf.ci)); defNumber("stage0.oracleVsFrozen.n", vf.n);
  defNumber("stage0.randomVsBase.md", pp2(vp.random_norm_matched.md)); defNumber("stage0.randomVsBase.sig", sig2(vp.random_norm_matched.sig));
  defNumber("stage0.randomVsBase.ci", ci2(vp.random_norm_matched.ci));
  const vl = S.paired.hsp_first_last;
  defNumber("stage0.floorVsLegacy.md", pp2(vl.hsp_first_last_legacy_projected.md));
  defNumber("stage0.floorVsLegacy.sig", sig2(vl.hsp_first_last_legacy_projected.sig));
  defNumber("stage0.floorVsLegacy.ci", ci2(vl.hsp_first_last_legacy_projected.ci));
  defNumber("stage0.pipelineVsLegacy.md", pp2(vl[BASE].md));
  defNumber("stage0.reservedVsBase.md", pp2(vp.hsp_first_last_reserved_injection.md));
  defNumber("stage0.reservedVsBase.ci", ci2(vp.hsp_first_last_reserved_injection.ci));
  defNumber("stage0.injectionRate.base", pct1(S.arms[BASE].root_injection_rate));
  defNumber("stage0.injectionRate.reserved", pct1(S.arms.hsp_first_last_reserved_injection.root_injection_rate));
  for (const a of Object.keys(S.arms)) defNumber(`stage0.acc.${CODE[a]}`, pct1(S.arms[a].final_acc));
  assert(S.arms.frozen.align === null, "frozen align null");
  assert(Math.abs(S.arms.oracle_gradient.align - 1) < 1e-9, "oracle align 1");
  const rows = ORDER.filter((a) => S.arms[a]).map((a) => {
    const x = S.arms[a], instr = x.root_injection_rate != null;
    return `\\code{${CODE[a]}} & ${NAME[a]} & ${pct1(x.final_acc)} & ${pct1(x.aulc)} & ${isNum(x.align) ? f3(x.align) : NA} & ` +
      `${instr ? pct1(x.root_injection_rate) : NA} & ${instr ? pct1(x.clip_rate ?? 0) : NA} \\\\`;
  });
  writeTex("tab_stage0.tex", rows);
}

/* ── Stage 1 screen ────────────────────────────────────────────────────────── */
{
  const S = R.screen.summary, m = R.screen.manifest;
  defNumber("screen.arms", m.sweep.arms.length); defNumber("screen.seeds", m.sweep.seeds);
  defNumber("screen.lifetimes", S.n_rows);
  const sel = {}; for (const mm of R.screen.gate.matchAll(/^- ([a-z0-9_]+): selected (\S+) \(/gm)) sel[mm[1]] = mm[2];
  const grid = {};
  for (const [id, a] of Object.entries(S.arms)) {
    const mm = id.match(/^(.+?)__e([0-9.]+)_([a-z]+)([0-9.]+)$/);
    if (!mm) continue;
    (grid[mm[1]] ??= []).push({ id, eta: +mm[2], pkey: mm[3], pval: +mm[4], acc: a.final_acc });
  }
  const lines = [];
  for (const rid of ORDER) {
    if (!grid[rid]) continue;
    const g = grid[rid], accs = g.map((x) => x.acc);
    defNumber(`screen.spread.${CODE[rid]}`, ((Math.max(...accs) - Math.min(...accs)) * 100).toFixed(1));
    const etas = [...new Set(g.map((x) => x.eta))].sort((a, b) => a - b);
    const pvals = [...new Set(g.map((x) => x.pval))].sort((a, b) => a - b);
    const pname = { g: "$\\gamma$ mult.", tr: "$\\rho_\\theta$", tau: "$\\tau$", l: "$\\lambda$" }[g[0].pkey];
    lines.push(`\\multicolumn{${etas.length + 1}}{l}{\\code{${CODE[rid]}} ${NAME[rid]}: rows ${pname}, columns $\\eta$ multiplier ${etas.join(", ")}} \\\\`);
    for (const pv of pvals) {
      const cells = etas.map((e) => { const c = g.find((x) => x.eta === e && x.pval === pv);
        const s = pct1(c.acc); return c.id === sel[rid] ? `\\textbf{${s}}` : s; });
      lines.push(`${pv} & ${cells.join(" & ")} \\\\`);
    }
    lines.push("\\addlinespace");
  }
  writeTex("tab_grids.tex", lines);
}

/* ── Stage 1 confirm ───────────────────────────────────────────────────────── */
let confirmAcc = {};
{
  const S = R.confirm.summary, m = R.confirm.manifest;
  defNumber("confirm.seeds", m.sweep.seeds); defNumber("confirm.lifetimes", S.n_rows);
  const ck = S.arms[BASE].checkpoints.map((c) => c.n);
  const header = ["n", ...ORDER.flatMap((a) => [`acc_${CODE[a]}`, `lo_${CODE[a]}`, `hi_${CODE[a]}`])];
  const rows = ck.map((n, i) => [n, ...ORDER.flatMap((a) => { const c = S.arms[a].checkpoints[i];
    return [c.acc * 100, (c.acc + c.acc_ci.lo) * 100, (c.acc + c.acc_ci.hi) * 100]; })]);
  writeDat("fig_confirm_curves.dat", header, rows);
  const P = S.paired[BASE];
  const aligns = [];
  const trows = [];
  for (const a of ORDER) {
    const x = S.arms[a]; confirmAcc[a] = x.final_acc;
    defNumber(`confirm.acc.${CODE[a]}`, pct1(x.final_acc));
    if (a !== BASE) { defNumber(`confirm.delta.${CODE[a]}`, pp2(P[a].md)); defNumber(`confirm.sig.${CODE[a]}`, sig2(P[a].sig));
      defNumber(`confirm.ci.${CODE[a]}`, ci2(P[a].ci)); }
    if (isNum(x.align) && a !== "oracle_gradient") aligns.push(x.align);
    const instr = x.root_injection_rate != null;
    trows.push(`\\code{${CODE[a]}} & ${NAME[a]} & ${pct1(x.final_acc)} & ${pct1(x.aulc)} & ` +
      (a === BASE ? "baseline & & & " : `${pp2(P[a].md)} & ${sig2(P[a].sig)} & ${ci2(P[a].ci)} & ${P[a].ci.lo > 0 ? "yes" : "no"} `) +
      `& ${isNum(x.align) ? f3(x.align) : NA} & ${instr ? pct1(x.clip_rate ?? 0) : NA} \\\\`);
  }
  writeTex("tab_confirm.tex", trows);
  defNumber("confirm.align.min", f3(Math.min(...aligns))); defNumber("confirm.align.max", f3(Math.max(...aligns)));
  defNumber("confirm.clip.C8", pct1(S.arms.hsp_late_minus_early.clip_rate));
  defNumber("confirm.wmass.C8", S.arms.hsp_late_minus_early.w_mass.toFixed(0));
  defNumber("confirm.wmass.C6p", S.arms[BASE].w_mass.toFixed(1));
  defNumber("confirm.loss50.C8", S.arms.hsp_late_minus_early.checkpoints.at(-1).loss.toFixed(1));
  defNumber("confirm.loss50.C6p", S.arms[BASE].checkpoints.at(-1).loss.toFixed(2));
  assert(P.hsp_late_only.md === 0 && P.hsp_late_only.sdd === 0, "C7 identical to baseline in Mode I");
  const drows = [], arows = [];
  for (const a of ORDER) { const x = S.arms[a], instr = x.root_injection_rate != null;
    drows.push(`\\code{${CODE[a]}} & ${FAMILY[a]} & ${instr ? pct1(x.root_injection_rate) : NA} & ${instr ? pct1(x.clip_rate ?? 0) : NA} & ` +
      `${isNum(x.sign_agree) ? f3(x.sign_agree) : NA} & ${x.w_mass.toFixed(1)} \\\\`);
    if (isNum(x.align)) arows.push([x.align, x.final_acc * 100, CODE[a]]); }
  writeTex("tab_diag.tex", drows);
  writeDat("fig_align.dat", ["align", "acc", "label"], arows);
}

/* ── Mode II ───────────────────────────────────────────────────────────────── */
let mode2Acc = {};
{
  const S = R.mode2.summary.mode2, m = R.mode2.manifest;
  defNumber("mode2.seeds", m.sweep.seeds); defNumber("mode2.gens", m.sweep.generations);
  defNumber("mode2.runsPerArm", S.arms[BASE].n_runs); defNumber("mode2.pop", m.sweep.evo.pop);
  const gens = S.arms[BASE].trajectory.map((t) => t.gen);
  writeDat("fig_mode2_traj.dat", ["gen", ...ORDER.map((a) => `err_${CODE[a]}`)],
    gens.map((g, i) => [g, ...ORDER.map((a) => S.arms[a].trajectory[i].err * 100)]));
  const P = S.paired[BASE], PL = S.paired.hsp_first_last;
  const ranked = ORDER.slice().sort((a, b) => S.arms[b].final_acc - S.arms[a].final_acc);
  const frows = [], trows = [];
  ranked.forEach((a, i) => {
    const x = S.arms[a]; mode2Acc[a] = x.final_acc;
    defNumber(`mode2.acc.${CODE[a]}`, pct1(x.final_acc)); defNumber(`mode2.dens.${CODE[a]}`, pct0(x.mean_final_density));
    const p = P[a];
    if (p) { defNumber(`mode2.delta.${CODE[a]}`, pp2(p.md)); defNumber(`mode2.sig.${CODE[a]}`, sig2(p.sig)); defNumber(`mode2.ci.${CODE[a]}`, ci2(p.ci)); }
    frows.push([ranked.length - i, x.final_acc * 100, p ? p.md * 100 : 0, p ? p.ci.lo * 100 : 0, p ? p.ci.hi * 100 : 0,
      x.mean_final_density * 100, p && p.ci.lo > 0 ? 1 : 0, CODE[a]]);
    trows.push(`\\code{${CODE[a]}} & ${NAME[a]} & ${pct1(x.final_acc)} & ` +
      (p ? `${pp2(p.md)} & ${sig2(p.sig)} & ${ci2(p.ci)} & ${p.ci.lo > 0 ? "yes" : "no"}` : "baseline & & &") +
      ` & ${pct0(x.mean_final_density)} \\\\`);
  });
  writeDat("fig_mode2_final.dat", ["idx", "acc", "delta", "lo", "hi", "dens", "sig", "label"], frows);
  writeTex("tab_mode2.tex", trows);
  defNumber("mode2.legacyVsOracle.md", pp2(PL.oracle_gradient.md)); defNumber("mode2.legacyVsOracle.ci", ci1(PL.oracle_gradient.ci));
  defNumber("mode2.density.min", pct0(Math.min(...ORDER.map((a) => S.arms[a].mean_final_density))));
  defNumber("mode2.density.max", pct0(Math.max(...ORDER.map((a) => S.arms[a].mean_final_density))));
  const decomp = ["frozen", "random_norm_matched", "hsp_first_last", "hsp_first_last_legacy_projected", BASE,
    "hsp_first_last_reserved_injection", "oracle_gradient"];
  writeDat("fig_decomposition.dat", ["arm", "modeI", "modeII"], decomp.map((a) => [CODE[a], confirmAcc[a] * 100, S.arms[a].final_acc * 100]));
}

/* ── Dale's law (spec §59) ─────────────────────────────────────────────────── */
{
  const S = R.daleMode2.summary.mode2, m = R.daleMode2.manifest;
  const A = S.arms;
  defNumber("dale.seeds", m.sweep.seeds); defNumber("dale.gens", m.sweep.generations);
  defNumber("dale.runsPerArm", A["frozen__dale"].n_runs);
  defNumber("dale.rows", R.daleMode2.summary.n_rows);
  defNumber("dale.armCount", m.sweep.arms.length);

  /* The published free-sign cells are re-run inside this manifest with arm objects byte
   * identical to stage1_mode2's, so they must come back unchanged. That is what makes the
   * Dale run a provenance check on the wiring rather than an unrelated experiment. */
  assert(Math.abs(A.hsp_first_last.final_acc - mode2Acc.hsp_first_last) < 1e-12,
    "C6 reproduces the published Mode II cell inside the Dale run");
  assert(Math.abs(A.hsp_first_last_legacy_projected.final_acc
    - mode2Acc.hsp_first_last_legacy_projected) < 1e-12,
    "C6f reproduces the published Mode II cell inside the Dale run");

  /* the 2x2: genome constraint x within-lifetime constraint, at fixed eta/gamma */
  const C = { GzWs: A.hsp_first_last.final_acc, GzWp: A.hsp_first_last_legacy_projected.final_acc,
    GdWs: A.hsp_first_last__dale.final_acc, GdWp: A.hsp_first_last_legacy_projected__dale.final_acc };
  for (const [k, v] of Object.entries(C)) defNumber(`dale.cell.${k}`, pct1(v));
  defNumber("dale.costSigned", pp2(C.GdWs - C.GzWs));
  defNumber("dale.costFloored", pp2(C.GdWp - C.GzWp));
  defNumber("dale.flipFree", pp2(C.GzWs - C.GzWp));
  defNumber("dale.flipDale", pp2(C.GdWs - C.GdWp));
  defNumber("dale.interaction", pp2((C.GdWs - C.GdWp) - (C.GzWs - C.GzWp)));
  const pDaleSigned = S.paired.hsp_first_last?.hsp_first_last__dale;
  if (pDaleSigned) defNumber("dale.costSignedCi", ci2(pDaleSigned.ci));
  /* only the Dale arm is a declared baseline in this run, so the floored contrast is read
   * in the reverse direction and negated: the pairing is the same, the sign is not. */
  const rev = S.paired.hsp_first_last_legacy_projected__dale?.hsp_first_last_legacy_projected;
  if (rev) defNumber("dale.costFlooredCi", ci2({ lo: -rev.ci.hi, hi: -rev.ci.lo }));

  /* league table, ranked and paired against the config-free frozen anchor: the pipeline
   * baseline runs at whatever the Mode I screen selected, and that choice is not neutral */
  const FRZ = "frozen__dale", PF = S.paired[FRZ] ?? {};
  const ids = Object.keys(A).sort((a, b) => A[b].final_acc - A[a].final_acc);
  const trows = [], frows = [];
  ids.forEach((id, i) => {
    const x = A[id], p = PF[id], d = x.dale ?? {};
    const key = (DCODE[id.replace(/__dale.*$/, "")] ?? id) +
      (/__dale/.test(id) ? "D" + (/__dale_(\w+)$/.exec(id)?.[1] ?? "") : "F");
    defNumber(`dale.acc.${key}`, pct1(x.final_acc));
    if (p) { defNumber(`dale.vsfrozen.${key}`, pp2(p.md)); defNumber(`dale.ci.${key}`, ci2(p.ci)); }
    defNumber(`dale.teacher.${key}`, pct0(d.fb_present_frac));
    trows.push(`${daleCode(id)} & ${DNAME[id.replace(/__dale.*$/, "")] ?? id} & ${d.enabled ? "yes" : "no"} & ` +
      `${pct1(x.final_acc)} & ` + (p ? `${pp2(p.md)} & ${ci2(p.ci)} & ${p.ci.lo > 0 ? "yes" : "no"}` : "anchor & & ") +
      ` & ${pct0(d.fb_present_frac)} & ` +
      `${d.inhibitory_root_frac != null ? pct0(d.inhibitory_root_frac) : NA} \\\\`);
    frows.push([ids.length - i, x.final_acc * 100, p ? p.md * 100 : 0, p ? p.ci.lo * 100 : 0,
      p ? p.ci.hi * 100 : 0, (d.fb_present_frac ?? 0) * 100, p && p.ci.lo > 0 ? 1 : 0, daleCode(id)]);
  });
  writeTex("tab_dale.tex", trows);
  writeDat("fig_dale_final.dat", ["idx", "acc", "delta", "lo", "hi", "teacher", "sig", "label"], frows);

  /* champion-error trajectories for the arms the narrative names */
  /* five arms, not thirteen: per-generation champion error is a single fresh-task measure
   * and the panel is unreadable past a handful of series */
  const TRAJ = ["hsp_first_last", "hsp_first_last__dale", "hsp_first_last_effective__dale",
    BASE + "__dale", "frozen__dale"];
  const gens = A[FRZ].trajectory.map((t) => t.gen);
  writeDat("fig_dale_traj.dat", ["gen", ...TRAJ.map((a, i) => `e${i}`)],
    gens.map((g, i) => [g, ...TRAJ.map((a) => A[a].trajectory[i].err * 100)]));
  writeTex("fig_dale_traj_labels.tex",
    [`\\newcommand{\\daleTrajLabels}{${TRAJ.map(daleCode).join(",")}}`,
      `\\newcommand{\\daleTrajCount}{${TRAJ.length}}`]);

  /* the teaching-synapse contrast the narrative leans on */
  defNumber("dale.teacherBase", pct0(A[BASE + "__dale"].dale.fb_present_frac));
  defNumber("dale.teacherEff", pct0(A.hsp_first_last_effective__dale.dale.fb_present_frac));
  defNumber("dale.teacherEffGated", pct0(A.hsp_error_gated_effective__dale.dale.fb_present_frac));
  const inhShare = (id) => { const d = A[id].dale; return d.fb_present_frac > 0
    ? d.inhibitory_fb_frac / d.fb_present_frac : null; };
  defNumber("dale.teacherInhEff", pct0(inhShare("hsp_first_last_effective__dale")));
  defNumber("dale.teacherInhEffGated", pct0(inhShare("hsp_error_gated_effective__dale")));
  defNumber("dale.teacherFreeLegacy", pct0(A.hsp_first_last.dale.fb_present_frac));
  defNumber("dale.teacherInhFreeLegacy", pct0(inhShare("hsp_first_last")));
  defNumber("dale.rootInhEff", pct0(A.hsp_first_last_effective__dale.dale.inhibitory_root_frac));
  defNumber("dale.rootInhEffGated", pct0(A.hsp_error_gated_effective__dale.dale.inhibitory_root_frac));
}

/* ── Dale: the weight-space control (P2) ───────────────────────────────────── */
{
  const S = R.daleP2.summary.mode2, A = S.arms;
  defNumber("daleP.rows", R.daleP2.summary.n_rows);
  /* the free-sign arms here use the published tuned configs, so they must reproduce them */
  assert(Math.abs(A[BASE].final_acc - mode2Acc[BASE]) < 1e-12, "C6p reproduces inside the P2 run");
  assert(Math.abs(A.hsp_error_gated.final_acc - mode2Acc.hsp_error_gated) < 1e-12,
    "C10 reproduces inside the P2 run");
  const FAM = [[BASE, "hsp_first_last_effective", "CSix"], ["hsp_error_gated", "hsp_error_gated_effective", "CTen"]];
  const rows = [];
  for (const [mag, eff, tag] of FAM) {
    const free = S.paired[mag]?.[eff], dale = S.paired[mag + "__dale"]?.[eff + "__dale"];
    defNumber(`daleP.free.${tag}`, pp2(free.md)); defNumber(`daleP.freeCi.${tag}`, ci2(free.ci));
    defNumber(`daleP.dale.${tag}`, pp2(dale.md)); defNumber(`daleP.daleCi.${tag}`, ci2(dale.ci));
    defNumber(`daleP.inter.${tag}`, pp2(dale.md - free.md));
    for (const [lbl, suf] of [["free", ""], ["dale", "__dale"]]) {
      defNumber(`daleP.acc.${tag}.${lbl}.mag`, pct1(A[mag + suf].final_acc));
      defNumber(`daleP.acc.${tag}.${lbl}.eff`, pct1(A[eff + suf].final_acc));
    }
    rows.push(`${DCODE[mag]} vs ${DCODE[eff]} & ${pct1(A[mag].final_acc)} & ${pct1(A[eff].final_acc)} & ` +
      `${pp2(free.md)} & ${ci2(free.ci)} & ${pct1(A[mag + "__dale"].final_acc)} & ` +
      `${pct1(A[eff + "__dale"].final_acc)} & ${pp2(dale.md)} & ${ci2(dale.ci)} & ${pp2(dale.md - free.md)} \\\\`);
  }
  writeTex("tab_dale_p2.tex", rows);
}

/* ── Dale: floor modes and the E/I ratio ───────────────────────────────────── */
{
  const F = R.daleFloor.summary.mode2, E = R.daleEI.summary.mode2;
  const rows = [];
  let worst = 0;
  for (const b of [BASE + "__dale", "hsp_error_gated__dale", "hsp_first_last_effective__dale"]) {
    const P = F.paired[b] ?? {};
    const cells = ["_sf3", "_sf2"].map((suf) => {
      const p = P[b + suf];
      if (p && p.md < worst) worst = p.md;
      return p ? `${pct1(F.arms[b + suf].final_acc)} (${pp2(p.md)}, ${ci2(p.ci)})` : NA;
    });
    rows.push(`${daleCode(b)} & ${pct1(F.arms[b].final_acc)} & ${cells[0]} & ${cells[1]} \\\\`);
  }
  writeTex("tab_dale_floor.tex", rows);
  defNumber("daleFloor.worst", pp2(worst));
  const softIds = Object.keys(F.arms).filter((i) => /_sf[23]$/.test(i));
  const hardIds = Object.keys(F.arms).filter((i) => !/_sf[23]$/.test(i));
  defNumber("daleFloor.teacherHard", pct0(mean(hardIds.map((i) => F.arms[i].dale.fb_present_frac))));
  defNumber("daleFloor.teacherSoft", pct0(mean(softIds.map((i) => F.arms[i].dale.fb_present_frac))));
  defNumber("daleFloor.best", pp2(Math.max(...softIds.map((i) => {
    const b = i.replace(/_sf[23]$/, ""); return (F.paired[b]?.[i]?.md) ?? 0; }))));

  /* the E/I ratio, which the design turns out not to be able to hold */
  const e80 = Object.keys(E.arms).filter((i) => i.endsWith("_e80"));
  defNumber("daleEI.init", pct0(0.8));
  defNumber("daleEI.evolvedMin", pct0(Math.min(...e80.map((i) => E.arms[i].dale.exc_frac_neurons))));
  defNumber("daleEI.evolvedMax", pct0(Math.max(...e80.map((i) => E.arms[i].dale.exc_frac_neurons))));
  defNumber("daleEI.frozen", pct0(E.arms.frozen__dale_e80.dale.exc_frac_neurons));
  defNumber("daleEI.deltaLegacy", pp2(E.arms.hsp_first_last__dale_e80.final_acc
    - E.arms.hsp_first_last__dale.final_acc));
  defNumber("daleEI.deltaEff", pp2(E.arms.hsp_first_last_effective__dale_e80.final_acc
    - E.arms.hsp_first_last_effective__dale.final_acc));
  const rowsEI = e80.map((i) => { const b = i.replace(/_e80$/, "");
    return `${daleCode(b)} & ${pct1(E.arms[b].final_acc)} & ${pct1(E.arms[i].final_acc)} & ` +
      `${pp2(E.arms[i].final_acc - E.arms[b].final_acc)} & ${pct0(E.arms[b].dale.exc_frac_neurons)} & ` +
      `${pct0(E.arms[i].dale.exc_frac_neurons)} \\\\`; });
  writeTex("tab_dale_ei.tex", rowsEI);
}

/* ── Dale: Mode I confirmation ─────────────────────────────────────────────── */
{
  const S = R.daleConfirm.summary, m = R.daleConfirm.manifest;
  defNumber("daleModeI.seeds", m.sweep.seeds);
  defNumber("daleModeI.lifetimes", S.n_rows);
  defNumber("daleModeI.screenArms", R.daleScreen.manifest.sweep.arms.length);
  defNumber("daleModeI.screenLifetimes", R.daleScreen.summary.n_rows);
  const P = S.paired[BASE] ?? {};
  const CONTROLS = new Set(["frozen", "oracle_gradient", "hsp_first_last",
    "hsp_first_last_legacy_projected", "hsp_first_last_reserved_injection", BASE]);
  const cand = Object.entries(P).filter(([id]) => !CONTROLS.has(id))
    .sort(([, a], [, b]) => b.md - a.md);
  defNumber("daleModeI.bestArm", DCODE[cand[0][0]] ?? cand[0][0]);
  defNumber("daleModeI.bestDelta", pp2(cand[0][1].md));
  defNumber("daleModeI.bestCi", ci2(cand[0][1].ci));
  defNumber("daleModeI.clearing", cand.filter(([, p]) => p.ci.lo > 0).length);
  defNumber("daleModeI.oracle", pct1(S.arms.oracle_gradient.final_acc));
  defNumber("daleModeI.frozen", pct1(S.arms.frozen.final_acc));
}

/* ── dev arms + composites (verified paired literals) ──────────────────────── */
const VERIFIED = {
  // computed at the confirm / stage1_mode2 stream contexts; see commits 7f73a8a, 4b54eb5, fede90a
  devMode1: { late_D2D3: { md: 0.0050, sig: 1.08, ci: "[-0.40, 1.46]" }, late_fulldev: { md: 0.0128, sig: 1.43, ci: "[-0.43, 3.09]" } },
  devMode2: { late_D2D3: { md: -0.0071, ci: "[-4.4, 2.9]" }, late_fulldev: { md: -0.0260, ci: "[-5.7, 0.5]" } },
  composites: { candidateA: { acc: 0.637, vsBase: "+3.41", vsBaseCi: "[0.6, 6.6]", vsPlain: "+1.32", vsPlainCi: "[-1.4, 4.3]", plain: "hsp_late_only" },
    candidateB: { acc: 0.573, vsBase: "-2.99", vsBaseCi: "[-6.3, 0.2]", vsPlain: "+0.54", vsPlainCi: "[-2.0, 3.0]", plain: "eligibility_three_factor" } },
};
{
  const D1 = R.devarms1.summary.arms, D2 = R.devarms2.summary.mode2.arms, C = R.composites.summary.mode2.arms;
  const plainI = confirmAcc.hsp_late_only, plainII = mode2Acc.hsp_late_only;
  for (const a of ["late_D2D3", "late_fulldev"]) {
    assert(Math.abs((D1[a].final_acc - plainI) - VERIFIED.devMode1[a].md) < 1e-3, `devarms Mode I ${a} consistent`);
    assert(Math.abs((D2[a].final_acc - plainII) - VERIFIED.devMode2[a].md) < 1e-3, `devarms Mode II ${a} consistent`);
    defNumber(`dev.modeI.acc.${a}`, pct1(D1[a].final_acc)); defNumber(`dev.modeI.delta.${a}`, pp2(VERIFIED.devMode1[a].md));
    defNumber(`dev.modeI.ci.${a}`, VERIFIED.devMode1[a].ci); defNumber(`dev.modeI.sig.${a}`, VERIFIED.devMode1[a].sig);
    defNumber(`dev.modeII.acc.${a}`, pct1(D2[a].final_acc)); defNumber(`dev.modeII.delta.${a}`, pp2(VERIFIED.devMode2[a].md));
    defNumber(`dev.modeII.ci.${a}`, VERIFIED.devMode2[a].ci); defNumber(`dev.modeII.dens.${a}`, pct0(D2[a].mean_final_density));
  }
  for (const c of ["candidateA", "candidateB"]) {
    assert(Math.abs(C[c].final_acc - VERIFIED.composites[c].acc) < 1e-3, `composite ${c} acc consistent`);
    const v = VERIFIED.composites[c];
    defNumber(`comp.acc.${c}`, pct1(C[c].final_acc)); defNumber(`comp.vsBase.${c}`, v.vsBase); defNumber(`comp.vsBaseCi.${c}`, v.vsBaseCi);
    defNumber(`comp.vsPlain.${c}`, v.vsPlain); defNumber(`comp.vsPlainCi.${c}`, v.vsPlainCi); defNumber(`comp.dens.${c}`, pct0(C[c].mean_final_density));
  }
  defNumber("dev.modeI.eventsPerLifetime", "20.5");
}

/* ── transfer ──────────────────────────────────────────────────────────────── */
{
  const T = R.transfer.summary.transfer;
  const order = ORDER.filter((a) => T.sources.includes(a));
  const rows = [];
  order.forEach((s, y) => order.forEach((t, x) => rows.push([x, y, T.matrix[s][t].acc * 100])));
  writeDat("fig_transfer.dat", ["x", "y", "acc"], rows);
  writeTex("fig_transfer_labels.tex", [`\\newcommand{\\transferLabels}{${order.map((a) => CODE[a]).join(",")}}`,
    `\\newcommand{\\transferCount}{${order.length}}`]);
  const sp = T.specialization;
  const spec = order.slice().sort((a, b) => sp[b].selfAdvantage - sp[a].selfAdvantage);
  writeTex("tab_transfer_spec.tex", spec.map((s) => `\\code{${CODE[s]}} & ${pct1(sp[s].self)} & ${pct1(sp[s].bestOther)} & \\code{${CODE[sp[s].bestOtherArm]}} & ${pp1(sp[s].selfAdvantage)} \\\\`));
  writeTex("tab_transfer_full.tex", order.map((s) => `\\code{${CODE[s]}} & ` + order.map((t) => pct1(T.matrix[s][t].acc)).join(" & ") + " \\\\"));
  writeTex("tab_transfer_head.tex", [order.map((t) => `\\rotatebox{90}{\\code{${CODE[t]}}}`).join(" & ")]);
  defNumber("transfer.n", T.matrix[order[0]][order[0]].n); defNumber("transfer.rows", R.transfer.summary.n_rows);
  for (const s of ["hsp_first_last", "oracle_gradient", "hsp_error_gated", "frozen"]) {
    defNumber(`transfer.self.${CODE[s]}`, pct1(sp[s].self)); defNumber(`transfer.bestOther.${CODE[s]}`, pct1(sp[s].bestOther));
    defNumber(`transfer.bestOtherArm.${CODE[s]}`, CODE[sp[s].bestOtherArm]); defNumber(`transfer.adv.${CODE[s]}`, pp1(sp[s].selfAdvantage));
  }
  defNumber("transfer.oracleUnderLegacy", pct1(T.matrix.oracle_gradient.hsp_first_last.acc));
  defNumber("transfer.frozenUnderLegacy", pct1(T.matrix.frozen.hsp_first_last.acc));
  defNumber("transfer.legacyUnderOracle", pct1(T.matrix.hsp_first_last.oracle_gradient.acc));
  defNumber("transfer.legacyUnderFloor", pct1(T.matrix.hsp_first_last[BASE].acc));
  defNumber("transfer.gatedUnderLegacy", pct1(T.matrix.hsp_error_gated.hsp_first_last.acc));
  defNumber("transfer.gatedUnderOracle", pct1(T.matrix.hsp_error_gated.oracle_gradient.acc));
  defNumber("transfer.gatedUnderFrozen", pct1(T.matrix.hsp_error_gated.frozen.acc));
  defNumber("transfer.gatedUnderHebbian", pct1(T.matrix.hsp_error_gated.hebbian.acc));
}

/* ── factorial ─────────────────────────────────────────────────────────────── */
{
  const F = R.factorial.factorial, m = R.factorial.manifest;
  defNumber("factorial.arms", m.sweep.arms.length); defNumber("factorial.seeds", m.sweep.seeds);
  defNumber("factorial.runs", m.sweep.arms.length * m.sweep.seeds);
  const FACT = F.factors, FLABEL = { competition: "D2 competition", budget: "D3 budget", structural: "D4+D5 structural", critical: "D7 critical period" };
  const rules = ["hsp_error_gated", "hsp_late_only", "hsp_late_minus_early"];
  const frows = [], trows = [], irows = [];
  const decode = (bits) => { const on = [...bits].map((b, i) => (b === "1" ? FLABEL[FACT[i]].split(" ")[0] : null)).filter(Boolean); return on.length ? on.join("+") : "all off"; };
  rules.forEach((rid, ri) => {
    const r = F.rules[rid];
    defNumber(`fact.base.${CODE[rid]}`, pct1(r.base_acc));
    let y = 1;
    for (const f of FACT) { const e = r.effects.main[f];
      defNumber(`fact.main.${CODE[rid]}.${f}`, pp2(e.effect)); defNumber(`fact.mainCi.${CODE[rid]}.${f}`, ci2(e.ci));
      frows.push([ri, y++, e.effect * 100, e.ci.lo * 100, e.ci.hi * 100, e.ci.lo > 0 || e.ci.hi < 0 ? 1 : 0, FLABEL[f].split(" ")[0]]); }
    const sigInts = Object.entries(r.effects.interactions).filter(([, e]) => e.ci.lo > 0 || e.ci.hi < 0);
    for (const [k, e] of sigInts) { frows.push([ri, y++, e.effect * 100, e.ci.lo * 100, e.ci.hi * 100, 1, k.replace("x", "$\\times$")]);
      defNumber(`fact.int.${CODE[rid]}.${k}`, pp2(e.effect)); defNumber(`fact.intCi.${CODE[rid]}.${k}`, ci2(e.ci)); }
    for (const [k, e] of Object.entries(r.effects.interactions)) irows.push(`\\code{${CODE[rid]}} & ${k.replace("x", " $\\times$ ")} & ${pp2(e.effect)} & ${ci2(e.ci)} \\\\`);
    const best = Object.entries(r.cells).sort(([, a], [, b]) => b.md - a.md)[0];
    defNumber(`fact.bestCell.${CODE[rid]}`, decode(best[0])); defNumber(`fact.bestCellDelta.${CODE[rid]}`, pp2(best[1].md)); defNumber(`fact.bestCellCi.${CODE[rid]}`, ci2(best[1].ci));
    assert(r.cells["0001"].md === 0 && r.cells["0001"].sdd === 0, `${rid} D7-only cell identical to all-off`);
    trows.push(`\\code{${CODE[rid]}} & ${pct1(r.base_acc)} & ` + FACT.map((f) => `${pp2(r.effects.main[f].effect)} ${ci2(r.effects.main[f].ci)}`).join(" & ") +
      ` & ${sigInts.length ? sigInts.map(([k, e]) => `${k.replace("x", "$\\times$")} ${pp2(e.effect)}`).join("; ") : "none"} \\\\`);
  });
  writeDat("fig_factorial.dat", ["rule", "y", "effect", "lo", "hi", "sig", "label"], frows);
  writeTex("tab_factorial.tex", trows); writeTex("tab_interactions.tex", irows);
}

/* ── §36 diagnostics ───────────────────────────────────────────────────────── */
{
  const md = R.diag36.diag;
  const series = (label) => { const mm = md.match(new RegExp(`${label}:\\s*([0-9.]+(?:\\s*->\\s*[0-9.]+)+)`)); return mm[1].split("->").map((v) => +v.trim()); };
  const st = series("stability score"), mg = series("magnitude"), wm = series("winner margin at the target");
  writeDat("fig_diag36.dat", ["k", "stability", "magnitude", "margin"], st.map((_, i) => [st.length - i, st[i], mg[i], wm[i]]));
  defNumber("diag.lifetimes", md.match(/(\d+) lifetimes/)[1]); defNumber("diag.prunes", md.match(/prune events: (\d+)/)[1]);
  defNumber("diag.takeovers", md.match(/takeover events: (\d+)/)[1]); defNumber("diag.branch", md.match(/(\d+)% of senders/)[1]);
  defNumber("diag.conservation", sciTex(+md.match(/max \|sum\(recipients\) - R\| = ([0-9.e-]+)/)[1]));
  defNumber("diag.score.first", st[0].toFixed(3)); defNumber("diag.score.last", st.at(-1).toFixed(3));
  defNumber("diag.score.min", Math.min(...st).toFixed(3));
  defNumber("diag.mag.first", mg[0].toFixed(3)); defNumber("diag.mag.last", mg.at(-1).toFixed(3)); defNumber("diag.mag.max", Math.max(...mg).toFixed(3));
}

/* ── robustness ────────────────────────────────────────────────────────────── */
{
  const rows = R.mode2.robustness.results;
  const arms = ["hsp_error_gated", "hsp_first_last", BASE, "oracle_gradient"], levels = [0.05, 0.1, 0.2];
  const agg = {};
  for (const r of rows) { const k = `${r.arm_id}|${r.level}|${r.variant}`; (agg[k] ??= { d: [], ref: [] }); agg[k].d.push(r.delta); agg[k].ref.push(r.ref_acc); }
  const g = (a, l, v) => agg[`${a}|${l}|${v}`];
  writeDat("fig_robustness.dat", ["level", ...arms.flatMap((a) => [`${CODE[a]}_rand`, `${CODE[a]}_targ`])],
    levels.map((l) => [l * 100, ...arms.flatMap((a) => [mean(g(a, l, "random").d) * 100, mean(g(a, l, "targeted").d) * 100])]));
  const trows = [];
  for (const a of arms) { for (const l of levels) {
    trows.push(`\\code{${CODE[a]}} & ${l * 100}\\% & ${pp1(mean(g(a, l, "random").d))} & ${pp1(mean(g(a, l, "targeted").d))} & ${pct1(mean(g(a, l, "random").ref))} \\\\`);
    defNumber(`rob.rand.${CODE[a]}.${l * 100}`, pp1(mean(g(a, l, "random").d))); defNumber(`rob.targ.${CODE[a]}.${l * 100}`, pp1(mean(g(a, l, "targeted").d))); }
    defNumber(`rob.ref.${CODE[a]}`, pct1(mean(g(a, 0.05, "random").ref))); }
  writeTex("tab_robustness.tex", trows);
  defNumber("rob.champions", new Set(rows.map((r) => `${r.arm_id}/${r.evo_seed}`)).size);
}

/* ── registries + provenance + design sizes ────────────────────────────────── */
{
  const cfg = Object.fromEntries(R.confirm.manifest.sweep.arms.map((a) => [a.rule.id, a.rule]));
  const STATUS = { frozen: "control", oracle_gradient: "control", hebbian: "canonical", oja: "canonical", bcm: "canonical",
    stdp_pair: "canonical", eligibility_three_factor: "proposed", random_norm_matched: "control", hsp_first_last: "source",
    hsp_first_last_legacy_projected: "source variant", hsp_first_last_projected: "source variant",
    hsp_first_last_reserved_injection: "control", hsp_late_only: "proposed", hsp_late_minus_early: "proposed", hsp_error_gated: "proposed" };
  const extra = (r) => Object.entries(r).filter(([k]) => !["id", "eta", "gamma"].includes(k)).map(([k, v]) => `${texId(k)}=${v}`).join(", ") || NA;
  writeTex("tab_rules.tex", ORDER.map((a) => `\\code{${CODE[a]}} & \\texttt{${texId(a)}} & ${NAME[a]} & ${STATUS[a]} & ${cfg[a].eta} & ${cfg[a].gamma} & ${extra(cfg[a])} \\\\`));
  /* the Dale rules get their own table: their configs come from the Dale screen, and mixing
   * them into tab_rules would silently change a published table */
  const dcfg = Object.fromEntries(R.daleConfirm.manifest.sweep.arms.map((a) => [a.rule.id, a.rule]));
  const DSTATUS = { hsp_first_last_effective: "source variant", hsp_error_gated_effective: "proposed",
    hsp_dale_typed: "proposed", inhibitory_homeostatic: "canonical" };
  writeTex("tab_dale_rules.tex", DALE_RULES.map(([a]) =>
    `\\code{${DCODE[a]}} & \\texttt{${texId(a)}} & ${DNAME[a]} & ${DSTATUS[a]} & ${dcfg[a].eta} & ` +
    `${dcfg[a].gamma} & ${extra(dcfg[a])} \\\\`));
  const kinds = [["stage0", "Stage 0 sanity", "Mode I"], ["screen", "Stage 1 screen", "Mode I"], ["confirm", "Stage 1 confirm", "Mode I"],
    ["mode2", "Stage 1 co-evolution", "Mode II"], ["devarms1", "Developmental arms", "Mode I"], ["devarms2", "Developmental arms", "Mode II"],
    ["transfer", "Cross-rule transfer", "Mode III"], ["factorial", "Stage 2 factorial", "Mode II"], ["composites", "Composites", "Mode II"],
    ["diag36", "Developmental diagnostics", "Mode I"],
    ["daleSanity", "Dale enforcement gate", "Mode I"], ["daleScreen", "Dale tuning screen", "Mode I"],
    ["daleConfirm", "Dale confirmation", "Mode I"], ["daleMode2", "Dale co-evolution", "Mode II"],
    ["daleP2", "Dale weight-space control", "Mode II"], ["daleEI", "Dale E/I ratio", "Mode II"],
    ["daleFloor", "Dale floor modes", "Mode II"]];
  const verdict = (k) => { const g = R[k].gate; if (!g) return NA; const mm = g.match(/Verdict: \*\*(\w+)\*\*/); return mm ? mm[1] : "report"; };
  writeTex("tab_provenance.tex", kinds.map(([k, label, mode]) => { const r = R[k];
    const rows = r.summary ? r.summary.n_rows : (r.diag ? "24 lifetimes" : NA);
    return `${label} & ${mode} & \\texttt{${texId(r.id)}} & \\texttt{${r.meta.git.slice(0, 9)}${r.meta.gitDirty ? "*" : ""}} & ${rows} & ${verdict(k)} \\\\`; }));
  const total = ["stage0", "screen", "confirm", "devarms1"].reduce((s, k) => s + R[k].summary.n_rows, 0);
  defNumber("design.modeI.lifetimes", total);
}

/* ── optional recomputation of the verified literals from raw shards ───────── */
if (RECOMPUTE) {
  const { loadLifetimes, loadShardsBySuffix } = await import("../analysis/aggregate.mjs");
  const { pairedDelta, bootstrapCI } = await import("../analysis/stats.mjs");
  const key = (r) => `${r.mask_idx}/${r.seed_idx}/${r.task_idx}`;
  const dev = await loadLifetimes(R.devarms1.dir), conf = await loadLifetimes(R.confirm.dir);
  const base = new Map(conf.filter((r) => r.arm_id === "hsp_late_only").map((r) => [key(r), r]));
  for (const a of ["late_D2D3", "late_fulldev"]) {
    const A = [], B = [];
    for (const r of dev) if (r.arm_id === a && base.has(key(r))) { A.push(1 - r.final_err); B.push(1 - base.get(key(r)).final_err); }
    const pd = pairedDelta(A, B);
    assert(Math.abs(pd.md - VERIFIED.devMode1[a].md) < 1e-4, `recomputed Mode I ${a} md ${pd.md}`);
    assert(Math.abs(pd.sig - VERIFIED.devMode1[a].sig) < 0.01, `recomputed Mode I ${a} sig`);
  }
  const score = (rows, arm) => { const by = new Map(); for (const r of rows) if (r.arm_id === arm && r.gen >= 150) { const k = `${r.evo_seed}/${r.family}`; (by.get(k) ?? by.set(k, []).get(k)).push(r.champ_err); }
    return new Map([...by].map(([k, v]) => [k, 1 - mean(v)])); };
  const m2 = await loadShardsBySuffix(R.mode2.dir, ".generations.jsonl.gz");
  const d2 = await loadShardsBySuffix(R.devarms2.dir, ".generations.jsonl.gz");
  const c2 = await loadShardsBySuffix(R.composites.dir, ".generations.jsonl.gz");
  const plain = score(m2, "hsp_late_only"), baseS = score(m2, BASE), elig = score(m2, "eligibility_three_factor");
  const pair = (a, ref) => { const A = [], B = []; for (const [k, v] of a) if (ref.has(k)) { A.push(v); B.push(ref.get(k)); } return { pd: pairedDelta(A, B), ci: bootstrapCI(A.map((v, i) => v - B[i]), { seed: 20260825 }) }; };
  for (const a of ["late_D2D3", "late_fulldev"]) assert(Math.abs(pair(score(d2, a), plain).pd.md - VERIFIED.devMode2[a].md) < 1e-4, `recomputed Mode II ${a}`);
  assert(Math.abs(pair(score(c2, "candidateA"), baseS).pd.md * 100 - 3.41) < 0.01, "recomputed candidateA vs base");
  assert(Math.abs(pair(score(c2, "candidateA"), plain).pd.md * 100 - 1.32) < 0.01, "recomputed candidateA vs plain");
  assert(Math.abs(pair(score(c2, "candidateB"), baseS).pd.md * 100 + 2.99) < 0.01, "recomputed candidateB vs base");
  { const pb = pair(score(c2, "candidateB"), elig);
    assert(Math.abs(pb.pd.md * 100 - 0.54) < 0.01, "recomputed candidateB vs plain");
    assert(Math.abs(pb.ci.lo * 100 + 2.0) < 0.1 && Math.abs(pb.ci.hi * 100 - 3.0) < 0.1, `recomputed candidateB vs plain CI ${pb.ci.lo} ${pb.ci.hi}`); }
  console.log("recompute-paired: all verified literals reproduced from raw shards");
}

writeTex("numbers.tex", macros.map((m) => `\\newcommand{\\${m.name}}{${m.value}}`));
writeFileSync(join(OUT, "MACROS.md"), macroCatalog.join("\n") + "\n");
console.log(`wrote ${written.length} files + numbers.tex (${macros.length} macros) into report/generated/`);
