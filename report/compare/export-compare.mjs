/* Exports every number, table body and figure data file of the comparison brief (200 versus
 * 10,000 generations) from committed files only: the E2 run's summary.json, relearn.json,
 * horizon.json, silence.json, derived_compare.json and controls/, and the E1 summary.
 * Deterministic; zero dependencies; exits non-zero on any assertion failure.
 *   node export-compare.mjs
 *
 * The 200-generation setup is each lineage's own first 200 generations: E2 at seeds 0-7 is
 * the published E1 run bit for bit (asserted here on every shared per-seed value), and
 * seeds 8-15 extend it. Comparisons are paired by seed. Estimators:
 *   learnability  checkpoint re-measurement (32 fresh lifetimes x 256 points, draws shared
 *                 across rules); window at 200 = checkpoints 160, 180, 199; at 10k = 7500,
 *                 8600, 9999
 *   accuracy      the per-generation champion measurement (E1's estimator); gain by 200 =
 *                 gens 150-199 minus gens 1-10; gain after 200 = last quarter minus 150-199
 *   shares        E1 per-neuron and magnitude shares, and the E2 error-carrying share, as
 *                 window means per seed (150-199 against the last quarter)
 * A difference is "present" when its 95 % t interval excludes zero and it is at least 3 pp.
 * Generation g is drawn at x = g + 1 on the log axes. */
import { readFileSync, writeFileSync, readdirSync, existsSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { tCI, signFlipP, spearman, isNum } from "../../sweep/e1/agg-common.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = join(HERE, "..", "..");
const OUT = join(HERE, "generated");
mkdirSync(OUT, { recursive: true });
function findRun(name) {
  const hits = readdirSync(join(REPO, "results")).filter((d) => new RegExp(`^[0-9]{8}_${name}_[0-9a-f]{16}$`).test(d));
  if (hits.length !== 1) throw new Error(`expected exactly one run for ${name}, found ${hits.length}`);
  return join(REPO, "results", hits[0]);
}
const readJson = (p) => { if (!existsSync(p)) throw new Error(`missing ${p}`); return JSON.parse(readFileSync(p, "utf8")); };
const E2 = findRun("e2_horizon"), E1 = findRun("e1_geometry");
const S = readJson(join(E2, "summary.json")), RL = readJson(join(E2, "relearn.json")), H = readJson(join(E2, "horizon.json"));
const D = readJson(join(E2, "derived_compare.json")), MAN = readJson(join(E2, "manifest.resolved.json"));
const META = readJson(join(E2, "meta.json")), CONE = readJson(join(E2, "controls", "cone_control.json"));
const TR = readJson(join(E2, "controls", "transfer_nw60.json")), S1 = readJson(join(E1, "summary.json"));

/* ── rules, tasks, formatting ───────────────────────────────────────────────── */
const RULES = [
  ["hsp_first_last", "C6", "First-last HSP, signed $W$", "source", "$\\eta\\,\\mathrm{last}_i\\,x_j$"],
  ["hsp_late_only_signed", "C7s", "Late-only HSP, signed $W$", "ablation", "$\\eta\\,z_i x_j\\,[n_i{=}2]$"],
  ["hsp_first_last_projected", "C6p", "First-last HSP, $W\\ge0$", "baseline", "$\\eta\\,\\mathrm{last}_i\\,x_j$"],
  ["hsp_late_only", "C7", "Late-only HSP, $W\\ge0$", "proposed", "$\\eta\\,z_i x_j\\,[n_i{=}2]$"],
  ["hsp_late_minus_early", "C8", "Late-minus-early HSP", "proposed", "$\\eta\\,(z_i{-}y_i)\\,x_j\\,[n_i{=}2]$"],
  ["hsp_error_gated", "C10", "Error-gated HSP", "proposed", "$\\eta\\,g_i z_i x_j$"],
  ["oracle_gradient", "C1", "Gradient oracle, $W\\ge0$", "oracle", "$-\\eta\\,\\partial\\ell/\\partial W_{ij}$"],
  ["hebbian", "C2", "Hebbian", "classical", "$\\eta\\,y_i x_j$"],
  ["frozen", "C0", "Frozen", "control", "$0$"],
];
const ORDER = RULES.map((r) => r[0]);
const CODE = Object.fromEntries(RULES.map((r) => [r[0], r[1]]));
const TASKS = [["half", "half-plane"], ["w75", "wedge $75^\\circ$"], ["teacher", "teacher"], ["w60", "wedge $60^\\circ$"],
  ["nw60", "wedge $60^\\circ$ noisy"], ["w45", "wedge $45^\\circ$"], ["xor", "xor"]];
const TORDER = TASKS.map((t) => t[0]);
const TNAME = Object.fromEntries(TASKS);
const TPROSE = { half: "the half-plane", w75: "the $75^\\circ$ cone", teacher: "the teacher", w60: "the $60^\\circ$ cone", nw60: "the noisy $60^\\circ$ cone", w45: "the $45^\\circ$ cone", xor: "xor" };
const TSHORT = { half: "half", w75: "$75^\\circ$", teacher: "teacher", w60: "$60^\\circ$", nw60: "$60^\\circ$ n.", w45: "$45^\\circ$", xor: "xor" };
const LEARN = ["half", "w75", "teacher", "w60", "nw60"];   // tasks some rule learns by 10k
const SIGNED = ["hsp_first_last", "hsp_late_only_signed"];
const NA = "--";
const pct0 = (x) => (isNum(x) ? (x * 100).toFixed(0) : NA);
const pct1 = (x) => (isNum(x) ? (x * 100).toFixed(1) : NA);
const z1 = (v) => (Math.abs(v * 100) < 0.05 ? "0.0" : (v >= 0 ? "+" : "") + (v * 100).toFixed(1));
const pp1 = (x) => (isNum(x) ? z1(x) : NA);
const ci1 = (c) => (c && isNum(c.lo) ? `[${z1(c.lo)}, ${z1(c.hi)}]`.replace(/\[\+/g, "[").replace(/, \+/g, ", ") : NA);
const f2 = (x) => (isNum(x) ? (Math.abs(x) < 0.005 ? "0.00" : x.toFixed(2)) : NA);
const P = (v) => (isNum(v) ? v * 100 : null);
const xg = (g) => g + 1;
const mean = (a) => { const v = a.filter(isNum); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };
const DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"];
const macros = [];
function defNumber(key, value) {
  const name = "num" + key.split(/[^A-Za-z0-9]+/).filter(Boolean)
    .map((w) => w.replace(/[0-9]/g, (d) => DIGITS[+d])).map((w) => w[0].toUpperCase() + w.slice(1)).join("");
  if (macros.some((m) => m.name === name)) throw new Error(`duplicate macro ${name}`);
  macros.push({ name, value: String(value) });
}
function assert(c, m) { if (!c) throw new Error("assertion failed: " + m); }
function writeDat(name, header, rows) {
  const cell = (v) => (v === null || v === undefined || (typeof v === "number" && !Number.isFinite(v))) ? "nan"
    : (typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(5)) : String(v));
  writeFileSync(join(OUT, name), [header.join(" "), ...rows.map((r) => r.map(cell).join(" "))].join("\n") + "\n");
}
function writeTex(name, lines) { writeFileSync(join(OUT, name), lines.join("\n") + "\n"); }
const at = (a, t) => S.by_arm[a].by_task[t];
const paired = (x, y) => x.map((v, i) => (isNum(v) && isNum(y[i]) ? v - y[i] : null));
const tstat = (d) => { const v = d.filter(isNum); const c = tCI(v); return { md: c.md, lo: c.lo, hi: c.hi, n: c.n, p: v.length <= 20 ? signFlipP(v).p : null,
  present: c.lo !== null && (c.lo > 0 || c.hi < 0) && Math.abs(c.md) >= 0.03, sig: c.lo !== null && (c.lo > 0 || c.hi < 0) }; };

/* ── sanity and provenance ──────────────────────────────────────────────────── */
for (const a of ORDER) for (const t of TORDER) assert(at(a, t).n_runs === S.seeds, `${a}/${t} complete`);
assert(S.completeness.violations.length === 0 && S.provenance.code_hash, "completeness and one code hash");
assert(S.reproduction_e1.checked && S.reproduction_e1.mismatches === 0 && S.reproduction_e1.relearn.mismatches === 0, "E2 reproduces E1");
let e1Same = 0, e1Total = 0;
for (const a of ORDER) for (const t of TORDER) {
  const c1 = S1.by_arm[a]?.by_task?.[t]; if (!c1) continue;
  const c2 = at(a, t);
  for (const q of ["acc", "hf_neuron", "hf_mass", "dens", "align"]) {
    c1.seeds.forEach((s, i) => { const j = c2.seeds.indexOf(s); e1Total++;
      const x = c1.final[q].per_seed[i], y = c2.windows.at200[q].per_seed[j];
      if (x === y || (x === null && y === null)) e1Same++; });
  }
}
assert(e1Same === e1Total && e1Total > 0, `E1 last-quarter values equal E2 generations 150-199 (${e1Same}/${e1Total})`);
defNumber("eOne.identical", e1Same);
defNumber("eOne.sharedArms", ORDER.filter((a) => S1.by_arm[a]).length); defNumber("eOne.sharedTasks", TORDER.filter((t) => S1.by_arm.hsp_first_last.by_task[t]).length);
defNumber("eOne.seeds", S1.seeds);
defNumber("eOne.generations", S1.generations);
defNumber("arms", ORDER.length);
defNumber("tasks", TORDER.length);
defNumber("seeds", S.seeds);
defNumber("generations", S.generations);
defNumber("genLast", S.generations - 1);
defNumber("jobs", ORDER.length * TORDER.length * S.seeds);
defNumber("rows", S.n_rows);
defNumber("checkpoints", RL.checkpoints.length);
defNumber("draws", RL.draws);
defNumber("repro.rows", S.reproduction_e1.rows_compared);
defNumber("repro.ckpts", S.reproduction_e1.relearn.checkpoints_compared);
defNumber("gitShort", (META.git ?? "unknown").slice(0, 7));
defNumber("pop", MAN.sweep.evo.pop);
defNumber("innerSteps", MAN.simulation.inner_steps);
defNumber("neurons", MAN.simulation.neurons);
defNumber("endFrom", S.windows.end.lo);
for (const t of TORDER) { const g = S.tasks[t].geometry; defNumber(`geom.${t}.majority`, pct1(g.majority)); defNumber(`geom.${t}.line`, pct1(g.line_ceiling)); }
defNumber("cone.wOneFive.oracle", pct1(CONE.cones.w15.trained.random.oracle_gradient[50]));
defNumber("cone.wOneFive.oracleTwoHundred", pct1(CONE.cones.w15.trained.random.oracle_gradient[200]));
defNumber("cone.wOneFive.majority", pct1(CONE.cones.w15.majority));
defNumber("transfer.CSix", pct1(TR.by_arm.hsp_first_last.transfer_level));

/* ── learnability from the checkpoint re-measurement ────────────────────────── */
const CK = RL.checkpoints;
const W200 = [160, 180, 199], WEND = [7500, 8600, 9999];
const ckSeeds = (a, t) => Object.keys(RL.by_arm[a][t]).map(Number).sort((x, y) => x - y);
const ckWin = (a, t, gens) => ckSeeds(a, t).map((s) => mean(gens.map((g) => RL.by_arm[a][t][s][CK.indexOf(g)].acc)));
const ckMean = (a, t, g) => mean(ckSeeds(a, t).map((s) => RL.by_arm[a][t][s][CK.indexOf(g)].acc));
const L = {};
for (const a of ORDER) {
  L[a] = {};
  for (const t of TORDER) {
    assert(JSON.stringify(ckSeeds(a, t)) === JSON.stringify(at(a, t).seeds), `${a}/${t} checkpoint seeds align with summary seeds`);
    const x = ckWin(a, t, W200), y = ckWin(a, t, WEND), z = ckWin(a, t, [1, 2, 3, 4, 6, 8, 10]);
    L[a][t] = { at200: x, end: y, early: z, d: tstat(paired(y, x)), m200: mean(x), mEnd: mean(y), mEarly: mean(z) };
    const c = CODE[a];
    defNumber(`L.${c}.${t}.at200`, pct1(L[a][t].m200)); defNumber(`L.${c}.${t}.end`, pct1(L[a][t].mEnd));
    defNumber(`L.${c}.${t}.d`, pp1(L[a][t].d.md)); defNumber(`L.${c}.${t}.dci`, ci1(L[a][t].d));
    defNumber(`L.${c}.${t}.early`, pct1(L[a][t].mEarly));
  }
}
const range = (vals) => { const v = vals.filter(isNum); return v.length ? `${pp1(Math.min(...v))} to ${pp1(Math.max(...v))}` : NA; };
const rangePct = (vals) => { const v = vals.filter(isNum); return v.length ? `${pct1(Math.min(...v))} to ${pct1(Math.max(...v))}` : NA; };
for (const a of ORDER) {
  const c = CODE[a];
  defNumber(`Lrange.${c}.d`, range(LEARN.map((t) => L[a][t].d.md)));
  defNumber(`Lcount.${c}.up`, LEARN.filter((t) => L[a][t].d.present && L[a][t].d.md > 0).length);
  defNumber(`Lcount.${c}.sigUp`, TORDER.filter((t) => L[a][t].d.sig && L[a][t].d.md > 0).length);
  defNumber(`Lcount.${c}.sigDown`, TORDER.filter((t) => L[a][t].d.sig && L[a][t].d.md < 0).length);
  defNumber(`Lpool.${c}.at200`, pct1(mean(LEARN.map((t) => L[a][t].m200)))); defNumber(`Lpool.${c}.end`, pct1(mean(LEARN.map((t) => L[a][t].mEnd))));
}
const unsigned = ORDER.filter((a) => !SIGNED.includes(a));
defNumber("unsigned.sigUpCells", unsigned.reduce((s, a) => s + TORDER.filter((t) => L[a][t].d.present && L[a][t].d.md > 0).length, 0));
defNumber("unsigned.sigDownCells", unsigned.reduce((s, a) => s + TORDER.filter((t) => L[a][t].d.sig && L[a][t].d.md < 0).length, 0));
defNumber("unsigned.cells", unsigned.length * TORDER.length);
defNumber("unsigned.rangeLearn", range(unsigned.flatMap((a) => LEARN.map((t) => L[a][t].d.md))));
/* share of the signed rules' gain (gens 1-10 to the end) realised by generation 199 and by 1060 */
{
  const frac = (a, t, g) => { const e = ckMean(a, t, 10) ?? null, s = L[a][t].mEnd, m = ckMean(a, t, g); return s - e > 0.03 ? (m - e) / (s - e) : null; };
  const learned = SIGNED.flatMap((a) => LEARN.map((t) => [a, t]));
  defNumber("byTwoHundred.range", `${pct0(Math.min(...learned.map(([a, t]) => frac(a, t, 199)).filter(isNum)))} to ${pct0(Math.max(...learned.map(([a, t]) => frac(a, t, 199)).filter(isNum)))}`);
  defNumber("byOneK.range", `${pct0(Math.min(...learned.map(([a, t]) => frac(a, t, 1060)).filter(isNum)))} to ${pct0(Math.max(...learned.map(([a, t]) => frac(a, t, 1060)).filter(isNum)))}`);
  const W1K = [800, 920, 1060, 1220];
  const late = SIGNED.flatMap((a) => LEARN.map((t) => tstat(paired(ckWin(a, t, WEND), ckWin(a, t, W1K))).md));
  defNumber("afterOneK.range", range(late));
}
/* contrasts at 200, at 10k, and the change of the contrast */
const PAIRS = [["hsp_first_last", "oracle_gradient"], ["hsp_first_last", "hsp_first_last_projected"], ["hsp_late_only_signed", "hsp_late_only"],
  ["hsp_first_last", "frozen"], ["hsp_first_last", "hsp_late_only_signed"]];
const contrasts = {};
for (const [A, B] of PAIRS) {
  const key = `${CODE[A]}m${CODE[B]}`;
  contrasts[key] = {};
  for (const t of TORDER) {
    const d200 = paired(L[A][t].at200, L[B][t].at200), dEnd = paired(L[A][t].end, L[B][t].end);
    const r = { at200: tstat(d200), end: tstat(dEnd), change: tstat(paired(dEnd, d200)) };
    contrasts[key][t] = r;
    for (const w of ["at200", "end", "change"]) { defNumber(`con.${key}.${t}.${w}`, pp1(r[w].md)); defNumber(`con.${key}.${t}.${w}ci`, ci1(r[w])); }
  }
  defNumber(`con.${key}.endRange`, range(LEARN.map((t) => contrasts[key][t].end.md)));
  defNumber(`con.${key}.changeRange`, range(LEARN.map((t) => contrasts[key][t].change.md)));
  defNumber(`con.${key}.at200Range`, range(LEARN.map((t) => contrasts[key][t].at200.md)));
}
/* where the gradient oracle led or tied at 200 and the source rule leads at 10k; crossover checkpoint */
{
  const k = "C6mC1";
  const notAhead200 = LEARN.filter((t) => !(contrasts[k][t].at200.lo > 0));
  defNumber("oracle.notBehindAtTwoHundred", notAhead200.length);
  defNumber("oracle.notBehindTasks", notAhead200.length > 1 ? notAhead200.slice(0, -1).map((t) => TPROSE[t]).join(", ") + " and " + TPROSE[notAhead200.at(-1)] : TPROSE[notAhead200[0]]);
  defNumber("oracle.behindAtEnd", LEARN.filter((t) => contrasts[k][t].end.lo > 0).length);
  for (const t of LEARN) {
    let cross = null;
    for (let i = 0; i < CK.length; i++) {
      const g = CK[i];
      if (CK.slice(i).every((gg) => ckMean("hsp_first_last", t, gg) > ckMean("oracle_gradient", t, gg))) { cross = g; break; }
    }
    defNumber(`oracle.cross.${t}`, cross ?? NA);
  }
  defNumber("oracle.gainBefore.range", range(LEARN.map((t) => mean(L.oracle_gradient[t].at200) - mean(L.oracle_gradient[t].early))));
  defNumber("oracle.sigAheadAt200", LEARN.filter((t) => contrasts[k][t].at200.hi < 0).length);
  defNumber("oracle.cSixSigAheadAt200", LEARN.filter((t) => contrasts[k][t].at200.lo > 0).length);
  defNumber("oracle.unresolvedAt200", LEARN.filter((t) => contrasts[k][t].at200.lo <= 0 && contrasts[k][t].at200.hi >= 0).length);
  {
    const alignNear = LEARN.map((t) => { const cg = contrasts[k] && (() => { for (let i = 0; i < CK.length; i++) { if (CK.slice(i).every((gg) => ckMean("hsp_first_last", t, gg) > ckMean("oracle_gradient", t, gg))) return CK[i]; } return null; })();
      const c = at("hsp_first_last", t); const pts = [...c.trajectory, ...c.bins].filter((p) => p.gen >= cg * 0.75 && p.gen <= cg * 1.33 && isNum(p.align));
      return mean(pts.map((p) => p.align)); });
    defNumber("oracle.alignAtCross.range", `${f2(Math.min(...alignNear))} to ${f2(Math.max(...alignNear))}`);
  }
  {
    const T3dir = readdirSync(join(REPO, "results")).find((d) => /^[0-9]{8}_mode3_transfer_[0-9a-f]{16}$/.test(d));
    const M3 = readJson(join(REPO, "results", T3dir, "summary.json")).transfer.matrix;
    defNumber("transferThree.cSixOnCSix", pct1(M3.hsp_first_last.hsp_first_last.acc)); defNumber("transferThree.cSixOnCOne", pct1(M3.hsp_first_last.oracle_gradient.acc));
    defNumber("transferThree.cOneOnCOne", pct1(M3.oracle_gradient.oracle_gradient.acc)); defNumber("transferThree.cOneOnCSix", pct1(M3.oracle_gradient.hsp_first_last.acc));
  }
  for (const t of LEARN) defNumber(`oracle.peak.${t}`, (() => { let best = -1, bg = null; for (const g of CK) { const v = ckMean("oracle_gradient", t, g); if (v > best) { best = v; bg = g; } } return bg; })());
}
{
  const pool = (A, B, w) => mean(LEARN.map((t) => mean(paired(L[A][t][w], L[B][t][w]))));
  defNumber("pooled.cSixMinusCSixp.at200", pp1(pool("hsp_first_last", "hsp_first_last_projected", "at200")));
  defNumber("pooled.cSixMinusCSixp.end", pp1(pool("hsp_first_last", "hsp_first_last_projected", "end")));
  defNumber("conPresentChange.cSixMinusCSixp", LEARN.filter((t) => contrasts.C6mC6p[t].change.present && contrasts.C6mC6p[t].change.md > 0).length);
  defNumber("conPresentChange.cSevensMinusCSeven", LEARN.filter((t) => contrasts.C7smC7[t].change.present && contrasts.C7smC7[t].change.md > 0).length);
  const k = "C6mC7s";
  defNumber("cSixCSevens.at200Range", range(LEARN.map((t) => contrasts[k][t].at200.md)));
  defNumber("cSixCSevens.endRange", range(LEARN.map((t) => contrasts[k][t].end.md)));
  defNumber("cSixCSevens.anyExcludesZero", LEARN.filter((t) => contrasts[k][t].at200.sig || contrasts[k][t].end.sig).length);
  const abl = (t, g, v) => mean(ckSeeds("hsp_first_last", t).map((s) => RL.by_arm.hsp_first_last[t][s][CK.indexOf(g)].ablation[v].acc));
  for (const g of [199, 9999]) {
    const dOne = LEARN.map((t) => abl(t, g, "own") - abl(t, g, "no_one")), noTwo = LEARN.map((t) => abl(t, g, "no_two"));
    const nm = g === 199 ? "at200" : "end";
    defNumber(`abl.${nm}.maxAbsDOne`, (Math.max(...dOne.map(Math.abs)) * 100).toFixed(1));
    defNumber(`abl.${nm}.noTwoRange`, rangePct(noTwo));
    defNumber(`abl.${nm}.ownRange`, rangePct(LEARN.map((t) => abl(t, g, "own"))));
  }
}
/* ── champion accuracy gains (E1 estimator) ─────────────────────────────────── */
const gains = {};
for (const a of ORDER) {
  gains[a] = {};
  for (const t of TORDER) {
    const c = at(a, t);
    const total = c.learning.gain.per_seed, after = c.horizon.gain_200_end.per_seed;
    const by200 = paired(total, after);
    gains[a][t] = { by200: tstat(by200), after: tstat(after), total: tstat(total) };
    const cc = CODE[a];
    defNumber(`gain.${cc}.${t}.by`, pp1(gains[a][t].by200.md)); defNumber(`gain.${cc}.${t}.after`, pp1(gains[a][t].after.md));
    defNumber(`gain.${cc}.${t}.afterci`, ci1(gains[a][t].after));
  }
  defNumber(`gainRange.${CODE[a]}.after`, range(LEARN.map((t) => gains[a][t].after.md)));
  defNumber(`gainRange.${CODE[a]}.by`, range(LEARN.map((t) => gains[a][t].by200.md)));
}
for (const t of LEARN) {
  writeDat(`gain_${t}.dat`, ["y", "ya", "yb", "b", "bl", "bh", "bsig", "e", "el", "eh", "esig"], ORDER.map((a, i) => {
    const g = gains[a][t], y = ORDER.length - 1 - i;
    return [y, y + 0.17, y - 0.17, P(g.by200.md), P(g.by200.md - g.by200.lo), P(g.by200.hi - g.by200.md), g.by200.sig ? 1 : 0,
      P(g.after.md), P(g.after.md - g.after.lo), P(g.after.hi - g.after.md), g.after.sig ? 1 : 0];
  }));
}
{
  const cells = [];
  for (const a of ORDER.filter((x) => !SIGNED.includes(x))) for (const t of LEARN) if (gains[a][t].after.sig) cells.push(`${CODE[a]} ${t} ${pp1(gains[a][t].after.md)}`);
  defNumber("gainOtherSig.count", cells.length);
  for (const [a, t, nm] of [["frozen", "w75", "fzW"], ["hsp_late_only", "w75", "sevW"], ["hsp_error_gated", "teacher", "tenT"]]) { defNumber(`gainOther.${nm}.md`, pp1(gains[a][t].after.md)); defNumber(`gainOther.${nm}.ci`, ci1(gains[a][t].after)); defNumber(`gainOther.${nm}.sig`, gains[a][t].after.sig ? "yes" : "no"); }
}
writeTex("gain_labels.tex", [`\\newcommand{\\gainRuleTicks}{${ORDER.map((a, i) => ORDER.length - 1 - i).join(",")}}`,
  `\\newcommand{\\gainRuleLabels}{${ORDER.map((a) => CODE[a]).join(",")}}`]);
/* population-mean selection accuracy: exact per-generation window means per seed (derived_compare.json) */
for (const a of ORDER) for (const t of TORDER) {
  const r = D.by_arm[a][t];
  assert(JSON.stringify(r.seeds) === JSON.stringify(at(a, t).seeds), `${a}/${t} derived seeds`);
  const x = r.at200.popmean, y = r.end.popmean, d = tstat(paired(y, x));
  defNumber(`pop.${CODE[a]}.${t}.at200`, pct1(mean(x))); defNumber(`pop.${CODE[a]}.${t}.end`, pct1(mean(y))); defNumber(`pop.${CODE[a]}.${t}.dci`, ci1(d)); defNumber(`pop.${CODE[a]}.${t}.d`, pp1(d.md));
}
/* ── curves on the log axis ─────────────────────────────────────────────────── */
const DENSE = S.log_dense_until;
for (const t of TORDER) {
  const g = S.tasks[t].geometry;
  const header = ["x", "gen", "majority", "line"], rows = CK.map((x) => [xg(x), x, P(g.majority), P(g.line_ceiling)]);
  const bh = ["x"], ring = [...CK, ...CK.slice().reverse()].map((x) => [xg(x)]);
  for (const a of ORDER) {
    const c = at(a, t).relearn;
    assert(JSON.stringify(c.gens) === JSON.stringify(CK), "relearn gens");
    header.push(`${CODE[a]}a`);
    CK.forEach((x, i) => rows[i].push(P(c.acc[i])));
    bh.push(`${CODE[a]}a`);
    const lo = CK.map((x, i) => P(c.acc[i] - (c.se[i] ?? 0))), hi = CK.map((x, i) => P(c.acc[i] + (c.se[i] ?? 0)));
    [...lo, ...hi.reverse()].forEach((v, i) => ring[i].push(v));
  }
  writeDat(`lcurve_${t}.dat`, header, rows);
  writeDat(`lband_${t}.dat`, bh, ring);
  /* dense trajectory below 200 at stride 5, log bins above; generation order */
  const ref = at(ORDER[0], t);
  const gens = [...ref.trajectory.map((p) => p.gen).filter((x) => x < DENSE), ...ref.bins.map((b) => b.gen)].sort((x, y) => x - y);
  const pt = (a, x, q) => { const c = at(a, t); const p = c.trajectory.find((r) => r.gen === x) ?? c.bins.find((b) => b.gen === x); return p ? p[q] : null; };
  const pmv = (a, x) => { const p = at(a, t).popmean.find((r) => r.gen === x); return p ? p.acc : null; };
  const sh = ["x", "gen"], srows = gens.map((x) => [xg(x), x]);
  for (const a of ORDER) {
    sh.push(`${CODE[a]}hfn`, `${CODE[a]}err`, `${CODE[a]}hfm`, `${CODE[a]}pop`, `${CODE[a]}align`, `${CODE[a]}dens`, `${CODE[a]}fb`);
    gens.forEach((x, i) => srows[i].push(P(pt(a, x, "hf_neuron")), P(pt(a, x, "err_share_mass")), P(pt(a, x, "hf_mass")), P(pmv(a, x)),
      pt(a, x, "align"), P(pt(a, x, "dens")), P(pt(a, x, "fb_present"))));
  }
  writeDat(`traj_${t}.dat`, sh, srows);
}
/* task-averaged structure trajectories: alignment and teaching synapse over the learnable tasks, density over all */
{
  const t0 = at(ORDER[0], TORDER[0]);
  const gens = [...t0.trajectory.map((p) => p.gen).filter((x) => x < DENSE), ...t0.bins.map((b) => b.gen)].sort((x, y) => x - y);
  const pt = (a, t, x, q) => { const c = at(a, t); const p = c.trajectory.find((r) => r.gen === x) ?? c.bins.find((b) => b.gen === x); return p ? p[q] : null; };
  const h = ["x", "gen"], rows = gens.map((x) => [xg(x), x]);
  for (const a of ORDER) {
    h.push(`${CODE[a]}align`, `${CODE[a]}dens`, `${CODE[a]}fb`);
    gens.forEach((x, i) => rows[i].push(mean(LEARN.map((t) => pt(a, t, x, "align"))), P(mean(TORDER.map((t) => pt(a, t, x, "dens")))), P(mean(LEARN.map((t) => pt(a, t, x, "fb_present"))))));
  }
  writeDat("struct_mean.dat", h, rows);
  /* wiring distance from the generation-199 champion at the checkpoints after 199, averaged over the learnable tasks */
  const ckAfter = CK.filter((g) => g > 199);
  const hh = ["x", "gen"], hrows = ckAfter.map((x) => [xg(x), x]);
  for (const a of ORDER) {
    hh.push(`${CODE[a]}ham`);
    ckAfter.forEach((g, i) => hrows[i].push(mean(LEARN.map((t) => mean(ckSeeds(a, t).map((s) => RL.by_arm[a][t][s][CK.indexOf(g)].hamming_200))))));
  }
  writeDat("hamming_mean.dat", hh, hrows);
}
/* ── shares at 200 and at 10k ───────────────────────────────────────────────── */
const shares = {};
for (const a of ORDER) {
  shares[a] = {};
  for (const t of TORDER) {
    const w = at(a, t).windows, r = {};
    for (const q of ["hf_neuron", "hf_mass", "err_share_mass", "align", "dens", "fb_present", "fired", "root_inj_share"]) {
      const x = w.at200[q].per_seed, y = w.end[q].per_seed;
      r[q] = { m200: mean(x), mEnd: mean(y), d: tstat(paired(y, x)) };
    }
    shares[a][t] = r;
    const c = CODE[a];
    for (const q of ["hf_neuron", "hf_mass", "err_share_mass", "fired", "root_inj_share", "dens", "fb_present"]) {
      const nm = q.replace(/_(.)/g, (m, x) => x.toUpperCase());
      defNumber(`sh.${nm}.${c}.${t}.at200`, pct0(r[q].m200)); defNumber(`sh.${nm}.${c}.${t}.end`, pct0(r[q].mEnd));
      defNumber(`sh.${nm}.${c}.${t}.d`, pp1(r[q].d.md)); defNumber(`sh.${nm}.${c}.${t}.dci`, ci1(r[q].d));
    }
    defNumber(`sh.align.${c}.${t}.at200`, f2(r.align.m200)); defNumber(`sh.align.${c}.${t}.end`, f2(r.align.mEnd));
  }
  const c = CODE[a];
  defNumber(`shRange.hfNeuron.${c}.all`, range(TORDER.map((t) => shares[a][t].hf_neuron.d.md)));
  defNumber(`shCount.hfNeuron.${c}.down`, TORDER.filter((t) => shares[a][t].hf_neuron.d.md < 0).length);
  defNumber(`shRange.errShareMass.${c}.learn`, range(LEARN.map((t) => shares[a][t].err_share_mass.d.md)));
  defNumber(`shRange.hfMass.${c}.learn`, range(LEARN.map((t) => shares[a][t].hf_mass.d.md)));
  defNumber(`shRangeLevel.hfMass.${c}.learnEnd`, rangePct(LEARN.map((t) => shares[a][t].hf_mass.mEnd)));
  defNumber(`shPool.align.${c}.at200`, f2(mean(LEARN.map((t) => shares[a][t].align.m200))));
  defNumber(`shPool.align.${c}.end`, f2(mean(LEARN.map((t) => shares[a][t].align.mEnd))));
  defNumber(`shPool.dens.${c}.at200`, pct0(mean(TORDER.map((t) => shares[a][t].dens.m200))));
  defNumber(`shPool.dens.${c}.end`, pct0(mean(TORDER.map((t) => shares[a][t].dens.mEnd))));
  defNumber(`shPool.fb.${c}.at200`, pct0(mean(LEARN.map((t) => shares[a][t].fb_present.m200))));
  defNumber(`shPool.fb.${c}.end`, pct0(mean(LEARN.map((t) => shares[a][t].fb_present.mEnd))));
}
for (const a of ["hsp_first_last", "hsp_late_only_signed", "frozen"]) {
  defNumber(`shMean.hfNeuron.${CODE[a]}.all`, pp1(mean(TORDER.map((t) => shares[a][t].hf_neuron.d.md))));
  defNumber(`shMean.hfNeuron.${CODE[a]}.learn`, pp1(mean(LEARN.map((t) => shares[a][t].hf_neuron.d.md))));
}
defNumber("rootMass.cSix.at200Range", rangePct(LEARN.map((t) => at("hsp_first_last", t).windows.at200.root_mass_share.mean)));
defNumber("rootMass.cSix.endRange", rangePct(LEARN.map((t) => at("hsp_first_last", t).windows.end.root_mass_share.mean)));
for (const a of ORDER) { defNumber(`shPoolLearn.dens.${CODE[a]}.at200`, pct0(mean(LEARN.map((t) => shares[a][t].dens.m200)))); defNumber(`shPoolLearn.dens.${CODE[a]}.end`, pct0(mean(LEARN.map((t) => shares[a][t].dens.mEnd)))); }
defNumber("shAll.hfNeuron.cellsDown", ORDER.reduce((s, a) => s + TORDER.filter((t) => shares[a][t].hf_neuron.d.md < 0).length, 0));
defNumber("shAll.hfNeuron.cells", ORDER.length * TORDER.length);
defNumber("shAll.hfNeuron.cellsSigDown", ORDER.reduce((s, a) => s + TORDER.filter((t) => shares[a][t].hf_neuron.d.sig && shares[a][t].hf_neuron.d.md < 0).length, 0));
/* split figure data: per task at 200 and at 10k */
writeDat("split.dat", ["x", "task", ...ORDER.flatMap((a) => [`${CODE[a]}hfnA`, `${CODE[a]}hfnB`, `${CODE[a]}errA`, `${CODE[a]}errB`])],
  TORDER.map((t, i) => [i, t, ...ORDER.flatMap((a) => [P(shares[a][t].hf_neuron.m200), P(shares[a][t].hf_neuron.mEnd), P(shares[a][t].err_share_mass.m200), P(shares[a][t].err_share_mass.mEnd)])]));
writeTex("split_labels.tex", [`\\newcommand{\\splitTicks}{${TORDER.map((t, i) => i).join(",")}}`, `\\newcommand{\\splitLabels}{${TORDER.map((t) => TSHORT[t]).join(",")}}`]);
/* per-cell changes against the learnability change */
{
  const rows = [], dL = [], dH = [], dE = [], dA = [];
  for (const a of ORDER) for (const t of TORDER) {
    const r = [CODE[a], t, P(L[a][t].d.md), P(shares[a][t].hf_neuron.d.md), P(shares[a][t].err_share_mass.d.md), shares[a][t].align.d.md];
    rows.push(r); dL.push(L[a][t].d.md); dH.push(shares[a][t].hf_neuron.d.md); dE.push(shares[a][t].err_share_mass.d.md); dA.push(shares[a][t].align.d.md);
  }
  writeDat("delta_cells.dat", ["code", "task", "dL", "dhfn", "derr", "dalign"], rows);
  const rh = spearman(dL, dH), re = spearman(dL, dE), ra = spearman(dL, dA);
  defNumber("cells.rhoHfn", f2(rh.rho)); defNumber("cells.rhoErr", f2(re.rho)); defNumber("cells.rhoAlign", f2(ra.rho));
  defNumber("cells.nHfn", rh.n); defNumber("cells.nErr", re.n);
  const up = [], flat = [];
  ORDER.forEach((a) => TORDER.forEach((t) => { (L[a][t].d.present && L[a][t].d.md > 0 ? up : (Math.abs(L[a][t].d.md) < 0.01 ? flat : [])).push([a, t]); }));
  defNumber("cells.up", up.length); defNumber("cells.flat", flat.length);
  defNumber("cells.up.dErr", pp1(mean(up.map(([a, t]) => shares[a][t].err_share_mass.d.md)))); defNumber("cells.flat.dErr", pp1(mean(flat.map(([a, t]) => shares[a][t].err_share_mass.d.md))));
  defNumber("cells.up.dHfn", pp1(mean(up.map(([a, t]) => shares[a][t].hf_neuron.d.md)))); defNumber("cells.flat.dHfn", pp1(mean(flat.map(([a, t]) => shares[a][t].hf_neuron.d.md))));
}
/* where the Hebbian-counted neurons are: inputs and root versus receivers (x N neurons per champion) */
{
  const N = D.n;
  const dm = (a, t, w, q) => mean(D.by_arm[a][t][w][q]) * N;
  for (const a of ORDER) for (const t of TORDER) {
    const c = CODE[a];
    for (const [q, nm] of [["hebb", "hebb"], ["in_root_hebb", "inRoot"], ["n_recv_hebb_excl", "recv"]]) {
      defNumber(`dec.${nm}.${c}.${t}.at200`, f2(dm(a, t, "at200", q))); defNumber(`dec.${nm}.${c}.${t}.end`, f2(dm(a, t, "end", q)));
    }
  }
  /* share of the change in Hebbian-counted neurons carried by inputs and root, over all cells where the count rose */
  const cells = ORDER.flatMap((a) => TORDER.map((t) => [a, t])).filter(([a, t]) => dm(a, t, "end", "hebb") - dm(a, t, "at200", "hebb") > 0.05);
  const inRootUp = cells.filter(([a, t]) => (dm(a, t, "end", "in_root_hebb") - dm(a, t, "at200", "in_root_hebb")) > 0.5 * (dm(a, t, "end", "hebb") - dm(a, t, "at200", "hebb"))).length;
  const recvUp = cells.filter(([a, t]) => dm(a, t, "end", "n_recv_hebb_excl") - dm(a, t, "at200", "n_recv_hebb_excl") > 0.05).length;
  defNumber("dec.cellsHebbUp", cells.length); defNumber("dec.cellsInRootUp", inRootUp); defNumber("dec.cellsRecvUp", recvUp);
  {
    const sgn = (v) => (Math.abs(v) < 0.005 ? "0.00" : (v > 0 ? "+" : "") + v.toFixed(2));
    const dr = LEARN.map((t) => dm("hsp_first_last", t, "end", "n_recv_hebb_excl") - dm("hsp_first_last", t, "at200", "n_recv_hebb_excl"));
    const di = LEARN.map((t) => dm("hsp_first_last", t, "end", "in_root_hebb") - dm("hsp_first_last", t, "at200", "in_root_hebb"));
    defNumber("dec.recvChangeCSixLearn", `${sgn(Math.min(...dr))} to ${sgn(Math.max(...dr))}`);
    defNumber("dec.inRootChangeCSixLearn", `${sgn(Math.min(...di))} to ${sgn(Math.max(...di))}`);
  }
  writeDat("decomp.dat", ["x", "label", "inA", "recA", "inB", "recB"], ["hsp_first_last", "hsp_first_last_projected", "oracle_gradient", "frozen"].flatMap((a, ai) =>
    ["half", "w60", "xor"].map((t, ti) => [ai * 4 + ti, `${CODE[a]}-${t}`, dm(a, t, "at200", "in_root_hebb"), dm(a, t, "at200", "n_recv_hebb_excl"), dm(a, t, "end", "in_root_hebb"), dm(a, t, "end", "n_recv_hebb_excl")])));
}
/* ── structure: silence, wiring turnover ───────────────────────────────────── */
{
  const silent = (a, t, g) => ckSeeds(a, t).filter((s) => RL.by_arm[a][t][s][CK.indexOf(g)].fired_share === 0).length;
  for (const a of ORDER) {
    const c = CODE[a];
    defNumber(`silent.${c}.learn.at200`, LEARN.reduce((s, t) => s + silent(a, t, 199), 0)); defNumber(`silent.${c}.learn.end`, LEARN.reduce((s, t) => s + silent(a, t, 9999), 0));
    for (const t of TORDER) { defNumber(`silent.${c}.${t}.at200`, silent(a, t, 199)); defNumber(`silent.${c}.${t}.end`, silent(a, t, 9999)); }
    /* hamming from the generation-199 champion at 9999 against the distance expected between unrelated masks at the seeds' densities */
    const ratio = LEARN.map((t) => { const cc = at(a, t); const obs = mean(cc.seeds.map((s) => RL.by_arm[a][t][s][CK.indexOf(9999)].hamming_200));
      const exp = mean(cc.seeds.map((s, i) => { const d1 = cc.windows.at200.dens.per_seed[i], d2 = cc.windows.end.dens.per_seed[i]; return 64 * (1 - ((1 - d1) * (1 - d2) + d1 * d2 * 0.5)); }));
      return obs / exp; });
    defNumber(`turnover.${c}.range`, `${pct0(Math.min(...ratio))} to ${pct0(Math.max(...ratio))}`);
    defNumber(`turnover.${c}.mean`, pct0(mean(ratio)));
    defNumber(`hamming.${c}.twoThirty`, (mean(LEARN.map((t) => mean(ckSeeds(a, t).map((s) => RL.by_arm[a][t][s][CK.indexOf(230)].hamming_prev))))).toFixed(0));
  }
  defNumber("learnCells", LEARN.length * S.seeds);
  for (const a of ORDER) {
    const r = D.retention.by_arm[a]; if (!r || !r.lineages) continue;
    defNumber(`retain.${CODE[a]}.teach`, pct0(r.teach.kept / r.teach.had)); defNumber(`retain.${CODE[a]}.other`, pct0(r.other.kept / r.other.had));
    defNumber(`retain.${CODE[a]}.teachN`, `${r.teach.kept}/${r.teach.had}`); defNumber(`retain.${CODE[a]}.lineages`, r.lineages);
  }
  const lateCk = CK.filter((g) => g >= 199);
  const silentSeries = lateCk.map((g) => LEARN.reduce((s, t) => s + ckSeeds("hsp_first_last", t).filter((sd) => RL.by_arm.hsp_first_last[t][sd][CK.indexOf(g)].fired_share === 0).length, 0));
  defNumber("silent.cSix.lateRange", `${Math.min(...silentSeries)} to ${Math.max(...silentSeries)}`);
  for (const a of ["hsp_first_last", "frozen"]) for (const g of [230, 9999]) defNumber(`hamFrom.${CODE[a]}.${g === 230 ? "twoThirty" : "end"}`, mean(LEARN.map((t) => mean(ckSeeds(a, t).map((s) => RL.by_arm[a][t][s][CK.indexOf(g)].hamming_200)))).toFixed(1));
}
/* ── matrices ───────────────────────────────────────────────────────────────── */
{
  const m200 = [], mD = [], sig = [];
  ORDER.forEach((a, y) => TORDER.forEach((t, x) => {
    const g = S.tasks[t].geometry;
    m200.push([x, y, P(L[a][t].m200 - g.majority)]);
    mD.push([x, y, P(L[a][t].d.md), L[a][t].d.present ? 1 : 0]);
    if (L[a][t].d.present) sig.push(`\\sigcell{${x}}{${y}}`);
  }));
  writeDat("mat200.dat", ["x", "y", "v"], m200);
  writeDat("matd.dat", ["x", "y", "v", "sig"], mD);
  writeTex("matrix_labels.tex", [`\\newcommand{\\matrixTasks}{${TORDER.map((t) => TSHORT[t]).join(",")}}`, `\\newcommand{\\matrixArms}{${ORDER.map((a) => CODE[a]).join(",")}}`,
    `\\newcommand{\\matrixTaskCount}{${TORDER.length}}`, `\\newcommand{\\matrixArmCount}{${ORDER.length}}`, `\\newcommand{\\matrixSigCells}{${sig.join("")}}`]);
  defNumber("matrix.sigCells", sig.length);
}
/* registered onset timing from the horizon analysis: median sustained jump generation of the jumped seeds */
for (const a of SIGNED) for (const t of LEARN) {
  const j = H.jumps[a][t];
  defNumber(`onset.${CODE[a]}.${t}`, j.median_jump_gen ?? NA); defNumber(`onsetK.${CODE[a]}.${t}`, j.k_end);
}
/* ── tables ─────────────────────────────────────────────────────────────────── */
writeTex("tab_rules.tex", RULES.map(([id, code, name, status, formula]) => {
  const arm = MAN.sweep.arms.find((x) => x.arm_id === id);
  return `\\code{${code}} & ${name} & ${formula} & ${status} & ${arm.rule.eta} & ${arm.rule.gamma} \\\\`;
}));
writeTex("tab_glance.tex", ORDER.map((a) => {
  const c = CODE[a];
  const arrow = (x, y, fmt) => `${fmt(x)}$\\to$${fmt(y)}`;
  const Lp = (w) => mean(LEARN.map((t) => L[a][t][w]));
  const upCells = LEARN.filter((t) => L[a][t].d.present && L[a][t].d.md > 0).length;
  const sp = (q, w) => mean(LEARN.map((t) => shares[a][t][q][w]));
  const silentA = LEARN.reduce((s, t) => s + ckSeeds(a, t).filter((sd) => RL.by_arm[a][t][sd][CK.indexOf(199)].fired_share === 0).length, 0);
  const silentB = LEARN.reduce((s, t) => s + ckSeeds(a, t).filter((sd) => RL.by_arm[a][t][sd][CK.indexOf(9999)].fired_share === 0).length, 0);
  return `\\code{${c}} & ${arrow(Lp("m200"), Lp("mEnd"), pct1)} & ${upCells}/${LEARN.length} & ${a === "frozen" ? NA : arrow(sp("align", "m200"), sp("align", "mEnd"), f2)} & ${arrow(sp("hf_neuron", "m200"), sp("hf_neuron", "mEnd"), pct0)} & ${a === "frozen" ? NA : arrow(sp("err_share_mass", "m200"), sp("err_share_mass", "mEnd"), pct0)} & ${arrow(mean(LEARN.map((t) => shares[a][t].dens.m200)), mean(LEARN.map((t) => shares[a][t].dens.mEnd)), pct0)} & ${arrow(sp("fb_present", "m200"), sp("fb_present", "mEnd"), pct0)} & ${silentA}$\\to$${silentB} \\\\`;
}));

writeFileSync(join(OUT, "numbers.tex"), ["% generated by export-compare.mjs; do not edit", ...macros.map((m) => `\\newcommand{\\${m.name}}{${m.value}}`)].join("\n") + "\n");
writeFileSync(join(OUT, "macros.md"), macros.map((m) => `- \\${m.name} = ${m.value}`).join("\n") + "\n");
console.log(`exported ${macros.length} macros from ${E2}`);
