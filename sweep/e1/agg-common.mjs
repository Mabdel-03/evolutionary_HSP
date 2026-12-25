/* Shared, side-effect-free helpers for the E1/E2 runner family (sweep/e1).
 *
 * Nothing here reads argv, forks, or writes outside the functions that say so. The
 * aggregation helpers (stat, movingAverage, QUANTITIES, loadRows, groupRuns) are the E1
 * aggregator's own code, moved verbatim: their accumulation order is what makes the
 * committed E1 summary.json reproducible byte for byte, so do not "improve" them.
 *
 * The inference helpers (tCI, signFlipP, clopperPearson, mcnemarExact, spearman, holm)
 * are the E2 decision rules. analysis/stats.mjs's percentile bootstrap is kept for every
 * E1-era field; at n = 8 it is anti-conservative (half-width 1.83 SE against 2.36 SE for
 * t(7)), which is why the pre-registered E2 rule is the t interval with the exact
 * sign-flip p beside it. */
import { readFileSync, writeFileSync, readdirSync, existsSync } from "node:fs";
import { join } from "node:path";
import { readShard } from "../logging.mjs";

export const MA_WINDOW = 21;
export const GAIN_BASE = [1, 10];      // generations averaged for the start level
export const GAIN_MIN = 0.03;          // below 3 pp, timing is not meaningful
export const TRAJ_STRIDE = 5;

export function movingAverage(series, window) {
  const h = Math.floor(window / 2), n = series.length, out = new Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0, c = 0;
    for (let j = Math.max(0, i - h); j <= Math.min(n - 1, i + h); j++) { s += series[j]; c++; }
    out[i] = s / c;
  }
  return out;
}

/* per-row derived quantities (null when undefined); the E1 set, unchanged */
export const ratio = (a, b) => (a + b > 0 ? b / (a + b) : null);
export const QUANTITIES = {
  acc: (r) => 1 - r.champ_err,
  fit: (r) => 1 - r.champ_fit,
  hf_neuron: (r) => ratio(r.hebb, r.hetero),
  hf_cnt: (r) => ratio(r.n_one, r.n_two),
  hf_mass: (r) => ratio(r.mass_one, r.mass_two),
  mass_share: (r) => r.mass_share,
  mass_total: (r) => r.mass_one + r.mass_two,
  hebb: (r) => r.hebb, hetero: (r) => r.hetero, n_one: (r) => r.n_one, n_two: (r) => r.n_two,
  fired: (r) => r.hebb + r.hetero,
  align: (r) => r.align, sign_agree: (r) => r.sign_agree,
  dens: (r) => r.dens,
  fb_present: (r) => (r.fb !== 0 ? 1 : 0),
  fb_neg: (r) => (r.fb < 0 ? 1 : 0),
};
export const QKEYS = Object.keys(QUANTITIES);

/* E2 additions: the input-excluded, tick-partitioned readout (sweep/e1/evolve.mjs
 * tickPartition). All null on E1 rows, which lack the fields. */
const massTotal = (r) => r.mass_in + r.mass_root + r.mass_recv_err + r.mass_recv_coact + r.mass_recv_zero;
export const E2_QUANTITIES = {
  hf_recv: (r) => ratio(r.n_recv_hebb_excl, r.n_recv_het_excl),
  hebb_recv: (r) => { const h = ratio(r.n_recv_hebb_excl, r.n_recv_het_excl); return h === null ? null : 1 - h; },
  err_share_neuron: (r) => ratio(r.n_recv_coact, r.n_recv_err),
  err_share_mass: (r) => ratio(r.mass_recv_coact, r.mass_recv_err),
  recv_mass_share: (r) => { const t = massTotal(r); return t > 0 ? (r.mass_recv_err + r.mass_recv_coact) / t : null; },
  input_mass_share: (r) => { const t = massTotal(r); return t > 0 ? r.mass_in / t : null; },
  root_mass_share: (r) => { const t = massTotal(r); return t > 0 ? r.mass_root / t : null; },
  hebb_neuron: (r) => { const h = ratio(r.hebb, r.hetero); return h === null ? null : 1 - h; },
  hebb_mass: (r) => { const h = ratio(r.mass_one, r.mass_two); return h === null ? null : 1 - h; },
  n_in_fired: (r) => r.n_in_fired, n_root_fired: (r) => r.n_root_fired,
  n_recv_err: (r) => r.n_recv_err, n_recv_coact: (r) => r.n_recv_coact,
  n_recv_fired: (r) => r.n_recv_err + r.n_recv_coact,
  n_recv_rootfirst: (r) => r.n_recv_rootfirst,
  root_inj_share: (r) => r.root_inj_share,
  root_outdeg: (r) => r.root_outdeg,
  mass_recv_err: (r) => r.mass_recv_err, mass_recv_coact: (r) => r.mass_recv_coact,
  mass_in: (r) => r.mass_in, mass_root: (r) => r.mass_root,
};
export const E2_QKEYS = Object.keys(E2_QUANTITIES);

export const isNum = (v) => typeof v === "number" && Number.isFinite(v);
export function stat(values) {
  const v = values.filter(isNum);
  if (!v.length) return { mean: null, se: null, n: 0 };
  const m = v.reduce((s, x) => s + x, 0) / v.length;
  if (v.length < 2) return { mean: m, se: null, n: 1 };
  const sd = Math.sqrt(v.reduce((s, x) => s + (x - m) * (x - m), 0) / (v.length - 1));
  return { mean: m, se: sd / Math.sqrt(v.length), n: v.length };
}
export const meanOf = (values) => stat(values).mean;

/** All generation rows of a run directory, shard files in sorted order. */
export async function loadRows(rawDir) {
  const rows = [];
  for (const f of readdirSync(rawDir).sort()) {
    if (!f.endsWith(".generations.jsonl.gz")) continue;
    for await (const r of readShard(join(rawDir, f))) rows.push(r);
  }
  return rows;
}

/** arm -> task -> seed -> rows sorted by gen */
export function groupRuns(rows) {
  const g = new Map();
  for (const r of rows) {
    if (!g.has(r.arm_id)) g.set(r.arm_id, new Map());
    const byTask = g.get(r.arm_id);
    if (!byTask.has(r.task)) byTask.set(r.task, new Map());
    const bySeed = byTask.get(r.task);
    if (!bySeed.has(r.evo_seed)) bySeed.set(r.evo_seed, []);
    bySeed.get(r.evo_seed).push(r);
  }
  for (const byTask of g.values()) for (const bySeed of byTask.values()) {
    for (const runRows of bySeed.values()) runRows.sort((a, b) => a.gen - b.gen);
  }
  return g;
}

/* ── replay / checkpoint re-measurement settings ───────────────────────────── */
/* The E1 defaults (formerly constants of remeasure-worker.mjs). A manifest without a
 * sweep.relearn block is an E1-style run and gets exactly these. */
export const E1_RELEARN = Object.freeze({
  checkpoints: Object.freeze([0, 1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 65, 80,
    100, 120, 140, 160, 180, 199]),
  draws: 16,
  seed_offset: 101,   // re-measurement stream seed = experiment.seed + this
});
export function relearnSettings(manifest) {
  const G = manifest.sweep.generations;
  const rl = manifest.sweep.relearn ?? E1_RELEARN;
  return { checkpoints: rl.checkpoints.filter((g) => g < G), draws: rl.draws, seed_offset: rl.seed_offset };
}
/* per-checkpoint fields beyond {gen, acc, sd} that the E2 inline measurement records;
 * copied through when present so E1 per-job files still collect to the committed shape */
const RELEARN_EXTRA = ["acc16", "sd16", "fired_share", "silent_draws", "hamming_prev", "hamming_200",
  "pop_distinct", "pop_fire_share", "ablation"];
/** relearn/<jobId>.json files -> <runDir>/relearn.json; returns the number collected. */
export function collectRelearn(runDir, manifest, jobs, settings = relearnSettings(manifest)) {
  const out = { run_id: manifest.run_id, draws: settings.draws, seed_offset: settings.seed_offset,
    checkpoints: settings.checkpoints, by_arm: {} };
  let done = 0;
  for (const j of jobs) {
    const p = join(runDir, "relearn", `${j.jobId}.json`);
    if (!existsSync(p)) continue;
    const r = JSON.parse(readFileSync(p, "utf8"));
    done++;
    const arm = (out.by_arm[r.arm_id] ??= {});
    const task = (arm[r.task] ??= {});
    task[r.evo_seed] = r.checkpoints.map((c) => {
      const o = { gen: c.gen, acc: c.acc, sd: c.sd };
      for (const k of RELEARN_EXTRA) if (c[k] !== undefined) o[k] = c[k];
      return o;
    });
  }
  writeFileSync(join(runDir, "relearn.json"), JSON.stringify(out, null, 1));
  console.log(`relearn.json: ${done}/${jobs.length} runs collected`);
  return done;
}

/* ── inference helpers (E2 decision rules) ─────────────────────────────────── */
/* two-sided 97.5 % Student t quantiles by degrees of freedom */
const T975 = { 1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912,
  7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139, 11: 2.200985, 12: 2.178813, 13: 2.160369,
  14: 2.144787, 15: 2.131450, 16: 2.119905, 17: 2.109816, 18: 2.100922, 19: 2.093024, 20: 2.085963,
  21: 2.079614, 22: 2.073873, 23: 2.068658, 24: 2.063899, 25: 2.059539, 26: 2.055529, 27: 2.051831,
  28: 2.048407, 29: 2.045230, 30: 2.042272, 31: 2.039513 };
/** 95 % t interval for the mean of paired differences (n - 1 degrees of freedom). */
export function tCI(diffs) {
  const v = diffs.filter(isNum), n = v.length;
  if (n < 2) return { md: n ? v[0] : null, se: null, n, t: null, lo: null, hi: null };
  const st = stat(v), t = T975[n - 1];
  if (!t) throw new Error(`tCI: no t quantile tabulated for df ${n - 1}`);
  return { md: st.mean, se: st.se, n, t, lo: st.mean - t * st.se, hi: st.mean + t * st.se };
}
/** Exact paired sign-flip permutation p for the mean of `diffs` (all 2^n sign assignments;
 * ties count against the observed value). alternative: two-sided | greater | less. */
export function signFlipP(diffs, { alternative = "two-sided" } = {}) {
  const v = diffs.filter(isNum), n = v.length;
  if (n === 0) return { p: null, n: 0, statistic: null, configurations: 0 };
  if (n > 20) throw new Error(`signFlipP: n = ${n} > 20`);
  const obs = v.reduce((s, x) => s + x, 0);
  const eps = 1e-12 * v.reduce((s, x) => s + Math.abs(x), 0);
  const total = 1 << n;
  let geq = 0, leq = 0, abs = 0;
  for (let mask = 0; mask < total; mask++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += ((mask >> i) & 1) ? -v[i] : v[i];
    if (s >= obs - eps) geq++;
    if (s <= obs + eps) leq++;
    if (Math.abs(s) >= Math.abs(obs) - eps) abs++;
  }
  const p = alternative === "greater" ? geq / total : alternative === "less" ? leq / total : abs / total;
  return { p, n, statistic: obs, configurations: total };
}
/* binomial probability masses for n trials at success probability p */
function binomPmf(n, p) {
  const out = new Float64Array(n + 1);
  if (p <= 0) { out[0] = 1; return out; }
  if (p >= 1) { out[n] = 1; return out; }
  const lp = Math.log(p), lq = Math.log(1 - p);
  let logC = 0;
  for (let k = 0; k <= n; k++) {
    if (k > 0) logC += Math.log(n - k + 1) - Math.log(k);
    out[k] = Math.exp(logC + k * lp + (n - k) * lq);
  }
  return out;
}
const bisect = (f, target, increasing) => {
  let lo = 0, hi = 1;
  for (let it = 0; it < 100; it++) {
    const mid = (lo + hi) / 2;
    const below = f(mid) < target;
    if (below === increasing) lo = mid; else hi = mid;
  }
  return (lo + hi) / 2;
};
/** Exact (Clopper-Pearson) interval for a binomial proportion k of n. */
export function clopperPearson(k, n, level = 0.95) {
  if (!(n >= 1) || k < 0 || k > n) throw new Error(`clopperPearson: bad k/n ${k}/${n}`);
  const a2 = (1 - level) / 2;
  const atLeast = (p) => { const pm = binomPmf(n, p); let s = 0; for (let i = k; i <= n; i++) s += pm[i]; return s; };
  const atMost = (p) => { const pm = binomPmf(n, p); let s = 0; for (let i = 0; i <= k; i++) s += pm[i]; return s; };
  const lo = k === 0 ? 0 : bisect(atLeast, a2, true);
  const hi = k === n ? 1 : bisect(atMost, a2, false);
  return { k, n, p: k / n, lo, hi, level };
}
/** Exact McNemar (binomial sign) test on discordant counts b (A only) and c (B only). */
export function mcnemarExact(b, c, { alternative = "two-sided" } = {}) {
  const n = b + c;
  if (n === 0) return { p: 1, b, c, n };
  const pm = binomPmf(n, 0.5);
  let ge = 0, le = 0;
  for (let i = 0; i <= n; i++) { if (i >= b) ge += pm[i]; if (i <= b) le += pm[i]; }
  const p = alternative === "greater" ? ge : alternative === "less" ? le
    : Math.min(1, 2 * Math.min(ge, le));
  return { p, b, c, n };
}
/** Exact two-sided (or one-sided) binomial sign test on the signs of `diffs` (zeros dropped). */
export function signTestP(diffs, { alternative = "two-sided" } = {}) {
  const v = diffs.filter(isNum);
  const pos = v.filter((x) => x > 0).length, neg = v.filter((x) => x < 0).length, zero = v.length - pos - neg;
  if (pos + neg === 0) return { p: null, n: 0, pos, neg, zero };
  return { p: mcnemarExact(pos, neg, { alternative }).p, n: pos + neg, pos, neg, zero };
}
/** Fisher-z 95 % interval for a correlation coefficient. */
export function fisherCI(rho, n) {
  if (!isNum(rho) || n < 4 || Math.abs(rho) >= 1) return null;
  const z = Math.atanh(rho), se = 1 / Math.sqrt(n - 3);
  return { lo: Math.tanh(z - 1.959964 * se), hi: Math.tanh(z + 1.959964 * se) };
}
/** |rho| detectable at 80 % power, two-sided 5 %, for n pairs (Fisher-z approximation). */
export function detectableRho(n) {
  if (n < 4) return null;
  return Math.tanh((1.959964 + 0.841621) / Math.sqrt(n - 3));
}
function ranks(a) {
  const idx = a.map((v, i) => i).sort((i, j) => a[i] - a[j]);
  const r = new Array(a.length);
  for (let s = 0; s < idx.length;) {
    let e = s;
    while (e + 1 < idx.length && a[idx[e + 1]] === a[idx[s]]) e++;
    const avg = (s + e) / 2 + 1;
    for (let q = s; q <= e; q++) r[idx[q]] = avg;
    s = e + 1;
  }
  return r;
}
/** Spearman rank correlation with average ranks for ties; pairs with a non-number dropped. */
export function spearman(x, y) {
  const xs = [], ys = [];
  for (let i = 0; i < x.length; i++) if (isNum(x[i]) && isNum(y[i])) { xs.push(x[i]); ys.push(y[i]); }
  const n = xs.length;
  if (n < 3) return { rho: null, n };
  const rx = ranks(xs), ry = ranks(ys);
  const mx = rx.reduce((s, v) => s + v, 0) / n, my = ry.reduce((s, v) => s + v, 0) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) { sxy += (rx[i] - mx) * (ry[i] - my); sxx += (rx[i] - mx) ** 2; syy += (ry[i] - my) ** 2; }
  return { rho: sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : null, n };
}
/** Holm step-down adjusted p-values (same order as the input; nulls pass through). */
export function holm(ps) {
  const idx = ps.map((p, i) => i).filter((i) => isNum(ps[i])).sort((i, j) => ps[i] - ps[j]);
  const m = idx.length, out = ps.map(() => null);
  let running = 0;
  idx.forEach((i, rank) => {
    running = Math.max(running, (m - rank) * ps[i]);
    out[i] = Math.min(1, running);
  });
  return out;
}
