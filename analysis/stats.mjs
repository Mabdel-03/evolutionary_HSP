/* Dependency-free statistics for the sweep.
 * pairedDelta mirrors the page's sweepRender statistic exactly (per-key differences,
 * md = mean, sig = md / (sd/sqrt(n))), so page and runner numbers agree by construction.
 * bootstrapCI is seeded (counter-based stream) so summary.json is deterministic. */
import { counterStream, deriveSeed64 } from "../src/core/prng.js";

export const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
export const sd = (a) => {
  const m = mean(a);
  return Math.sqrt(a.reduce((s, v) => s + (v - m) * (v - m), 0) / Math.max(1, a.length - 1));
};
export function quantile(sorted, q) {
  const i = q * (sorted.length - 1), lo = Math.floor(i), hi = Math.ceil(i);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
}

/** Paired comparison over aligned arrays a (treatment) and b (baseline); d = a - b. */
export function pairedDelta(a, b) {
  if (a.length !== b.length || a.length === 0) throw new Error("pairedDelta: length mismatch");
  const d = a.map((v, i) => v - b[i]);
  const md = mean(d), sdd = sd(d);
  return { md, sdd, n: d.length, sig: sdd > 0 ? md / (sdd / Math.sqrt(d.length)) : (md === 0 ? 0 : Infinity) };
}

/* 2^k factorial effects from per-cell paired scores.
 * cells: Map(bitmaskString -> Map(runKey -> score)) including "0000".
 * Effect of factor i = mean over runKeys of [mean(score | bit i on) - mean(score | off)],
 * computed within each runKey first (full pairing), plus 2-way interactions
 * (classical half-difference-of-differences). Returns {main: {i: {effect, ci}}, ...}. */
export function factorialEffects(cells, factorNames, { seed = 1 } = {}) {
  const masks = [...cells.keys()];
  const k = factorNames.length;
  const runKeys = [...cells.get("0".repeat(k)).keys()]
    .filter((rk) => masks.every((m) => cells.get(m).has(rk)));
  const perKey = (fn) => runKeys.map((rk) => fn((m) => cells.get(m).get(rk)));
  const bit = (m, i) => m.charCodeAt(i) === 49; // '1'
  const out = { n_runs: runKeys.length, main: {}, interactions: {} };
  for (let i = 0; i < k; i++) {
    const d = perKey((v) => {
      const on = masks.filter((m) => bit(m, i)), off = masks.filter((m) => !bit(m, i));
      return mean(on.map(v)) - mean(off.map(v));
    });
    out.main[factorNames[i]] = { effect: mean(d), ci: bootstrapCI(d, { seed }) };
  }
  for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) {
    const d = perKey((v) => {
      const grp = (bi, bj) => mean(masks.filter((m) => bit(m, i) === bi && bit(m, j) === bj).map(v));
      return ((grp(true, true) - grp(false, true)) - (grp(true, false) - grp(false, false))) / 2;
    });
    out.interactions[`${factorNames[i]}x${factorNames[j]}`] =
      { effect: mean(d), ci: bootstrapCI(d, { seed }) };
  }
  return out;
}

/** Seeded percentile bootstrap CI for the mean of paired differences. */
export function bootstrapCI(diffs, { B = 10000, seed = 20260823, level = 0.95 } = {}) {
  const u = counterStream(deriveSeed64(seed, "bootstrap", [diffs.length]));
  const n = diffs.length, means = new Float64Array(B);
  for (let b = 0; b < B; b++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += diffs[Math.floor(u() * n)];
    means[b] = s / n;
  }
  means.sort();
  const alpha = (1 - level) / 2;
  return { lo: quantile(means, alpha), hi: quantile(means, 1 - alpha) };
}
