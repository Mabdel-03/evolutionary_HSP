/* E1 aggregation: raw generation shards -> summary.json.
 *
 *   node sweep/e1/aggregate.mjs results/<run_id>
 *
 * Per (arm, task): seed-mean trajectories with standard errors at a plotting stride,
 * last-quarter per-run scores (mean over generations >= 3/4 of the run) with their
 * per-seed values, generation-0 values, and paired deltas of last-quarter accuracy against
 * the pipeline baseline and the frozen control (paired by evo seed within a task, seeded
 * percentile bootstrap). Task geometry statistics come from sweep/e1/tasks.mjs. When the
 * stage1_mode2 run's raw shards are present, every shared (arm, task, seed, generation)
 * row is compared field by field and the count of mismatches is recorded: E1 at the
 * default wedge and teacher specs is that run, re-executed with more measurement. */
import { readFileSync, writeFileSync, readdirSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { readShard } from "../logging.mjs";
import { pairedDelta, bootstrapCI } from "../../analysis/stats.mjs";
import { normalizeSpec, taskGeometry, wedgeDeg } from "./tasks.mjs";

/* Learning-across-generations quantification (added with the figure redesign):
 * the estimand is learnability L(g), the expected fresh-task fresh-lifetime held-out
 * accuracy of the generation-g champion. Estimators: a centered 21-generation moving
 * average of the per-generation single draws (per seed, then averaged, with the
 * between-seed SE of the smoothed values as the uncertainty); the replay-based
 * re-measurement (relearn.json, sweep/e1/remeasure.mjs: 16 fresh lifetimes at 23
 * checkpoint generations, paired across rules); and the population-mean selection
 * accuracy (1 - mean_fit) as evolution's own objective. Scalars per (arm, task):
 * gain = mean(gens 150..199) - mean(gens 1..10) per seed (never anchored on the
 * single gen-0 draw), with seed-bootstrap CI and a frozen-referenced twin; timing
 * t50/t90 = first generation at which the smoothed seed-mean covers 50%/90% of the
 * gain; room_used = (end - majority) / (best_line - majority) where the denominator
 * is positive. */
const MA_WINDOW = 21;
const GAIN_BASE = [1, 10];      // generations averaged for the start level
const GAIN_MIN = 0.03;          // below 3 pp, timing is not meaningful

function movingAverage(series, window) {
  const h = Math.floor(window / 2), n = series.length, out = new Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0, c = 0;
    for (let j = Math.max(0, i - h); j <= Math.min(n - 1, i + h); j++) { s += series[j]; c++; }
    out[i] = s / c;
  }
  return out;
}

const TRAJ_STRIDE = 5;
const BASES = ["hsp_first_last_projected", "frozen"];
const BOOT_SEED = 20260901;
/* per-row derived quantities (null when undefined) */
const ratio = (a, b) => (a + b > 0 ? b / (a + b) : null);
const QUANTITIES = {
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
const QKEYS = Object.keys(QUANTITIES);

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
function stat(values) {
  const v = values.filter(isNum);
  if (!v.length) return { mean: null, se: null, n: 0 };
  const m = v.reduce((s, x) => s + x, 0) / v.length;
  if (v.length < 2) return { mean: m, se: null, n: 1 };
  const sd = Math.sqrt(v.reduce((s, x) => s + (x - m) * (x - m), 0) / (v.length - 1));
  return { mean: m, se: sd / Math.sqrt(v.length), n: v.length };
}
const meanOf = (values) => stat(values).mean;

async function loadRows(rawDir) {
  const rows = [];
  for (const f of readdirSync(rawDir).sort()) {
    if (!f.endsWith(".generations.jsonl.gz")) continue;
    for await (const r of readShard(join(rawDir, f))) rows.push(r);
  }
  return rows;
}

function groupRuns(rows) {
  /* arm -> task -> seed -> rows sorted by gen */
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

async function reproductionCheck(repo, manifest, runs) {
  const hits = readdirSync(join(repo, "results")).filter((d) => /^\d{8}_stage1_mode2_[0-9a-f]{16}$/.test(d));
  if (hits.length !== 1) return { checked: false, reason: "stage1_mode2 run not found" };
  const dir = join(repo, "results", hits[0]);
  if (!existsSync(join(dir, "raw"))) return { checked: false, reason: "stage1_mode2 raw shards absent" };
  const m2 = JSON.parse(readFileSync(join(dir, "manifest.resolved.json"), "utf8"));
  const sameSeed = m2.experiment.seed === manifest.experiment.seed;
  const sameEvo = JSON.stringify(m2.sweep.evo) === JSON.stringify(manifest.sweep.evo);
  if (!sameSeed || !sameEvo) return { checked: false, reason: "run seed or evo block differ" };
  /* E1 task index i at the family default is stage1_mode2's family i */
  const pairs = [];
  manifest.sweep.tasks.forEach((t, i) => {
    const s = normalizeSpec(t), fam = m2.simulation.task_families[i];
    const isDefault = (s.family === "wedge" && s.wedge[0] === 1 && s.wedge[1] === 3)
      || (s.family === "nwedge" && s.wedge[0] === 1 && s.wedge[1] === 3 && s.noise === 0.15)
      || ["half", "teacher", "xor"].includes(s.family);
    if (fam === s.family && isDefault) pairs.push({ label: s.label, family: fam });
  });
  const out = { checked: true, source_run: hits[0], tasks: pairs.map((p) => p.label), arms: [],
    rows_compared: 0, mismatches: 0, runs_compared: 0, final_acc_check: {} };
  const perArmScores = new Map();   // arm -> per-run stride-5 last-quarter accuracies (for final_acc)
  for (const arm of manifest.sweep.arms) {
    const armId = arm.arm_id;
    if (!m2.sweep.arms.some((a) => a.arm_id === armId)) continue;
    out.arms.push(armId);
    for (const { label, family } of pairs) {
      for (let seed = 0; seed < Math.min(m2.sweep.seeds, manifest.sweep.seeds); seed++) {
        const shard = join(dir, "raw", `${armId}__${family}__e${seed}.generations.jsonl.gz`);
        const mine = runs.get(armId)?.get(label)?.get(seed);
        if (!existsSync(shard) || !mine) continue;
        const byGen = new Map(mine.map((r) => [r.gen, r]));
        out.runs_compared++;
        const lastQ = [];
        for await (const s of readShard(shard)) {
          const r = byGen.get(s.gen);
          if (!r) continue;
          out.rows_compared++;
          for (const k of ["champ_fit", "champ_err", "mean_fit", "dens"]) {
            if (r[k] !== s[k]) out.mismatches++;
          }
          if (s.gen >= Math.floor(m2.sweep.generations * 3 / 4)) lastQ.push(1 - r.champ_err);
        }
        if (lastQ.length) {
          if (!perArmScores.has(armId)) perArmScores.set(armId, []);
          perArmScores.get(armId).push(meanOf(lastQ));
        }
      }
    }
  }
  /* the published per-arm score is the mean over (seed, family) runs of the last-quarter
   * champion accuracy at the logged generations */
  const summary2 = existsSync(join(dir, "summary.json")) ? JSON.parse(readFileSync(join(dir, "summary.json"), "utf8")) : null;
  const arms2 = summary2?.mode2?.arms ?? null;
  for (const [armId, scores] of perArmScores) {
    const stored = arms2?.[armId]?.final_acc;
    const mine = meanOf(scores);
    out.final_acc_check[armId] = { e1: mine, stored: stored ?? null, n_runs: scores.length,
      agree: isNum(stored) ? Math.abs(stored - mine) < 1e-9 : null };
  }
  return out;
}

async function main() {
  const runDir = resolve(process.argv[2] || "");
  if (!runDir || !existsSync(join(runDir, "manifest.resolved.json"))) {
    throw new Error("usage: node sweep/e1/aggregate.mjs results/<run_id>");
  }
  const repo = resolve(join(runDir, "..", ".."));
  const manifest = JSON.parse(readFileSync(join(runDir, "manifest.resolved.json"), "utf8"));
  const sw = manifest.sweep;
  const rows = await loadRows(join(runDir, "raw"));
  const runs = groupRuns(rows);
  const G = sw.generations, lastFrom = Math.floor(G * 3 / 4);
  const armIds = sw.arms.map((a) => a.arm_id);
  const specs = sw.tasks.map((t, i) => ({ ...normalizeSpec(t), task_idx: i }));

  const tasks = {};
  for (const s of specs) {
    tasks[s.label] = { family: s.family, wedge: s.wedge ?? null, wedge_deg: s.wedge ? wedgeDeg(s) : null,
      noise: s.noise ?? null, task_idx: s.task_idx, geometry: taskGeometry(s) };
  }

  const by_arm = {};
  const finals = {};   // arm -> task -> {q: per-seed array aligned to seeds}
  for (const armId of armIds) {
    by_arm[armId] = { rule_id: sw.arms.find((a) => a.arm_id === armId).rule.id, by_task: {} };
    finals[armId] = {};
    for (const s of specs) {
      const bySeed = runs.get(armId)?.get(s.label) ?? new Map();
      const seeds = [...bySeed.keys()].sort((a, b) => a - b);
      const perSeed = Object.fromEntries(QKEYS.map((q) => [q, []]));
      const gen0 = Object.fromEntries(QKEYS.map((q) => [q, []]));
      for (const seed of seeds) {
        const rr = bySeed.get(seed);
        for (const q of QKEYS) {
          const f = QUANTITIES[q];
          perSeed[q].push(meanOf(rr.filter((r) => r.gen >= lastFrom).map(f)));
          gen0[q].push(rr.length && rr[0].gen === 0 ? f(rr[0]) : null);
        }
      }
      /* full per-seed accuracy series (stride 1) for the smoothed estimator */
      const series = seeds.map((seed) => bySeed.get(seed).map((r) => 1 - r.champ_err));
      const smoothSeeds = series.map((a) => movingAverage(a, MA_WINDOW));
      const popSeries = seeds.map((seed) => bySeed.get(seed).map((r) => 1 - r.mean_fit));
      const gens = [...new Set(rows.filter((r) => r.arm_id === armId && r.task === s.label).map((r) => r.gen))]
        .sort((a, b) => a - b).filter((g) => g % TRAJ_STRIDE === 0 || g === G - 1);
      const trajectory = gens.map((g) => {
        const at = seeds.map((seed) => bySeed.get(seed).find((r) => r.gen === g)).filter(Boolean);
        const o = { gen: g, n: at.length };
        for (const q of QKEYS) {
          const st = stat(at.map(QUANTITIES[q]));
          o[q] = st.mean; o[q + "_se"] = st.se;
        }
        return o;
      });
      const final = {}, g0 = {};
      for (const q of QKEYS) {
        final[q] = { ...stat(perSeed[q]), per_seed: perSeed[q] };
        g0[q] = stat(gen0[q]);
      }
      /* smoothed learnability and population-mean trajectories at the plotting stride */
      const smoothed = gens.map((g) => {
        const at = smoothSeeds.map((a) => a[g]).filter(isNum);
        const st = stat(at);
        return { gen: g, acc: st.mean, acc_se: st.se };
      });
      const popmean = gens.map((g) => {
        const st = stat(popSeries.map((a) => a[g]));
        return { gen: g, acc: st.mean, acc_se: st.se };
      });
      /* gain, timing, room */
      const win = (a, lo, hi) => { const v = a.slice(lo, hi + 1).filter(isNum); return v.length ? v.reduce((x, y) => x + y, 0) / v.length : null; };
      const gains = series.map((a) => win(a, G - Math.floor(G / 4), G - 1) - win(a, GAIN_BASE[0], GAIN_BASE[1]));
      const gstat = stat(gains);
      const gain = { md: gstat.mean, se: gstat.se, n: gstat.n,
        sig: gstat.se ? gstat.mean / gstat.se : null,
        ci: gains.length > 1 ? bootstrapCI(gains, { seed: BOOT_SEED }) : null,
        seeds_up: gains.filter((v) => v > 0).length, per_seed: gains };
      const meanSeries = series[0].map((_, g) => stat(series.map((a) => a[g])).mean);
      const meanSmooth = movingAverage(meanSeries, MA_WINDOW);
      const start = win(meanSeries, GAIN_BASE[0], GAIN_BASE[1]);
      const end = win(meanSeries, G - Math.floor(G / 4), G - 1);
      let t50 = null, t90 = null;
      if (end - start >= GAIN_MIN && gain.ci && gain.ci.lo > 0) {
        for (let g = 0; g < G; g++) {
          if (t50 === null && meanSmooth[g] >= start + 0.5 * (end - start)) t50 = g;
          if (t90 === null && meanSmooth[g] >= start + 0.9 * (end - start)) { t90 = g; break; }
        }
      }
      const geo = tasks[s.label].geometry;
      const room = geo.line_ceiling - geo.majority;
      const room_used = room > 0.02 && end !== null ? (end - geo.majority) / room : null;
      by_arm[armId].by_task[s.label] = { n_runs: seeds.length, seeds, trajectory, final, gen0: g0,
        smoothed, popmean,
        learning: { gain, start, end, t50, t90, room_used } };
      finals[armId][s.label] = { seeds, acc: perSeed.acc };
    }
  }

  /* frozen-referenced gains: the same per-seed gain minus frozen's, paired by seed */
  if (armIds.includes("frozen")) {
    for (const armId of armIds) {
      if (armId === "frozen") continue;
      for (const s of specs) {
        const a = by_arm[armId].by_task[s.label].learning.gain;
        const f = by_arm.frozen.by_task[s.label].learning.gain;
        const d = a.per_seed.map((v, i) => (isNum(v) && isNum(f.per_seed[i])) ? v - f.per_seed[i] : null).filter(isNum);
        if (d.length > 1) {
          const st = stat(d);
          a.vs_frozen = { md: st.mean, se: st.se, n: st.n, ci: bootstrapCI(d, { seed: BOOT_SEED }) };
        }
      }
    }
  }

  /* replay-based re-measurement (sweep/e1/remeasure.mjs), when present */
  let relearn_meta = null;
  {
    const p = join(runDir, "relearn.json");
    if (existsSync(p)) {
      const RL = JSON.parse(readFileSync(p, "utf8"));
      relearn_meta = { draws: RL.draws, seed_offset: RL.seed_offset, checkpoints: RL.checkpoints, runs: 0 };
      for (const armId of armIds) {
        for (const s of specs) {
          const bySeedRL = RL.by_arm?.[armId]?.[s.label];
          if (!bySeedRL) continue;
          const seedsRL = Object.keys(bySeedRL).map(Number).sort((a, b) => a - b);
          relearn_meta.runs += seedsRL.length;
          const gensRL = RL.checkpoints;
          const acc = [], se = [], sd_within = [];
          gensRL.forEach((g, i) => {
            const at = seedsRL.map((sd2) => bySeedRL[sd2][i]).filter((c) => c && c.gen === g);
            const st = stat(at.map((c) => c.acc));
            acc.push(st.mean); se.push(st.se);
            sd_within.push(stat(at.map((c) => c.sd)).mean);
          });
          by_arm[armId].by_task[s.label].relearn = { gens: gensRL, n_seeds: seedsRL.length, acc, se, sd_within };
        }
      }
    }
  }

  /* paired deltas of last-quarter accuracy, by seed within task, then pooled */
  const paired = {}, paired_pooled = {};
  for (const base of BASES) {
    if (!armIds.includes(base)) continue;
    paired_pooled[base] = {};
    const pooledA = {}, pooledB = {};
    for (const s of specs) {
      paired[s.label] ??= {};
      paired[s.label][base] = {};
      const fb = finals[base][s.label];
      for (const armId of armIds) {
        if (armId === base) continue;
        const fa = finals[armId][s.label];
        const a = [], b = [];
        fa.seeds.forEach((seed, i) => {
          const j = fb.seeds.indexOf(seed);
          if (j >= 0 && isNum(fa.acc[i]) && isNum(fb.acc[j])) { a.push(fa.acc[i]); b.push(fb.acc[j]); }
        });
        if (a.length < 2) continue;
        const d = pairedDelta(a, b);
        paired[s.label][base][armId] = { ...d, ci: bootstrapCI(a.map((v, i) => v - b[i]), { seed: BOOT_SEED }) };
        (pooledA[armId] ??= []).push(...a); (pooledB[armId] ??= []).push(...b);
      }
    }
    for (const armId of Object.keys(pooledA)) {
      const a = pooledA[armId], b = pooledB[armId];
      const d = pairedDelta(a, b);
      paired_pooled[base][armId] = { ...d, ci: bootstrapCI(a.map((v, i) => v - b[i]), { seed: BOOT_SEED }) };
    }
  }

  const reproduction = await reproductionCheck(repo, manifest, runs);

  const summary = { run_id: manifest.run_id, generated: new Date().toISOString(), n_rows: rows.length,
    generations: G, seeds: sw.seeds, log_stride: sw.generation_log_stride ?? 1,
    last_quarter_from: lastFrom, traj_stride: TRAJ_STRIDE, quantities: QKEYS,
    arms: armIds, task_order: specs.map((s) => s.label), tasks, by_arm, paired, paired_pooled,
    reproduction, relearn: relearn_meta,
    learning_def: { ma_window: MA_WINDOW, gain_base_gens: GAIN_BASE, last_quarter_from: lastFrom } };
  writeFileSync(join(runDir, "summary.json"), JSON.stringify(summary, null, 1));
  const done = armIds.reduce((c, a) => c + specs.reduce((d, s) => d + by_arm[a].by_task[s.label].n_runs, 0), 0);
  console.log(`rows ${rows.length}; runs ${done}/${armIds.length * specs.length * sw.seeds}; ` +
    `reproduction: ${reproduction.checked ? `${reproduction.rows_compared} rows, ${reproduction.mismatches} mismatches` : reproduction.reason}`);
  console.log(`wrote ${join(runDir, "summary.json")}`);
}

main().catch((e) => { console.error(e); process.exit(1); });
