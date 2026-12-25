/* E1/E2 aggregation: raw generation shards -> summary.json.
 *
 *   node --max-old-space-size=6144 sweep/e1/aggregate.mjs results/<run_id>
 *
 * Per (arm, task): seed-mean trajectories with standard errors at a plotting stride,
 * last-quarter per-run scores (mean over generations >= 3/4 of the run) with their
 * per-seed values, generation-0 values, and paired deltas of last-quarter accuracy against
 * the pipeline baseline and the frozen control (paired by evo seed within a task, seeded
 * percentile bootstrap). Task geometry statistics come from sweep/e1/tasks.mjs. When the
 * stage1_mode2 run's raw shards are present, every shared (arm, task, seed, generation)
 * row is compared field by field and the count of mismatches is recorded: E1 at the
 * default wedge and teacher specs is that run, re-executed with more measurement.
 *
 * The E1 code path (dense log, no relearn block in the manifest) is kept literally as it
 * was, accumulation order included: the committed E1 summary.json must be reproduced byte
 * for byte apart from `generated` (tests/e2.test.js). A manifest with the E2 keys
 * (generation_log_dense_until, relearn, reproduce_against) takes the E2 path, which adds
 * generation-addressed windows, log-spaced bins, horizon gains with t intervals and exact
 * sign-flip p, share deltas, the inline checkpoint curve, a field-by-field reproduction
 * against the reference E1 run (generations below its horizon, seeds it has), a
 * completeness check of every run against the logging schedule, and the code-hash
 * provenance check over the done markers. */
import { readFileSync, writeFileSync, readdirSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { readShard } from "../logging.mjs";
import { pairedDelta, bootstrapCI } from "../../analysis/stats.mjs";
import { normalizeSpec, taskGeometry, wedgeDeg } from "./tasks.mjs";
import { loadRows, groupRuns, stat, meanOf, isNum, movingAverage, QUANTITIES, QKEYS, E2_QUANTITIES,
  MA_WINDOW, GAIN_BASE, GAIN_MIN, TRAJ_STRIDE, tCI, signFlipP, relearnSettings, collectRelearn } from "./agg-common.mjs";
import { expandE1Jobs } from "./jobs.mjs";
import { logSchedule } from "./evolve.mjs";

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
const BASES = ["hsp_first_last_projected", "frozen"];
const BOOT_SEED = 20260901;
const ALLQ = { ...QUANTITIES, ...E2_QUANTITIES };
const ALLK = Object.keys(ALLQ);
/* share quantities whose end - at200 delta is tabulated in the E2 `shares` block */
const SHARE_KEYS = ["hf_neuron", "hf_mass", "hf_recv", "err_share_neuron", "err_share_mass", "recv_mass_share",
  "input_mass_share", "fired", "n_recv_fired", "root_inj_share", "root_outdeg", "dens", "fb_present", "align"];
const REPRO_IGNORE = ["run_id", "config_hash"];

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

/* E2: field-by-field reproduction against the reference E1 run named by
 * sweep.reproduce_against (generations below its horizon, seeds and arms it has). */
async function reproductionAgainstE1(repo, manifest, runs, RL) {
  const ref = manifest.sweep.reproduce_against;
  if (!ref) return null;
  const dir = resolve(repo, ref);
  if (!existsSync(join(dir, "manifest.resolved.json"))) return { checked: false, reference: ref, reason: "reference run not found" };
  const m1 = JSON.parse(readFileSync(join(dir, "manifest.resolved.json"), "utf8"));
  if (m1.run_id === manifest.run_id) return null;   // aggregating the reference itself
  if (!existsSync(join(dir, "raw"))) return { checked: false, reference: ref, reason: "reference raw shards absent" };
  if (m1.experiment.seed !== manifest.experiment.seed || JSON.stringify(m1.sweep.evo) !== JSON.stringify(manifest.sweep.evo)
    || JSON.stringify(m1.simulation) !== JSON.stringify(manifest.simulation)) {
    return { checked: false, reference: ref, reason: "run seed, evo or simulation block differ" };
  }
  const specs1 = m1.sweep.tasks.map(normalizeSpec), specs = manifest.sweep.tasks.map(normalizeSpec);
  const tasks = [], tasks_skipped = [];
  specs.forEach((s, i) => {
    const j = specs1.findIndex((t) => t.label === s.label);
    if (j === i && JSON.stringify(specs1[j]) === JSON.stringify(s)) tasks.push(s.label);
    else if (j >= 0) tasks_skipped.push(s.label);
  });
  const arms = [], arms_skipped = [];
  for (const arm of manifest.sweep.arms) {
    const a1 = m1.sweep.arms.find((a) => a.arm_id === arm.arm_id);
    if (!a1) continue;
    if (JSON.stringify(a1.rule) === JSON.stringify(arm.rule)) arms.push(arm.arm_id); else arms_skipped.push(arm.arm_id);
  }
  const seeds = Math.min(m1.sweep.seeds, manifest.sweep.seeds);
  const out = { checked: true, reference: ref, reference_run: m1.run_id, reference_generations: m1.sweep.generations,
    fields_ignored: REPRO_IGNORE, fields_compared: null, arms, arms_skipped, tasks, tasks_skipped, seeds,
    runs_compared: 0, runs_missing: 0, rows_compared: 0, rows_missing: 0, mismatches: 0, mismatch_fields: {},
    relearn: null };
  for (const armId of arms) for (const label of tasks) for (let seed = 0; seed < seeds; seed++) {
    const shard = join(dir, "raw", `${armId}__${label}__e${seed}.generations.jsonl.gz`);
    const mine = runs.get(armId)?.get(label)?.get(seed);
    if (!mine) continue;                          // not (yet) run here
    if (!existsSync(shard)) { out.runs_missing++; continue; }
    const byGen = new Map(mine.map((r) => [r.gen, r]));
    out.runs_compared++;
    for await (const s of readShard(shard)) {
      if (s.gen >= m1.sweep.generations) continue;
      const r = byGen.get(s.gen);
      if (!r) { out.rows_missing++; continue; }
      out.rows_compared++;
      const fields = Object.keys(s).filter((k) => !REPRO_IGNORE.includes(k));
      if (!out.fields_compared) out.fields_compared = fields;
      for (const k of fields) {
        if (r[k] !== s[k] && !(r[k] === null && s[k] === null)) {
          out.mismatches++;
          out.mismatch_fields[k] = (out.mismatch_fields[k] ?? 0) + 1;
        }
      }
    }
  }
  /* checkpoint re-measurement: our first 16 draws at the reference's checkpoints */
  const rl1Path = join(dir, "relearn.json");
  if (RL && existsSync(rl1Path)) {
    const RL1 = JSON.parse(readFileSync(rl1Path, "utf8"));
    const r = { runs_compared: 0, checkpoints_compared: 0, mismatches: 0, draws_reference: RL1.draws };
    for (const armId of arms) for (const label of tasks) for (let seed = 0; seed < seeds; seed++) {
      const a = RL.by_arm?.[armId]?.[label]?.[seed], b = RL1.by_arm?.[armId]?.[label]?.[seed];
      if (!a || !b) continue;
      r.runs_compared++;
      for (const c1 of b) {
        const c = a.find((x) => x.gen === c1.gen);
        if (!c) continue;
        const acc = RL.draws === RL1.draws ? c.acc : c.acc16, sd = RL.draws === RL1.draws ? c.sd : c.sd16;
        r.checkpoints_compared++;
        if (acc !== c1.acc || sd !== c1.sd) r.mismatches++;
      }
    }
    out.relearn = r;
  }
  return out;
}

/* E2: every run must carry exactly the logged generations of the schedule, every logged
 * row a measured champion, and every checkpoint file the manifest's checkpoint list. */
function completenessCheck(manifest, runs, RL) {
  const sw = manifest.sweep, G = sw.generations, logged = logSchedule(sw);
  const expected = [];
  for (let g = 0; g < G; g++) if (logged(g)) expected.push(g);
  const expSet = new Set(expected);
  const rl = relearnSettings(manifest);
  const out = { runs: 0, expected_rows: expected.length, missing_rows: 0, extra_rows: 0, unmeasured_rows: 0,
    checkpoint_runs: 0, checkpoint_mismatches: 0, violations: [] };
  for (const [armId, byTask] of runs) for (const [label, bySeed] of byTask) for (const [seed, rows] of bySeed) {
    out.runs++;
    const have = new Set(rows.map((r) => r.gen));
    let missing = 0, extra = 0, unmeasured = 0;
    for (const g of expected) if (!have.has(g)) missing++;
    for (const g of have) if (!expSet.has(g)) extra++;
    for (const r of rows) if (!isNum(r.champ_err) || !isNum(r.hebb)) unmeasured++;
    out.missing_rows += missing; out.extra_rows += extra; out.unmeasured_rows += unmeasured;
    if (missing || extra || unmeasured) out.violations.push(`${armId}/${label}/e${seed}: rows missing ${missing}, extra ${extra}, unmeasured ${unmeasured}`);
    const ck = RL?.by_arm?.[armId]?.[label]?.[seed];
    if (ck) {
      out.checkpoint_runs++;
      const gens = ck.map((c) => c.gen);
      if (JSON.stringify(gens) !== JSON.stringify(rl.checkpoints)) {
        out.checkpoint_mismatches++;
        out.violations.push(`${armId}/${label}/e${seed}: checkpoint generations differ from the manifest`);
      }
    }
  }
  return out;
}

/* E2: one code hash across all done markers of the run */
function provenanceCheck(runDir) {
  const doneDir = join(runDir, "done");
  if (!existsSync(doneDir)) return { done_markers: 0, code_hash: null, code_hashes: [], node_versions: [], exec_paths: [] };
  const hashes = new Map(), nodes = new Set(), execs = new Set();
  let n = 0;
  for (const f of readdirSync(doneDir)) {
    if (!f.endsWith(".json")) continue;
    const m = JSON.parse(readFileSync(join(doneDir, f), "utf8"));
    n++;
    hashes.set(m.codeHash ?? null, (hashes.get(m.codeHash ?? null) ?? 0) + 1);
    if (m.node) nodes.add(m.node);
    if (m.execPath) execs.add(m.execPath);
  }
  return { done_markers: n, code_hash: hashes.size === 1 ? [...hashes.keys()][0] : null,
    code_hashes: [...hashes.entries()].map(([h, c]) => ({ code_hash: h, jobs: c })),
    node_versions: [...nodes], exec_paths: [...execs] };
}

const nullQ = () => Object.fromEntries(QKEYS.map((q) => [q, { mean: null, se: null, n: 0, per_seed: [] }]));
const nullQ0 = () => Object.fromEntries(QKEYS.map((q) => [q, { mean: null, se: null, n: 0 }]));
const emptyCell = (E2) => ({ n_runs: 0, seeds: [], trajectory: [], final: nullQ(), gen0: nullQ0(), smoothed: [], popmean: [],
  learning: { gain: { md: null, se: null, n: 0, sig: null, ci: null, seeds_up: 0, per_seed: [] },
    start: null, end: null, t50: null, t90: null, room_used: null },
  ...(E2 ? { windows: null, bins: null, horizon: null, shares: null } : {}) });

/* generation-addressed window mean of f over a run's rows (rows sorted by gen) */
const winMean = (rows, lo, hi, f) => meanOf(rows.filter((r) => r.gen >= lo && r.gen <= hi).map(f));
/* per-seed paired statistic with all three intervals */
function pairedStat(values) {
  const v = values.filter(isNum);
  const st = stat(v);
  return { md: st.mean, se: st.se, n: st.n, sig: st.se ? st.mean / st.se : null,
    ci: v.length > 1 ? bootstrapCI(v, { seed: BOOT_SEED }) : null,
    ci_t: v.length > 1 ? (({ lo, hi, t }) => ({ lo, hi, t }))(tCI(v)) : null,
    p_exact: v.length > 0 && v.length <= 20 ? signFlipP(v).p : null,
    p_exact_greater: v.length > 0 && v.length <= 20 ? signFlipP(v, { alternative: "greater" }).p : null,
    seeds_up: v.filter((x) => x > 0).length, per_seed: values };
}
function e2Windows(G) {
  const lastFrom = Math.floor(G * 3 / 4);
  const named = [["at200", 150, 199], ["at1k", 750, 999], ["at2k", 1500, 1999], ["at5k", 3750, 4999]]
    .filter(([, , hi]) => hi < lastFrom);
  return [...named, ["end", lastFrom, G - 1]];
}
function e2BinEdges(from, G) {
  const edges = [];
  for (let i = 0; ; i++) { const e = Math.round(from * Math.pow(10, i / 10)); edges.push(e); if (e >= G) break; }
  return edges;
}

async function main() {
  const runDir = resolve(process.argv[2] || "");
  if (!runDir || !existsSync(join(runDir, "manifest.resolved.json"))) {
    throw new Error("usage: node sweep/e1/aggregate.mjs results/<run_id>");
  }
  const repo = resolve(join(runDir, "..", ".."));
  const manifest = JSON.parse(readFileSync(join(runDir, "manifest.resolved.json"), "utf8"));
  const sw = manifest.sweep;
  const E2 = sw.relearn !== undefined || sw.generation_log_dense_until !== undefined || sw.reproduce_against !== undefined;
  const rows = await loadRows(join(runDir, "raw"));
  const runs = groupRuns(rows);
  const G = sw.generations, lastFrom = Math.floor(G * 3 / 4);
  const armIds = sw.arms.map((a) => a.arm_id);
  const specs = sw.tasks.map((t, i) => ({ ...normalizeSpec(t), task_idx: i }));
  const denseUntil = sw.generation_log_dense_until ?? 0;
  const wins = E2 ? e2Windows(G) : null;
  const binEdges = E2 ? e2BinEdges(Math.max(denseUntil, 1), G) : null;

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
      if (!seeds.length) {
        by_arm[armId].by_task[s.label] = emptyCell(E2);
        finals[armId][s.label] = { seeds: [], acc: [] };
        continue;
      }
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
      const final = {}, g0 = {};
      for (const q of QKEYS) {
        final[q] = { ...stat(perSeed[q]), per_seed: perSeed[q] };
        g0[q] = stat(gen0[q]);
      }
      finals[armId][s.label] = { seeds, acc: perSeed.acc };
      const geo = tasks[s.label].geometry;
      const room = geo.line_ceiling - geo.majority;

      if (!E2) {
        /* ── the E1 path, literally as published ─────────────────────────────── */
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
        const room_used = room > 0.02 && end !== null ? (end - geo.majority) / room : null;
        by_arm[armId].by_task[s.label] = { n_runs: seeds.length, seeds, trajectory, final, gen0: g0,
          smoothed, popmean,
          learning: { gain, start, end, t50, t90, room_used } };
        continue;
      }

      /* ── the E2 path: generation-addressed ───────────────────────────────── */
      const rowsOf = (seed) => bySeed.get(seed);
      const loggedGens = [...new Set(rows.filter((r) => r.arm_id === armId && r.task === s.label).map((r) => r.gen))].sort((a, b) => a - b);
      /* dense-prefix trajectory at the plotting stride, plus the last generation */
      const gens = loggedGens.filter((g) => (g < denseUntil && g % TRAJ_STRIDE === 0) || g === G - 1);
      const atGen = (g) => seeds.map((seed) => rowsOf(seed).find((r) => r.gen === g)).filter(Boolean);
      const trajectory = gens.map((g) => {
        const at = atGen(g);
        const o = { gen: g, n: at.length };
        for (const q of ALLK) { const st = stat(at.map(ALLQ[q])); o[q] = st.mean; o[q + "_se"] = st.se; }
        return o;
      });
      /* log-spaced bins above the dense prefix: per seed the mean over the bin's logged rows */
      const bins = [];
      for (let b = 0; b + 1 < binEdges.length; b++) {
        const lo = binEdges[b], hi = Math.min(binEdges[b + 1] - 1, G - 1);
        if (hi < lo) continue;
        const o = { gen_lo: lo, gen_hi: hi, gen: Math.round(Math.sqrt(lo * hi)),
          n_rows: rowsOf(seeds[0]).filter((r) => r.gen >= lo && r.gen <= hi).length };
        if (!o.n_rows) continue;
        for (const q of ALLK) {
          const ps = seeds.map((seed) => winMean(rowsOf(seed), lo, hi, ALLQ[q]));
          const st = stat(ps); o[q] = st.mean; o[q + "_se"] = st.se;
        }
        bins.push(o);
      }
      /* smoothed learnability over LOGGED ROWS (21 rows: 21 generations in the dense prefix,
       * 21 x stride above it) and the population mean, both at the trajectory generations */
      const series = seeds.map((seed) => rowsOf(seed).map((r) => 1 - r.champ_err));
      const smoothSeeds = series.map((a) => movingAverage(a, MA_WINDOW));
      const rowIndex = new Map(loggedGens.map((g, i) => [g, i]));
      const smoothed = gens.map((g) => {
        const i = rowIndex.get(g);
        const st = stat(smoothSeeds.map((a) => a[i]).filter(isNum));
        return { gen: g, acc: st.mean, acc_se: st.se };
      });
      const popmean = [...gens, ...bins.map((b) => b.gen)].map((g) => {
        const isBin = !rowIndex.has(g);
        const vals = isBin
          ? seeds.map((seed) => { const bb = bins.find((x) => x.gen === g); return winMean(rowsOf(seed), bb.gen_lo, bb.gen_hi, (r) => 1 - r.mean_fit); })
          : atGen(g).map((r) => 1 - r.mean_fit);
        const st = stat(vals);
        return { gen: g, acc: st.mean, acc_se: st.se, binned: isBin };
      });
      /* windows */
      const windows = {};
      for (const [name, lo, hi] of wins) {
        const o = { lo, hi, n_rows: rowsOf(seeds[0]).filter((r) => r.gen >= lo && r.gen <= hi).length };
        for (const q of ALLK) { const ps = seeds.map((seed) => winMean(rowsOf(seed), lo, hi, ALLQ[q])); o[q] = { ...stat(ps), per_seed: ps }; }
        windows[name] = o;
      }
      /* learning (E1 semantics, generation-addressed): gain from gens 1..10 to the last quarter */
      const gains = seeds.map((seed) => {
        const a = winMean(rowsOf(seed), lastFrom, G - 1, (r) => 1 - r.champ_err), b = winMean(rowsOf(seed), GAIN_BASE[0], GAIN_BASE[1], (r) => 1 - r.champ_err);
        return isNum(a) && isNum(b) ? a - b : null;
      });
      const gain = pairedStat(gains);
      const start = meanOf(seeds.map((seed) => winMean(rowsOf(seed), GAIN_BASE[0], GAIN_BASE[1], (r) => 1 - r.champ_err)));
      const end = meanOf(seeds.map((seed) => winMean(rowsOf(seed), lastFrom, G - 1, (r) => 1 - r.champ_err)));
      const room_used = room > 0.02 && end !== null ? (end - geo.majority) / room : null;
      /* horizon: from the at200 window to the end window */
      const w200 = windows.at200, wend = windows.end;
      const perSeedDelta = (q) => seeds.map((_, i) => (w200 && isNum(wend[q].per_seed[i]) && isNum(w200[q].per_seed[i])) ? wend[q].per_seed[i] - w200[q].per_seed[i] : null);
      const roomAngle = geo.angle_ceiling - geo.majority;
      const horizon = {
        gain_200_end: pairedStat(perSeedDelta("acc")),
        gain_200_end_pop: pairedStat(perSeedDelta("fit")),
        above_majority_end: pairedStat(wend.acc.per_seed.map((v) => (isNum(v) ? v - geo.majority : null))),
        above_majority_200: w200 ? pairedStat(w200.acc.per_seed.map((v) => (isNum(v) ? v - geo.majority : null))) : null,
        room_used_line: room > 0.02 && isNum(wend.acc.mean) ? (wend.acc.mean - geo.majority) / room : null,
        room_used_angle: roomAngle > 0.02 && isNum(wend.acc.mean) ? (wend.acc.mean - geo.majority) / roomAngle : null,
      };
      const shares = {};
      for (const q of SHARE_KEYS) shares[q] = { delta_200_end: pairedStat(perSeedDelta(q)) };
      by_arm[armId].by_task[s.label] = { n_runs: seeds.length, seeds, trajectory, bins, final, gen0: g0, smoothed, popmean,
        learning: { gain, start, end, t50: null, t90: null, room_used,
          note: "E2: timing comes from horizon.mjs (checkpoint curve); t50/t90 are not defined on a strided log" },
        windows, horizon, shares };
    }
  }

  /* frozen-referenced gains: the same per-seed gain minus frozen's, paired by seed */
  if (armIds.includes("frozen")) {
    for (const armId of armIds) {
      if (armId === "frozen") continue;
      for (const s of specs) {
        const cell = by_arm[armId].by_task[s.label], fcell = by_arm.frozen.by_task[s.label];
        const a = cell.learning.gain;
        const f = fcell.learning.gain;
        const d = a.per_seed.map((v, i) => (isNum(v) && isNum(f.per_seed[i])) ? v - f.per_seed[i] : null).filter(isNum);
        if (d.length > 1) {
          const st = stat(d);
          a.vs_frozen = { md: st.mean, se: st.se, n: st.n, ci: bootstrapCI(d, { seed: BOOT_SEED }) };
        }
        if (E2 && cell.horizon && fcell.horizon) {
          for (const k of ["gain_200_end", "gain_200_end_pop"]) {
            const x = cell.horizon[k].per_seed, y = fcell.horizon[k].per_seed;
            const dd = cell.seeds.map((seed, i) => { const j = fcell.seeds.indexOf(seed); return j >= 0 && isNum(x[i]) && isNum(y[j]) ? x[i] - y[j] : null; });
            cell.horizon[k].vs_frozen = pairedStat(dd);
          }
        }
      }
    }
  }

  /* replay-based or inline checkpoint re-measurement (relearn.json), when present. An E2
   * run writes relearn.json only when the orchestrator drains, so an interim aggregation
   * collects the per-job files itself (cheap, and idempotent on a finished run). */
  let relearn_meta = null, RL = null;
  {
    const p = join(runDir, "relearn.json");
    if (E2 && existsSync(join(runDir, "relearn"))) collectRelearn(runDir, manifest, expandE1Jobs(manifest), relearnSettings(manifest));
    if (existsSync(p)) {
      RL = JSON.parse(readFileSync(p, "utf8"));
      relearn_meta = { draws: RL.draws, seed_offset: RL.seed_offset, checkpoints: RL.checkpoints, runs: 0 };
      for (const armId of armIds) {
        for (const s of specs) {
          const bySeedRL = RL.by_arm?.[armId]?.[s.label];
          if (!bySeedRL) continue;
          const seedsRL = Object.keys(bySeedRL).map(Number).sort((a, b) => a - b);
          relearn_meta.runs += seedsRL.length;
          const gensRL = RL.checkpoints;
          const acc = [], se = [], sd_within = [];
          const e2 = E2 ? { fired_share: [], silent_seeds: [], pop_fire_share: [], pop_distinct: [], hamming_prev: [], hamming_200: [],
            ablation_own: [], ablation_no_one: [], ablation_no_two: [] } : null;
          gensRL.forEach((g, i) => {
            const at = seedsRL.map((sd2) => bySeedRL[sd2][i]).filter((c) => c && c.gen === g);
            const st = stat(at.map((c) => c.acc));
            acc.push(st.mean); se.push(st.se);
            sd_within.push(stat(at.map((c) => c.sd)).mean);
            if (e2) {
              e2.fired_share.push(stat(at.map((c) => c.fired_share)).mean);
              e2.silent_seeds.push(at.filter((c) => c.fired_share === 0).length);
              e2.pop_fire_share.push(stat(at.map((c) => c.pop_fire_share)).mean);
              e2.pop_distinct.push(stat(at.map((c) => c.pop_distinct)).mean);
              e2.hamming_prev.push(stat(at.map((c) => c.hamming_prev)).mean);
              e2.hamming_200.push(stat(at.map((c) => c.hamming_200)).mean);
              for (const v of ["own", "no_one", "no_two"]) e2["ablation_" + v].push(stat(at.map((c) => c.ablation?.[v]?.acc)).mean);
            }
          });
          const cell = by_arm[armId].by_task[s.label];
          if (cell) cell.relearn = { gens: gensRL, n_seeds: seedsRL.length, acc, se, sd_within, ...(e2 || {}) };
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
  if (E2) {
    summary.e2 = true;
    summary.log_dense_until = denseUntil;
    summary.quantities_e2 = Object.keys(E2_QUANTITIES);
    summary.windows = Object.fromEntries(wins.map(([n, lo, hi]) => [n, { lo, hi }]));
    summary.bin_edges = binEdges;
    summary.share_keys = SHARE_KEYS;
    summary.decision_rule = "present iff ci_t (95 % t interval, n-1 df) excludes 0 and |md| >= 0.03; p_exact = exact paired sign-flip; ci = percentile bootstrap kept for continuity with E1";
    summary.completeness = completenessCheck(manifest, runs, RL);
    if (summary.completeness.violations.length) {
      throw new Error(`E2 completeness violations (${summary.completeness.violations.length}):\n  ` + summary.completeness.violations.slice(0, 10).join("\n  "));
    }
    summary.provenance = provenanceCheck(runDir);
    if (summary.provenance.done_markers && summary.provenance.code_hash === null) {
      throw new Error(`done markers carry more than one code hash: ${JSON.stringify(summary.provenance.code_hashes)}`);
    }
    summary.reproduction_e1 = await reproductionAgainstE1(repo, manifest, runs, RL);
  }
  writeFileSync(join(runDir, "summary.json"), JSON.stringify(summary, null, 1));
  const done = armIds.reduce((c, a) => c + specs.reduce((d, s) => d + by_arm[a].by_task[s.label].n_runs, 0), 0);
  console.log(`rows ${rows.length}; runs ${done}/${armIds.length * specs.length * sw.seeds}; ` +
    `reproduction: ${reproduction.checked ? `${reproduction.rows_compared} rows, ${reproduction.mismatches} mismatches` : reproduction.reason}`);
  if (E2 && summary.reproduction_e1) {
    const r = summary.reproduction_e1;
    console.log(`reproduction vs E1: ${r.checked ? `${r.runs_compared} runs, ${r.rows_compared} rows, ${r.mismatches} mismatches` + (r.relearn ? `; checkpoints ${r.relearn.checkpoints_compared}, ${r.relearn.mismatches} mismatches` : "") : r.reason}`);
  }
  if (E2) console.log(`completeness: ${summary.completeness.runs} runs, 0 violations; code hash ${summary.provenance.code_hash} over ${summary.provenance.done_markers} done markers`);
  console.log(`wrote ${join(runDir, "summary.json")}`);
}

main().catch((e) => { console.error(e); process.exit(1); });
