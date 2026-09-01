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
      by_arm[armId].by_task[s.label] = { n_runs: seeds.length, seeds, trajectory, final, gen0: g0 };
      finals[armId][s.label] = { seeds, acc: perSeed.acc };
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
    reproduction };
  writeFileSync(join(runDir, "summary.json"), JSON.stringify(summary, null, 1));
  const done = armIds.reduce((c, a) => c + specs.reduce((d, s) => d + by_arm[a].by_task[s.label].n_runs, 0), 0);
  console.log(`rows ${rows.length}; runs ${done}/${armIds.length * specs.length * sw.seeds}; ` +
    `reproduction: ${reproduction.checked ? `${reproduction.rows_compared} rows, ${reproduction.mismatches} mismatches` : reproduction.reason}`);
  console.log(`wrote ${join(runDir, "summary.json")}`);
}

main().catch((e) => { console.error(e); process.exit(1); });
