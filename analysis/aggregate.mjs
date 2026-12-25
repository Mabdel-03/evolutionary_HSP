/* Aggregates a run's lifetimes shards into results/<run_id>/summary.json.
 *
 *   node analysis/aggregate.mjs results/<run_id> [--baseline hsp_first_last_projected]
 *
 * Per arm: mean held-out accuracy (1 - err) per checkpoint with a seeded bootstrap CI,
 * AULC over the checkpoint schedule, diagnostics. Paired blocks: every arm vs the
 * baseline arms, paired per (mask_idx, seed_idx, task_idx) lifetime key, with the
 * page-identical paired sigma and a bootstrap CI. */
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { readShard } from "../sweep/logging.mjs";
import { mean, pairedDelta, bootstrapCI } from "./stats.mjs";

export async function loadLifetimes(runDir) {
  const rawDir = join(runDir, "raw");
  const rows = [];
  for (const f of readdirSync(rawDir)) {
    if (!f.endsWith(".lifetimes.jsonl.gz")) continue;
    for await (const row of readShard(join(rawDir, f))) rows.push(row);
  }
  return rows;
}

export function summarize(rows, manifest, { baselines = ["hsp_first_last_projected", "hsp_first_last", "frozen"] } = {}) {
  const seed = manifest?.experiment?.seed ?? 1;
  const byArm = new Map();
  for (const r of rows) {
    if (!byArm.has(r.arm_id)) byArm.set(r.arm_id, []);
    byArm.get(r.arm_id).push(r);
  }
  const key = (r) => `${r.mask_idx}/${r.seed_idx}/${r.task_idx}`;
  const arms = {};
  for (const [armId, list] of byArm) {
    const ok = list.filter((r) => !r.diverged);
    const ckN = ok[0]?.checkpoints?.length ?? 0;
    const checkpoints = [];
    for (let c = 0; c < ckN; c++) {
      const accs = ok.map((r) => 1 - r.checkpoints[c].err);
      const losses = ok.map((r) => r.checkpoints[c].loss);
      checkpoints.push({ n: ok[0].checkpoints[c].n, acc: mean(accs),
        acc_ci: bootstrapCI(accs.map((a) => a - mean(accs)), { seed }),
        loss: mean(losses) });
    }
    // AULC: trapezoid over sample counts, normalized to the full span
    let aulc = 0;
    if (ckN > 1) {
      const xs = checkpoints.map((c) => c.n), ys = checkpoints.map((c) => c.acc);
      for (let i = 1; i < xs.length; i++) aulc += (ys[i] + ys[i - 1]) / 2 * (xs[i] - xs[i - 1]);
      aulc /= xs[xs.length - 1] - xs[0];
    }
    arms[armId] = {
      rule_id: ok[0]?.rule_id, n_lifetimes: list.length, diverged: list.length - ok.length,
      checkpoints, aulc,
      final_acc: checkpoints[ckN - 1]?.acc,
      align: mean(ok.map((r) => r.align).filter((v) => v !== null && v !== undefined)),
      sign_agree: mean(ok.map((r) => r.sign_agree).filter((v) => v != null)) || null,
      root_injection_rate: mean(ok.map((r) => r.diag ? r.diag.rootInjections / (r.diag.steps ?? 1) : NaN).filter((v) => !isNaN(v))) || null,
      clip_rate: mean(ok.map((r) => r.diag ? r.diag.clippedSamples / (r.diag.steps ?? 1) : NaN).filter((v) => !isNaN(v))) || null,
      w_mass: mean(ok.map((r) => r.w_mass ?? 0)),
      w_min_overall: ok.length ? Math.min(...ok.map((r) => r.w_min ?? 0)) : null,
      /* Spec §59.10. `mixed_column_arms` counts lifetimes whose genome was NOT
       * column-uniform: it must be 0 for a Dale arm and > 0 for a free-sign one. */
      dale: {
        enabled: !!ok[0]?.dale,
        all_columns_uniform: ok.every((r) => r.cols_uniform !== false),
        mixed_column_arms: ok.filter((r) => r.cols_uniform === false).length,
        signs_logged: ok[0]?.dale ? ok.every((r) => Array.isArray(r.dale_signs)) : null,
        exc_frac: mean(ok.map((r) => r.exc_frac).filter((v) => v != null)),
        floor_hits_exc: mean(ok.map((r) => r.diag?.projectedToZeroExc).filter((v) => v != null)),
        floor_hits_inh: mean(ok.map((r) => r.diag?.projectedToZeroInh).filter((v) => v != null)),
        projected_mass: mean(ok.map((r) => r.diag?.projectedMass).filter((v) => v != null)),
        w_mass_exc: mean(ok.map((r) => r.diag?.wMassExcSum).filter((v) => v != null)),
        w_mass_inh: mean(ok.map((r) => r.diag?.wMassInhSum).filter((v) => v != null)),
      },
    };
  }
  const paired = {};
  for (const base of baselines) {
    const baseRows = new Map((byArm.get(base) ?? []).filter((r) => !r.diverged).map((r) => [key(r), r]));
    if (!baseRows.size) continue;
    paired[base] = {};
    for (const [armId, list] of byArm) {
      if (armId === base) continue;
      const pairsA = [], pairsB = [];
      for (const r of list) {
        if (r.diverged) continue;
        const b = baseRows.get(key(r));
        if (!b) continue;
        pairsA.push(1 - r.final_err);
        pairsB.push(1 - b.final_err);
      }
      if (pairsA.length < 2) continue;
      const pd = pairedDelta(pairsA, pairsB);
      const ci = bootstrapCI(pairsA.map((v, i) => v - pairsB[i]), { seed });
      paired[base][armId] = { ...pd, ci };
    }
  }
  return { arms, paired };
}

export async function loadShardsBySuffix(runDir, suffix) {
  const rawDir = join(runDir, "raw");
  const rows = [];
  for (const f of readdirSync(rawDir)) {
    if (!f.endsWith(suffix)) continue;
    for await (const row of readShard(join(rawDir, f))) rows.push(row);
  }
  return rows;
}

/* Spec §59.10 champion-level Dale diagnostics.
 *
 * ROOT=2, OUT=3 by §1.2. `fb` is the sign of the instructive synapse OUT<-ROOT; under Dale
 * that sign is no longer a property of one synapse but of the ROOT NEURON, and every other
 * synapse the root sends inherits it. `inverter_paths` counts disynaptic sign inverters
 * IN->latent->OUT, the structure a Dale circuit must build to reach a coefficient of the
 * sign its sender's type forbids. */
function daleBlock(champs) {
  if (!champs.length) return null;
  const enabled = !!champs[0].dale;
  const inverterPaths = (M, S) => {
    const N = M.length;
    let n = 0;
    for (const src of [0, 1]) {
      for (let k = 4; k < N; k++) {
        if (M[k][src] === 0 || M[3][k] === 0) continue;
        const tSrc = S ? S[src] : M[k][src];
        const tMid = S ? S[k] : M[3][k];
        if (Math.sign(tSrc) !== Math.sign(tMid)) n++;
      }
    }
    return n;
  };
  /* Everything is derived from the champion MASK, not from a logged convenience field, so
   * that a run predating these fields summarizes correctly and a stale field can never
   * disagree with the genome it claims to describe. The one exception is the type vector S,
   * which genuinely is not in the mask: a neuron with no out-edges still carries a heritable
   * type, and 25.5% of published champion neurons have none. */
  const uniform = (M) => {
    const N = M.length;
    for (let j = 0; j < N; j++) {
      let sg = 0;
      for (let i = 0; i < N; i++) {
        const v = M[i][j];
        if (v === 0) continue;
        const sv = v > 0 ? 1 : -1;
        if (sg === 0) sg = sv; else if (sv !== sg) return false;
      }
    }
    return true;
  };
  const excFrac = (M) => {
    let live = 0, exc = 0;
    for (const row of M) for (const v of row) { if (v === 0) continue; live++; if (v > 0) exc++; }
    return live ? exc / live : null;
  };
  return {
    enabled,
    n_champs: champs.length,
    all_columns_uniform: champs.every((c) => uniform(c.M)),
    mixed_column_champs: champs.filter((c) => !uniform(c.M)).length,
    signs_logged: enabled ? champs.every((c) => Array.isArray(c.S)) : null,
    exc_frac: mean(champs.map((c) => excFrac(c.M)).filter((v) => v != null)),
    /* Neuron-level, which is what an `excitatory_fraction` initialisation actually sets.
     * The edge-level figure can differ if E and I neurons evolve different out-degrees;
     * reporting both is what shows whether a drift is neuron-level or redistribution. */
    exc_frac_neurons: enabled && champs.every((c) => Array.isArray(c.S))
      ? mean(champs.map((c) => c.S.filter((v) => v > 0).length / c.S.length)) : null,
    inhibitory_fb_frac: mean(champs.map((c) => (c.M[3][2] < 0 ? 1 : 0))),
    fb_present_frac: mean(champs.map((c) => (c.M[3][2] !== 0 ? 1 : 0))),
    inhibitory_root_frac: enabled && champs.every((c) => Array.isArray(c.S))
      ? mean(champs.map((c) => (c.S[2] < 0 ? 1 : 0))) : null,
    inverter_paths: mean(champs.map((c) => inverterPaths(c.M, c.S ?? null))),
  };
}

/* Mode II summary. Pre-registered final score per (arm, evo_seed, family) run: mean
 * champion held-out error over the logged generations in the LAST QUARTER of the run —
 * the per-generation champ_err is a single fresh-task 256-point measure and too noisy
 * alone. Paired blocks pair runs at (evo_seed, family). */
export function summarizeMode2(genRows, champRows, manifest,
  { baselines = ["hsp_first_last_projected", "hsp_first_last"] } = {}) {
  const seed = manifest?.experiment?.seed ?? 1;
  const G = manifest.sweep.generations;
  const lastQ = G * 0.75;
  const byArm = new Map();
  for (const r of genRows) {
    if (!byArm.has(r.arm_id)) byArm.set(r.arm_id, []);
    byArm.get(r.arm_id).push(r);
  }
  const runKey = (r) => `${r.evo_seed}/${r.family}`;
  const arms = {};
  const scoreByArm = new Map(); // armId -> Map(runKey -> score)
  for (const [armId, list] of byArm) {
    const byGen = new Map();
    const byRun = new Map();
    for (const r of list) {
      if (!byGen.has(r.gen)) byGen.set(r.gen, []);
      byGen.get(r.gen).push(r);
      if (r.gen >= lastQ) {
        if (!byRun.has(runKey(r))) byRun.set(runKey(r), []);
        byRun.get(runKey(r)).push(r.champ_err);
      }
    }
    const scores = new Map();
    for (const [k, v] of byRun) scores.set(k, mean(v));
    scoreByArm.set(armId, scores);
    const finals = [...scores.values()];
    arms[armId] = {
      rule_id: list[0]?.rule_id,
      n_runs: byRun.size,
      /* Additional per-generation series are carried only when the rows have them, so a
       * run without the credit probe keeps exactly the trajectory shape it always had. */
      trajectory: [...byGen.entries()].sort((a, b) => a[0] - b[0]).map(([gen, rows]) => {
        const avg = (f) => { const v = rows.map((r) => r[f]).filter((x) => x != null);
          return v.length ? mean(v) : undefined; };
        const out = { gen, err: mean(rows.map((r) => r.champ_err)) };
        for (const f of ["dens", "cc_silent", "cc_hebb", "cc_hetero", "cc_hebb_moving",
          "cc_after_root", "exc_frac"]) {
          const v = avg(f);
          if (v !== undefined) out[f] = v;
        }
        return out;
      }),
      final_score_err: mean(finals),
      final_acc: 1 - mean(finals),
      mean_final_density: mean(champRows.filter((c) => c.arm_id === armId)
        .map((c) => { let n = 0; for (const row of c.M) for (const v of row) if (v !== 0) n++;
          return n / (c.M.length * c.M.length); })),
      dale: daleBlock(champRows.filter((c) => c.arm_id === armId)),
    };
  }
  const paired = {};
  for (const base of baselines) {
    const baseScores = scoreByArm.get(base);
    if (!baseScores) continue;
    paired[base] = {};
    for (const [armId, scores] of scoreByArm) {
      if (armId === base) continue;
      const a = [], b = [];
      for (const [k, v] of scores) {
        if (!baseScores.has(k)) continue;
        a.push(1 - v); b.push(1 - baseScores.get(k)); // accuracy space, higher better
      }
      if (a.length < 2) continue;
      const pd = pairedDelta(a, b);
      const ci = bootstrapCI(a.map((v, i) => v - b[i]), { seed });
      paired[base][armId] = { ...pd, ci };
    }
  }
  return { mode2: { arms, paired } };
}

/* Mode III summary: source-arm x target-arm matrix of mean transfer accuracy, plus each
 * source's self-transfer advantage (self minus best non-self) — the specialization
 * statistic spec §47 is after. */
export function summarizeTransfer(rows, manifest) {
  const ok = rows.filter((r) => !r.diverged);
  const cells = new Map();
  for (const r of ok) {
    const key = r.source_arm + "|" + r.target_arm;
    if (!cells.has(key)) cells.set(key, []);
    cells.get(key).push(1 - r.err);
  }
  const sources = [...new Set(ok.map((r) => r.source_arm))].sort();
  const targets = [...new Set(ok.map((r) => r.target_arm))].sort();
  const matrix = {};
  for (const s of sources) {
    matrix[s] = {};
    for (const t of targets) {
      const v = cells.get(s + "|" + t);
      if (v) matrix[s][t] = { acc: mean(v), n: v.length };
    }
  }
  const specialization = {};
  for (const s of sources) {
    const self = matrix[s][s]?.acc;
    if (self === undefined) continue;
    let bestOther = -Infinity, bestOtherArm = null;
    for (const t of targets) {
      if (t === s || !matrix[s][t]) continue;
      if (matrix[s][t].acc > bestOther) { bestOther = matrix[s][t].acc; bestOtherArm = t; }
    }
    specialization[s] = { self, bestOther, bestOtherArm, selfAdvantage: self - bestOther };
  }
  return { transfer: { sources, targets, matrix, specialization,
    source_run: manifest.sweep.champion_source_run } };
}

async function main() {
  const runDir = resolve(process.argv[2]);
  const manifest = JSON.parse(readFileSync(join(runDir, "manifest.resolved.json"), "utf8"));
  let summary;
  if (manifest.sweep.mode === "transfer") {
    const rows = await loadShardsBySuffix(runDir, ".transfer.jsonl.gz");
    summary = { run_id: manifest.run_id, generated: new Date().toISOString(),
      n_rows: rows.length, ...summarizeTransfer(rows, manifest) };
  } else if (manifest.sweep.mode === "co_evolution") {
    const genRows = await loadShardsBySuffix(runDir, ".generations.jsonl.gz");
    const champRows = await loadShardsBySuffix(runDir, ".champions.jsonl.gz");
    const extra2 = manifest.analysis?.baselines ?? [];
    const baselines2 = [...new Set(["hsp_first_last_projected", "hsp_first_last", ...extra2])];
    summary = { run_id: manifest.run_id, generated: new Date().toISOString(),
      n_rows: genRows.length,
      ...summarizeMode2(genRows, champRows, manifest, { baselines: baselines2 }) };
  } else {
    const rows = await loadLifetimes(runDir);
    /* A manifest may name extra baselines (spec §59: a Dale arm must be ranked against the
     * Dale frozen/pipeline arms, not against its free-sign twin, because Dale shifts the
     * mask statistics for every arm including frozen). */
    const extra = manifest.analysis?.baselines ?? [];
    const baselines = [...new Set(["hsp_first_last_projected", "hsp_first_last", "frozen",
      ...extra])];
    summary = { run_id: manifest.run_id, generated: new Date().toISOString(),
      n_rows: rows.length, ...summarize(rows, manifest, { baselines }) };
  }
  writeFileSync(join(runDir, "summary.json"), JSON.stringify(summary, null, 2));
  console.log(`wrote ${join(runDir, "summary.json")} (${summary.n_rows} rows)`);
}

if (process.argv[1] && resolve(process.argv[1]).endsWith("aggregate.mjs")) {
  main().catch((e) => { console.error(e); process.exit(1); });
}
