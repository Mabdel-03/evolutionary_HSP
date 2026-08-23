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

async function main() {
  const runDir = resolve(process.argv[2]);
  const manifest = JSON.parse(readFileSync(join(runDir, "manifest.resolved.json"), "utf8"));
  const rows = await loadLifetimes(runDir);
  const summary = {
    run_id: manifest.run_id,
    generated: new Date().toISOString(),
    n_rows: rows.length,
    ...summarize(rows, manifest),
  };
  writeFileSync(join(runDir, "summary.json"), JSON.stringify(summary, null, 2));
  console.log(`wrote ${join(runDir, "summary.json")} (${rows.length} lifetimes)`);
}

if (process.argv[1] && resolve(process.argv[1]).endsWith("aggregate.mjs")) {
  main().catch((e) => { console.error(e); process.exit(1); });
}
