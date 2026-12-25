/* Pre-launch control for E2 (fact 6 of the plan): what level can wiring evolved on the
 * clean 60-degree cone reach on the noisy one within a single lifetime?
 *
 *   node sweep/e1/transfer-nw60.mjs results/<e1_run> results/<e2_run>/controls/transfer_nw60.json
 *
 * For every E1 arm and seed, the generation-199 w60 champion (raw/<arm>__w60__e<s>
 * .champions.jsonl.gz, field M) is re-measured on nw60 with remeasureChampion at 32 draws
 * on the E2 checkpoint contexts [seed, taskIdx(nw60), 199, k] (arm-free: every arm sees
 * identical draws, and the first 16 draws are the published replay's). The same champions
 * are measured on clean w60, and the nw60 champions on nw60; for the latter the 16-draw
 * statistics must reproduce the committed relearn.json at generation 199 (asserted).
 * The per-arm nw60 level of the w60 champions is the "transfer level" the E2 analysis
 * reads nw60 discoveries against. Seconds of compute, no evolution. */
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { readShard } from "../logging.mjs";
import { setNONLIN } from "../../src/core/nonlin.js";
import { remeasureChampion } from "./evolve.mjs";
import { normalizeSpec } from "./tasks.mjs";
import { E1_RELEARN, stat } from "./agg-common.mjs";

const DRAWS = 32, GEN = 199;

async function champions(dir, armId, label, seeds) {
  const out = [];
  for (let s = 0; s < seeds; s++) {
    let last = null;
    for await (const r of readShard(`${dir}/raw/${armId}__${label}__e${s}.champions.jsonl.gz`)) last = r;
    if (!last || last.final_gen !== GEN) throw new Error(`${armId}/${label}/e${s}: champion row missing or not at gen ${GEN}`);
    out.push(last.M);
  }
  return out;
}

async function main() {
  const e1Dir = resolve(process.argv[2] || ""), outPath = resolve(process.argv[3] || "");
  if (!e1Dir || !outPath) throw new Error("usage: node sweep/e1/transfer-nw60.mjs results/<e1_run> <out.json>");
  const man = JSON.parse(readFileSync(`${e1Dir}/manifest.resolved.json`, "utf8"));
  const RL = JSON.parse(readFileSync(`${e1Dir}/relearn.json`, "utf8"));
  const sim = man.simulation, N = sim.neurons, seeds = man.sweep.seeds;
  setNONLIN(sim.nonlin ?? "relu");
  const specs = man.sweep.tasks.map(normalizeSpec);
  const idx = (label) => specs.findIndex((s) => s.label === label);
  const iW60 = idx("w60"), iNW = idx("nw60");
  if (iW60 < 0 || iNW < 0) throw new Error("manifest lacks w60/nw60");
  const rlSeed = (man.experiment.seed + E1_RELEARN.seed_offset) >>> 0;
  const out = { source_run: man.run_id, draws: DRAWS, gen: GEN, seed_offset: E1_RELEARN.seed_offset,
    majority_nw60: null, by_arm: {}, relearn_reproduced: 0, relearn_mismatches: 0 };
  for (const arm of man.sweep.arms) {
    const w60 = await champions(e1Dir, arm.arm_id, "w60", seeds);
    const nw = await champions(e1Dir, arm.arm_id, "nw60", seeds);
    const rec = { w60_on_nw60: [], w60_on_w60: [], nw60_on_nw60: [], w60_on_nw60_fired: [] };
    for (let s = 0; s < seeds; s++) {
      const onNw = remeasureChampion(arm, sim, w60[s], N, specs[iNW], rlSeed, [s, iNW, GEN], DRAWS);
      const onW = remeasureChampion(arm, sim, w60[s], N, specs[iW60], rlSeed, [s, iW60, GEN], DRAWS);
      const own = remeasureChampion(arm, sim, nw[s], N, specs[iNW], rlSeed, [s, iNW, GEN], DRAWS);
      rec.w60_on_nw60.push(onNw.acc); rec.w60_on_w60.push(onW.acc); rec.nw60_on_nw60.push(own.acc);
      rec.w60_on_nw60_fired.push(onNw.fired_share);
      const pub = RL.by_arm[arm.arm_id]?.nw60?.[s]?.find((c) => c.gen === GEN);
      if (pub) { out.relearn_reproduced++; if (own.acc16 !== pub.acc || own.sd16 !== pub.sd) out.relearn_mismatches++; }
    }
    out.by_arm[arm.arm_id] = { ...rec,
      transfer_level: stat(rec.w60_on_nw60).mean, transfer_se: stat(rec.w60_on_nw60).se,
      w60_level: stat(rec.w60_on_w60).mean, own_nw60_level: stat(rec.nw60_on_nw60).mean };
    console.log(arm.arm_id.padEnd(28), "w60->nw60", (100 * stat(rec.w60_on_nw60).mean).toFixed(1),
      "(" + rec.w60_on_nw60.map((v) => (100 * v).toFixed(1)).join(" ") + ")",
      " w60->w60", (100 * stat(rec.w60_on_w60).mean).toFixed(1), " nw60 own", (100 * stat(rec.nw60_on_nw60).mean).toFixed(1));
  }
  if (out.relearn_mismatches) throw new Error(`relearn reproduction failed: ${out.relearn_mismatches} mismatches`);
  console.log(`own nw60 champions reproduce relearn.json at gen ${GEN}: ${out.relearn_reproduced} runs, 0 mismatches`);
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, JSON.stringify(out, null, 1));
  console.log(`wrote ${outPath}`);
}
main().catch((e) => { console.error(e); process.exit(1); });
