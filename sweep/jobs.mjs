/* Manifest -> job list expansion, stable job ids, and config hashing.
 *
 * Job granularity (the resume unit): Mode I = (arm x block of seeds). Every published
 * row carries config_hash = sha256 of the arm's fully-resolved config + simulation
 * block, so analysis can join rows to exact configs forever (spec §38).
 */
import { createHash } from "node:crypto";
import { readdirSync } from "node:fs";
import { join } from "node:path";
import { readShard } from "./logging.mjs";

export function canonicalJson(v) {
  if (Array.isArray(v)) return "[" + v.map(canonicalJson).join(",") + "]";
  if (v && typeof v === "object") {
    return "{" + Object.keys(v).sort().map((k) => JSON.stringify(k) + ":" + canonicalJson(v[k])).join(",") + "}";
  }
  return JSON.stringify(v);
}

export function configHash(obj) {
  return createHash("sha256").update(canonicalJson(obj)).digest("hex").slice(0, 16);
}

export function runId(manifest) {
  const d = new Date();
  const ymd = `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, "0")}${String(d.getDate()).padStart(2, "0")}`;
  return `${ymd}_${manifest.experiment.name}_${configHash(manifest)}`;
}

export async function expandJobs(manifest, { resultsDir } = {}) {
  const sw = manifest.sweep;
  const jobs = [];
  if (sw.mode === "transfer") {
    // load champions from the source Mode II run
    const rawDir = join(resultsDir, sw.champion_source_run, "raw");
    const champs = [];
    for (const f of readdirSync(rawDir)) {
      if (!f.endsWith(".champions.jsonl.gz")) continue;
      for await (const c of readShard(join(rawDir, f))) champs.push(c);
    }
    champs.sort((a, b) => a.arm_id.localeCompare(b.arm_id) || a.family.localeCompare(b.family)
      || a.evo_seed - b.evo_seed);
    const blockSize = sw.champion_block_size ?? 24;
    for (const arm of sw.arms) {
      const hash = configHash({ arm, simulation: manifest.simulation,
        source: sw.champion_source_run });
      for (let lo = 0; lo < champs.length; lo += blockSize) {
        const block = champs.slice(lo, lo + blockSize)
          .map((champ, q) => ({ champ, champIdx: lo + q }));
        jobs.push({ mode: "transfer",
          jobId: `${arm.arm_id}__c${lo}-${Math.min(champs.length, lo + blockSize) - 1}`,
          armId: arm.arm_id, arm, configHash: hash, champs: block });
      }
    }
    return jobs;
  }
  if (sw.mode === "fixed_mask") {
    const blockSize = sw.seed_block_size ?? 4;
    const off = sw.seed_offset ?? 0;
    for (const arm of sw.arms) {
      const hash = configHash({ arm, simulation: manifest.simulation });
      for (let lo = off; lo < off + sw.seeds; lo += blockSize) {
        const hi = Math.min(off + sw.seeds, lo + blockSize) - 1;
        jobs.push({
          mode: "fixed_mask",
          jobId: `${arm.arm_id}__s${lo}-${hi}`,
          armId: arm.arm_id,
          arm,
          configHash: hash,
          seedLo: lo,
          seedHi: hi,
        });
      }
    }
    return jobs;
  }
  if (sw.mode === "co_evolution") {
    for (const arm of sw.arms) {
      const hash = configHash({ arm, simulation: manifest.simulation, evo: sw.evo,
        generations: sw.generations });
      for (let familyIdx = 0; familyIdx < manifest.simulation.task_families.length; familyIdx++) {
        const family = manifest.simulation.task_families[familyIdx];
        for (let evoSeedIdx = 0; evoSeedIdx < sw.seeds; evoSeedIdx++) {
          jobs.push({
            mode: "co_evolution",
            jobId: `${arm.arm_id}__${family}__e${evoSeedIdx}`,
            armId: arm.arm_id, arm, configHash: hash,
            evoSeedIdx, family, familyIdx,
          });
        }
      }
    }
    return jobs;
  }
  throw new Error(`unknown sweep mode: ${sw.mode}`);
}
