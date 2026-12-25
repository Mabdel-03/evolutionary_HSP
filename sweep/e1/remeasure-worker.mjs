/* Replay + re-measure worker, forked by sweep/e1/remeasure.mjs. One (arm, task, seed)
 * run per invocation: replays the whole evolution bit-exactly (every generation row is
 * asserted equal to the stored shard), and at each checkpoint generation re-measures the
 * champion mask with K fresh lifetimes (fresh task, fresh W0, fresh 50 samples, 256
 * held-out points each) drawn from streams addressed WITHOUT the arm, so every rule is
 * re-measured on identical draws (paired). Emits relearn/<jobId>.json.
 *
 * The E1 settings live in sweep/e1/agg-common.mjs (E1_RELEARN) and the measurement itself
 * in sweep/e1/evolve.mjs remeasureChampion, which the E2 runner also uses inline; this
 * tool's output for the published E1 run is unchanged. */
import { writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { readShard } from "../logging.mjs";
import { runEvolutionE1, remeasureChampion } from "./evolve.mjs";
import { normalizeSpec } from "./tasks.mjs";
import { E1_RELEARN } from "./agg-common.mjs";

export const CHECKPOINTS = E1_RELEARN.checkpoints;
export const DRAWS = E1_RELEARN.draws;
export const SEED_OFFSET = E1_RELEARN.seed_offset;   // re-measurement stream seed = experiment.seed + this

process.on("message", async (msg) => {
  if (msg.type !== "job") return;
  const { job, runDir, manifest } = msg;
  const t0 = Date.now();
  try {
    const sim = manifest.simulation, sw = manifest.sweep, N = sim.neurons;
    const spec = normalizeSpec(job.spec);
    const stored = new Map();
    for await (const r of readShard(join(runDir, "raw", `${job.jobId}.generations.jsonl.gz`))) {
      stored.set(r.gen, r);
    }
    if (stored.size !== sw.generations) throw new Error(`stored rows: ${stored.size}`);
    const ck = new Set(CHECKPOINTS.filter((g) => g < sw.generations));
    const rlSeed = (manifest.experiment.seed + SEED_OFFSET) >>> 0;
    const points = [];
    let compared = 0;
    runEvolutionE1({
      runSeed: manifest.experiment.seed, sim, evo: sw.evo, arm: job.arm,
      evoSeedIdx: job.evoSeedIdx, taskIdx: job.taskIdx, spec, generations: sw.generations,
      onGeneration: (rec) => {
        const s = stored.get(rec.gen);
        for (const k of ["champ_fit", "champ_err", "mean_fit", "dens", "hebb", "hetero"]) {
          if (rec[k] !== s[k]) {
            throw new Error(`replay divergence at gen ${rec.gen} field ${k}: ${rec[k]} vs ${s[k]}`);
          }
        }
        compared++;
      },
      onChampion: (gen, M) => {
        if (!ck.has(gen)) return;
        const m = remeasureChampion(job.arm, sim, M, N, spec, rlSeed, [job.evoSeedIdx, job.taskIdx, gen], DRAWS);
        points.push({ gen, acc: m.acc, sd: m.sd, k: m.k });
      },
    });
    if (compared !== sw.generations) throw new Error(`compared ${compared} generations`);
    mkdirSync(join(runDir, "relearn"), { recursive: true });
    writeFileSync(join(runDir, "relearn", `${job.jobId}.json`), JSON.stringify({
      job_id: job.jobId, arm_id: job.armId, task: spec.label, task_idx: job.taskIdx,
      evo_seed: job.evoSeedIdx, config_hash: job.configHash, draws: DRAWS,
      seed_offset: SEED_OFFSET, replayed_generations: compared, checkpoints: points,
    }));
    process.send({ type: "done", rows: points.length, wallMs: Date.now() - t0 });
    process.exit(0);
  } catch (e) {
    process.send({ type: "failed", error: String(e && e.stack || e) });
    process.exit(1);
  }
});
