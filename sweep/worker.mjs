/* Job executor, forked by run.mjs. One job per invocation via IPC:
 *   parent -> {type:"job", job, runDir, manifest}
 *   child  -> {type:"progress", rows} heartbeats, then {type:"done", rows, wallMs}
 * Rows stream to raw/<jobId>.lifetimes.jsonl.gz.part, atomically renamed on success,
 * and a done/<jobId>.json marker records {rows, configHash, wallMs}. */
import { writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { mkShardWriter } from "./logging.mjs";
import { executeFixedMaskJob, executeCoEvolutionJob, executeTransferJob } from "./modes.mjs";

process.on("message", async (msg) => {
  if (msg.type !== "job") return;
  const { job, runDir, manifest } = msg;
  const t0 = Date.now();
  try {
    const primaryName = job.mode === "co_evolution" ? "generations"
      : job.mode === "transfer" ? "transfer" : "lifetimes";
    const shard = mkShardWriter(join(runDir, "raw", `${job.jobId}.${primaryName}.jsonl.gz`));
    let lastBeat = Date.now();
    const writeRow = (row) => {
      shard.write({ run_id: manifest.run_id, ...row });
      if (Date.now() - lastBeat > 2000) {
        lastBeat = Date.now();
        process.send({ type: "progress", rows: shard.rows });
      }
    };
    let rows, champShard = null;
    if (job.mode === "fixed_mask") rows = executeFixedMaskJob(job, manifest, writeRow);
    else if (job.mode === "transfer") rows = executeTransferJob(job, manifest, writeRow);
    else if (job.mode === "co_evolution") {
      champShard = mkShardWriter(join(runDir, "raw", `${job.jobId}.champions.jsonl.gz`));
      rows = executeCoEvolutionJob(job, manifest, writeRow,
        (c) => champShard.write({ run_id: manifest.run_id, ...c }));
    }
    else throw new Error(`unknown job mode ${job.mode}`);
    await shard.finalize();
    if (champShard) await champShard.finalize();
    mkdirSync(join(runDir, "done"), { recursive: true });
    writeFileSync(join(runDir, "done", `${job.jobId}.json`),
      JSON.stringify({ rows, configHash: job.configHash, wallMs: Date.now() - t0 }));
    process.send({ type: "done", rows, wallMs: Date.now() - t0 });
    process.exit(0);
  } catch (e) {
    process.send({ type: "failed", error: String(e && e.stack || e) });
    process.exit(1);
  }
});
