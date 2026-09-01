/* E1 job executor, forked by sweep/e1/run.mjs. One job per invocation via IPC:
 *   parent -> {type:"job", job, runDir, manifest}
 *   child  -> {type:"progress", rows} heartbeats, then {type:"done", rows, wallMs}
 * Rows stream to raw/<jobId>.generations.jsonl.gz (atomic rename on success), the
 * champion to raw/<jobId>.champions.jsonl.gz, and done/<jobId>.json records
 * {rows, configHash, wallMs}. */
import { writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { mkShardWriter } from "../logging.mjs";
import { executeE1Job } from "./evolve.mjs";

process.on("message", async (msg) => {
  if (msg.type !== "job") return;
  const { job, runDir, manifest } = msg;
  const t0 = Date.now();
  try {
    const shard = mkShardWriter(join(runDir, "raw", `${job.jobId}.generations.jsonl.gz`));
    const champShard = mkShardWriter(join(runDir, "raw", `${job.jobId}.champions.jsonl.gz`));
    let lastBeat = Date.now();
    const writeRow = (row) => {
      shard.write({ run_id: manifest.run_id, ...row });
      if (Date.now() - lastBeat > 2000) {
        lastBeat = Date.now();
        process.send({ type: "progress", rows: shard.rows });
      }
    };
    const rows = executeE1Job(job, manifest, writeRow,
      (c) => champShard.write({ run_id: manifest.run_id, ...c }));
    await shard.finalize();
    await champShard.finalize();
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
