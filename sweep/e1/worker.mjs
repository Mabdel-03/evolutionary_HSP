/* E1/E2 job executor, forked by sweep/e1/run.mjs. One job per invocation via IPC:
 *   parent -> {type:"job", job, runDir, manifest}
 *   child  -> {type:"progress", rows} heartbeats, then {type:"done", rows, wallMs}
 * Rows stream to raw/<jobId>.generations.jsonl.gz (atomic rename on success), the
 * champion to raw/<jobId>.champions.jsonl.gz, the inline checkpoint re-measurement (when
 * the manifest has a relearn block) to relearn/<jobId>.json, the final population to
 * state/<jobId>.population.json, and LAST the done marker done/<jobId>.json, which records
 * {rows, generations, configHash, outputHash, codeHash, node, execPath, wallMs}; a resume
 * therefore never skips a job whose side files are missing. */
import { writeFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { mkShardWriter } from "../logging.mjs";
import { executeE1Job } from "./evolve.mjs";
import { codeHash } from "./provenance.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = join(HERE, "..", "..");
const CODE_HASH = codeHash(REPO);   // the closure this worker imported, hashed at startup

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
    let relearnRec = null, stateRec = null;
    const generations = executeE1Job(job, manifest, {
      writeRow,
      writeChampion: (c) => champShard.write({ run_id: manifest.run_id, ...c }),
      writeRelearn: (r) => { relearnRec = r; },
      writeState: (s) => { stateRec = s; },
    });
    await shard.finalize();
    await champShard.finalize();
    if (relearnRec) {
      mkdirSync(join(runDir, "relearn"), { recursive: true });
      writeFileSync(join(runDir, "relearn", `${job.jobId}.json`),
        JSON.stringify({ ...relearnRec, output_hash: job.outputHash }));
    }
    if (stateRec) {
      mkdirSync(join(runDir, "state"), { recursive: true });
      writeFileSync(join(runDir, "state", `${job.jobId}.population.json`), JSON.stringify(stateRec));
    }
    mkdirSync(join(runDir, "done"), { recursive: true });
    writeFileSync(join(runDir, "done", `${job.jobId}.json`),
      JSON.stringify({ rows: shard.rows, generations, configHash: job.configHash, outputHash: job.outputHash,
        codeHash: CODE_HASH, node: process.version, execPath: process.execPath, wallMs: Date.now() - t0 }));
    process.send({ type: "done", rows: shard.rows, wallMs: Date.now() - t0 });
    process.exit(0);
  } catch (e) {
    process.send({ type: "failed", error: String(e && e.stack || e) });
    process.exit(1);
  }
});
