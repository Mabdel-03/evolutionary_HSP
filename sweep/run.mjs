/* Sweep orchestrator.
 *
 *   node sweep/run.mjs sweep/manifests/stage0_sanity.json [--workers 3] [--no-resume]
 *     [--dry-run] [--filter arm=<armId>]
 *
 * Validates the manifest, expands jobs, forks a small worker pool (the box also serves
 * the website: default 3 workers, 512 MB heap each), skips jobs whose done-marker
 * matches the current configHash (resume), retries a failed job once, and appends every
 * state transition to jobs.ledger.jsonl. Results land in results/<run_id>/.
 */
import { fork } from "node:child_process";
import { readFileSync, writeFileSync, mkdirSync, existsSync, appendFileSync } from "node:fs";
import { execSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { dirname, join, resolve } from "node:path";
import { validate } from "./manifest-validate.mjs";
import { expandJobs, runId } from "./jobs.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = join(HERE, "..");

function parseArgs(argv) {
  const args = { workers: 3, resume: true, dryRun: false, filter: null, manifest: null };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--workers") args.workers = +argv[++i];
    else if (a === "--no-resume") args.resume = false;
    else if (a === "--dry-run") args.dryRun = true;
    else if (a === "--filter") args.filter = argv[++i];
    else args.manifest = a;
  }
  if (!args.manifest) throw new Error("usage: node sweep/run.mjs <manifest.json> [flags]");
  return args;
}

async function main() {
  const args = parseArgs(process.argv);
  const manifest = JSON.parse(readFileSync(resolve(args.manifest), "utf8"));
  const { ok, errors, warnings } = validate(manifest);
  for (const w of warnings) console.warn("WARN:", w);
  if (!ok) {
    for (const e of errors) console.error("ERROR:", e);
    process.exit(1);
  }

  const rid = runId(manifest);
  manifest.run_id = rid;
  const runDir = join(REPO, "results", rid);
  mkdirSync(runDir, { recursive: true });
  const ledger = join(runDir, "jobs.ledger.jsonl");
  const log = (obj) => appendFileSync(ledger, JSON.stringify({ t: Date.now(), ...obj }) + "\n");

  let git = "unknown", dirty = false;
  try {
    git = execSync("git rev-parse HEAD", { cwd: REPO, encoding: "utf8" }).trim();
    dirty = execSync("git status --porcelain", { cwd: REPO, encoding: "utf8" }).trim().length > 0;
  } catch { /* not fatal */ }
  writeFileSync(join(runDir, "manifest.resolved.json"), JSON.stringify(manifest, null, 2));
  writeFileSync(join(runDir, "meta.json"), JSON.stringify({
    run_id: rid, git, gitDirty: dirty, node: process.version,
    started: new Date().toISOString(), argv: process.argv.slice(2),
  }, null, 2));

  let jobs = await expandJobs(manifest, { resultsDir: join(REPO, "results") });
  if (args.filter) {
    const [k, v] = args.filter.split("=");
    if (k === "arm") jobs = jobs.filter((j) => j.armId === v);
  }
  const skipped = [];
  if (args.resume) {
    jobs = jobs.filter((j) => {
      const marker = join(runDir, "done", `${j.jobId}.json`);
      if (existsSync(marker)) {
        const m = JSON.parse(readFileSync(marker, "utf8"));
        if (m.configHash === j.configHash) { skipped.push(j.jobId); return false; }
      }
      return true;
    });
  }
  console.log(`run ${rid}: ${jobs.length} jobs to run, ${skipped.length} already done`);
  if (args.dryRun) {
    for (const j of jobs) console.log(" ", j.jobId);
    return;
  }

  const retries = new Map();
  let failed = 0, doneCount = 0;
  const queue = [...jobs];
  const running = new Set();

  await new Promise((resolveAll) => {
    const pump = () => {
      if (!queue.length && !running.size) return resolveAll();
      while (queue.length && running.size < args.workers) {
        const job = queue.shift();
        const child = fork(join(HERE, "worker.mjs"), [], {
          execArgv: ["--max-old-space-size=512"],
        });
        running.add(child);
        log({ job: job.jobId, state: "start" });
        let lastRows = 0;
        child.on("message", (m) => {
          if (m.type === "progress") lastRows = m.rows;
          else if (m.type === "done") log({ job: job.jobId, state: "done", rows: m.rows, wallMs: m.wallMs });
          else if (m.type === "failed") log({ job: job.jobId, state: "failed", error: m.error });
        });
        child.on("exit", (code) => {
          running.delete(child);
          if (code === 0) {
            doneCount++;
          } else {
            const n = (retries.get(job.jobId) ?? 0) + 1;
            retries.set(job.jobId, n);
            if (n <= 1) {
              log({ job: job.jobId, state: "retry", attempt: n });
              queue.push(job);
            } else {
              failed++;
              log({ job: job.jobId, state: "abandoned" });
              console.error(`job ${job.jobId} failed twice — abandoned (rows seen: ${lastRows})`);
            }
          }
          pump();
        });
        child.send({ type: "job", job, runDir, manifest });
      }
    };
    pump();
  });

  console.log(`finished: ${doneCount} done, ${failed} failed, ${skipped.length} skipped`);
  console.log(`results: ${runDir}`);
  if (failed) process.exit(2);
}

main().catch((e) => { console.error(e); process.exit(1); });
