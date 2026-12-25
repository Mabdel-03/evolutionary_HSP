/* E1/E2 orchestrator (a standalone twin of sweep/run.mjs for the e1_geometry mode).
 *
 *   node sweep/e1/run.mjs sweep/manifests/e1_geometry.json [--workers 3] [--no-resume]
 *     [--dry-run] [--filter arm=<armId>|task=<label>|seed=<n>] [--run-id <id>]
 *     [--run-dir <abs path>] [--skip-tasks a,b] [--priority-tasks a,b]
 *
 * Validates the manifest, expands (arm x task x seed) jobs, forks a small worker pool
 * (the box also serves the website: default 3 workers, 512 MB heap each), skips jobs
 * whose done-marker matches the current configHash AND outputHash (resume), retries a
 * failed job once, and appends every state transition to jobs.ledger.jsonl.
 *
 * Long runs: runId() embeds the calendar date, so ALWAYS pin --run-id for anything that
 * may be restarted on a later day (obtain it once with --dry-run); a resume into an
 * existing directory refuses a manifest that differs from the one recorded there, never
 * overwrites meta.json (it appends a `restarts` entry), and logs a `launch` ledger line.
 * --run-dir lets a worktree pinned to one commit write into another checkout's results/.
 * --skip-tasks removes tasks from the queue without changing task indices (which enter
 * every stream context); --priority-tasks reorders the queue stably. */
import { fork, execSync } from "node:child_process";
import { readFileSync, writeFileSync, mkdirSync, existsSync, appendFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join, resolve } from "node:path";
import { runId } from "../jobs.mjs";
import { validateE1, expandE1Jobs } from "./jobs.mjs";
import { collectRelearn, relearnSettings } from "./agg-common.mjs";
import { codeHash } from "./provenance.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = join(HERE, "..", "..");

function parseArgs(argv) {
  const args = { workers: 3, resume: true, dryRun: false, filter: [], manifest: null, runId: null,
    runDir: null, skipTasks: [], priorityTasks: [] };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--workers") args.workers = +argv[++i];
    else if (a === "--no-resume") args.resume = false;
    else if (a === "--dry-run") args.dryRun = true;
    else if (a === "--filter") args.filter.push(argv[++i]);
    else if (a === "--run-id") args.runId = argv[++i];
    else if (a === "--run-dir") args.runDir = argv[++i];
    else if (a === "--skip-tasks") args.skipTasks.push(...argv[++i].split(",").filter(Boolean));
    else if (a === "--priority-tasks") args.priorityTasks.push(...argv[++i].split(",").filter(Boolean));
    else if (a.startsWith("--")) throw new Error(`unknown flag ${a}`);
    else args.manifest = a;
  }
  if (!args.manifest) throw new Error("usage: node sweep/e1/run.mjs <manifest.json> [flags]");
  return args;
}

async function main() {
  const args = parseArgs(process.argv);
  const manifest = JSON.parse(readFileSync(resolve(args.manifest), "utf8"));
  const { ok, errors } = validateE1(manifest);
  if (!ok) {
    for (const e of errors) console.error("ERROR:", e);
    process.exit(1);
  }
  const rid = args.runId ?? runId(manifest);
  manifest.run_id = rid;
  const runDir = args.runDir ? resolve(args.runDir) : join(REPO, "results", rid);
  mkdirSync(runDir, { recursive: true });
  const resolvedPath = join(runDir, "manifest.resolved.json");
  const resolvedText = JSON.stringify(manifest, null, 2);
  if (existsSync(resolvedPath)) {
    if (readFileSync(resolvedPath, "utf8") !== resolvedText) {
      console.error(`ERROR: ${resolvedPath} differs from this manifest (edited between launches?); refusing to resume into it`);
      process.exit(1);
    }
  } else {
    writeFileSync(resolvedPath, resolvedText);
  }

  const allJobs = expandE1Jobs(manifest);
  let jobs = allJobs;
  const labels = new Set(allJobs.map((j) => j.spec.label));
  for (const t of [...args.skipTasks, ...args.priorityTasks]) {
    if (!labels.has(t)) throw new Error(`unknown task label ${t}`);
  }
  for (const f of args.filter) {
    const [k, v] = f.split("=");
    if (k === "arm") jobs = jobs.filter((j) => j.armId === v);
    else if (k === "task") jobs = jobs.filter((j) => j.spec.label === v);
    else if (k === "seed") jobs = jobs.filter((j) => j.evoSeedIdx === +v);
    else throw new Error(`unknown filter ${f}`);
  }
  if (args.skipTasks.length) jobs = jobs.filter((j) => !args.skipTasks.includes(j.spec.label));
  if (args.priorityTasks.length) {
    const rank = (j) => { const i = args.priorityTasks.indexOf(j.spec.label); return i < 0 ? args.priorityTasks.length : i; };
    jobs = jobs.map((j, i) => [j, i]).sort((a, b) => rank(a[0]) - rank(b[0]) || a[1] - b[1]).map((x) => x[0]);
  }
  const skipped = [];
  if (args.resume) {
    jobs = jobs.filter((j) => {
      const marker = join(runDir, "done", `${j.jobId}.json`);
      if (existsSync(marker)) {
        const m = JSON.parse(readFileSync(marker, "utf8"));
        if (m.configHash === j.configHash && m.outputHash === j.outputHash) { skipped.push(j.jobId); return false; }
      }
      return true;
    });
  }
  console.log(`run ${rid}: ${jobs.length} jobs to run, ${skipped.length} already done (${runDir})`);
  if (args.dryRun) {
    for (const j of jobs) console.log(" ", j.jobId);
    return;
  }

  const ledger = join(runDir, "jobs.ledger.jsonl");
  const log = (obj) => appendFileSync(ledger, JSON.stringify({ t: Date.now(), ...obj }) + "\n");
  let git = "unknown", dirty = false;
  try {
    git = execSync("git rev-parse HEAD", { cwd: REPO, encoding: "utf8" }).trim();
    dirty = execSync("git status --porcelain", { cwd: REPO, encoding: "utf8" }).trim().length > 0;
  } catch { /* not fatal */ }
  const code = codeHash(REPO);
  const launch = { started: new Date().toISOString(), argv: process.argv.slice(2), git, gitDirty: dirty,
    node: process.version, execPath: process.execPath, codeHash: code,
    jobs_to_run: jobs.length, jobs_skipped: skipped.length };
  const metaPath = join(runDir, "meta.json");
  if (existsSync(metaPath)) {
    const meta = JSON.parse(readFileSync(metaPath, "utf8"));
    (meta.restarts ??= []).push(launch);
    writeFileSync(metaPath, JSON.stringify(meta, null, 2));
  } else {
    writeFileSync(metaPath, JSON.stringify({ run_id: rid, ...launch }, null, 2));
  }
  log({ state: "launch", run_id: rid, argv: process.argv.slice(2), codeHash: code });

  const retries = new Map();
  let failed = 0, doneCount = 0;
  const queue = [...jobs];
  const running = new Set();
  const t0 = Date.now();
  await new Promise((resolveAll) => {
    const pump = () => {
      if (!queue.length && !running.size) return resolveAll();
      while (queue.length && running.size < args.workers) {
        const job = queue.shift();
        const child = fork(join(HERE, "worker.mjs"), [], { execArgv: ["--max-old-space-size=512"] });
        running.add(child);
        log({ job: job.jobId, state: "start" });
        let lastRows = 0, wall = null;
        child.on("message", (m) => {
          if (m.type === "progress") lastRows = m.rows;
          else if (m.type === "done") { wall = m.wallMs; log({ job: job.jobId, state: "done", rows: m.rows, wallMs: m.wallMs }); }
          else if (m.type === "failed") log({ job: job.jobId, state: "failed", error: m.error });
        });
        child.on("exit", (code) => {
          running.delete(child);
          if (code === 0) {
            doneCount++;
            const el = (Date.now() - t0) / 1000;
            console.log(`  ${doneCount}/${jobs.length} ${job.jobId} ${wall !== null ? (wall / 1000).toFixed(0) + " s" : ""}; ` +
              `${(el / 60).toFixed(1)} min elapsed, eta ${(el / doneCount * (jobs.length - doneCount) / 60).toFixed(1)} min`);
          } else {
            const n = (retries.get(job.jobId) ?? 0) + 1;
            retries.set(job.jobId, n);
            if (n <= 1) {
              log({ job: job.jobId, state: "retry", attempt: n });
              queue.push(job);
            } else {
              failed++;
              log({ job: job.jobId, state: "abandoned" });
              console.error(`job ${job.jobId} failed twice, abandoned (rows seen: ${lastRows})`);
            }
          }
          pump();
        });
        child.send({ type: "job", job, runDir, manifest });
      }
    };
    pump();
  });

  if (manifest.sweep.relearn) collectRelearn(runDir, manifest, allJobs, relearnSettings(manifest));
  console.log(`finished: ${doneCount} done, ${failed} failed, ${skipped.length} skipped`);
  console.log(`results: ${runDir}`);
  if (failed) process.exit(2);
}

main().catch((e) => { console.error(e); process.exit(1); });
