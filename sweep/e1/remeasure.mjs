/* Replay-based re-measurement of E1 champions (the de-noised learnability trajectory).
 *
 *   node sweep/e1/remeasure.mjs results/<run_id> [--workers 3] [--no-resume] [--dry-run]
 *     [--filter arm=<id>|task=<label>|seed=<n>] [--collect-only]
 *
 * Each job replays one (arm, task, seed) evolution bit-exactly (asserted against the
 * stored generation rows) and re-measures the champion at 23 checkpoint generations with
 * 16 fresh lifetimes each, on draws shared across arms (paired). Job outputs land in
 * <run>/relearn/<jobId>.json; a final collection pass writes <run>/relearn.json. */
import { fork } from "node:child_process";
import { readFileSync, writeFileSync, existsSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join, resolve } from "node:path";
import { expandE1Jobs } from "./jobs.mjs";
import { CHECKPOINTS, DRAWS, SEED_OFFSET } from "./remeasure-worker.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));

function parseArgs(argv) {
  const args = { workers: 3, resume: true, dryRun: false, filter: [], runDir: null, collectOnly: false };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--workers") args.workers = +argv[++i];
    else if (a === "--no-resume") args.resume = false;
    else if (a === "--dry-run") args.dryRun = true;
    else if (a === "--collect-only") args.collectOnly = true;
    else if (a === "--filter") args.filter.push(argv[++i]);
    else args.runDir = resolve(a);
  }
  if (!args.runDir) throw new Error("usage: node sweep/e1/remeasure.mjs results/<run_id> [flags]");
  return args;
}

function collect(runDir, manifest, jobs) {
  const out = { run_id: manifest.run_id, draws: DRAWS, seed_offset: SEED_OFFSET,
    checkpoints: CHECKPOINTS.filter((g) => g < manifest.sweep.generations), by_arm: {} };
  let done = 0;
  for (const j of jobs) {
    const p = join(runDir, "relearn", `${j.jobId}.json`);
    if (!existsSync(p)) continue;
    const r = JSON.parse(readFileSync(p, "utf8"));
    done++;
    const arm = (out.by_arm[r.arm_id] ??= {});
    const task = (arm[r.task] ??= {});
    task[r.evo_seed] = r.checkpoints.map((c) => ({ gen: c.gen, acc: c.acc, sd: c.sd }));
  }
  writeFileSync(join(runDir, "relearn.json"), JSON.stringify(out, null, 1));
  console.log(`relearn.json: ${done}/${jobs.length} runs collected`);
  return done;
}

async function main() {
  const args = parseArgs(process.argv);
  const manifest = JSON.parse(readFileSync(join(args.runDir, "manifest.resolved.json"), "utf8"));
  let jobs = expandE1Jobs(manifest);
  const allJobs = jobs;
  if (args.collectOnly) { collect(args.runDir, manifest, allJobs); return; }
  for (const f of args.filter) {
    const [k, v] = f.split("=");
    if (k === "arm") jobs = jobs.filter((j) => j.armId === v);
    else if (k === "task") jobs = jobs.filter((j) => j.spec.label === v);
    else if (k === "seed") jobs = jobs.filter((j) => j.evoSeedIdx === +v);
    else throw new Error(`unknown filter ${f}`);
  }
  if (args.resume) jobs = jobs.filter((j) => !existsSync(join(args.runDir, "relearn", `${j.jobId}.json`)));
  console.log(`remeasure: ${jobs.length} jobs to run`);
  if (args.dryRun) { for (const j of jobs) console.log(" ", j.jobId); return; }
  const queue = [...jobs], running = new Set(), retries = new Map();
  let failed = 0, doneCount = 0;
  const t0 = Date.now();
  await new Promise((resolveAll) => {
    const pump = () => {
      if (!queue.length && !running.size) return resolveAll();
      while (queue.length && running.size < args.workers) {
        const job = queue.shift();
        const child = fork(join(HERE, "remeasure-worker.mjs"), [], { execArgv: ["--max-old-space-size=512"] });
        running.add(child);
        child.on("message", (m) => {
          if (m.type === "failed") console.error(`${job.jobId}: ${m.error.split("\n")[0]}`);
        });
        child.on("exit", (code) => {
          running.delete(child);
          if (code === 0) {
            doneCount++;
            if (doneCount % 25 === 0 || doneCount === jobs.length) {
              const el = (Date.now() - t0) / 1000;
              console.log(`  ${doneCount}/${jobs.length} done, ${el.toFixed(0)} s, eta ${(el / doneCount * (jobs.length - doneCount) / 60).toFixed(1)} min`);
            }
          } else {
            const n = (retries.get(job.jobId) ?? 0) + 1;
            retries.set(job.jobId, n);
            if (n <= 1) queue.push(job);
            else { failed++; console.error(`job ${job.jobId} failed twice, abandoned`); }
          }
          pump();
        });
        child.send({ type: "job", job, runDir: args.runDir, manifest });
      }
    };
    pump();
  });
  console.log(`finished: ${doneCount} done, ${failed} failed`);
  collect(args.runDir, manifest, allJobs);
  if (failed) process.exit(2);
}

main().catch((e) => { console.error(e); process.exit(1); });
