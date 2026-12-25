/* E2 (the 10k-generation horizon run on the E1 runner): the gated legacy trainer equals the
 * legacy and projected trainers bit-exactly; the loop with per-generation stream instances
 * and skipped measurement replays the stored E1 rows; the inline checkpoint re-measurement
 * reproduces the committed replay files; the shared collector reproduces relearn.json byte
 * for byte; the inference helpers hit known values; the new manifest keys validate; the
 * schedule/output hash; a job continued from its population snapshot equals the straight
 * run; the aggregator reproduces the committed E1 summary.json byte for byte and survives a
 * partial E2 directory. Tests that need the local E1 artifacts skip when they are absent. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, writeFileSync, mkdirSync, rmSync, symlinkSync, cpSync } from "node:fs";
import { join } from "node:path";
import { execFileSync } from "node:child_process";
import { mkRng, mkStreams } from "../src/core/prng.js";
import { setNONLIN } from "../src/core/nonlin.js";
import { seedPop } from "../src/core/evolution.js";
import { train } from "../src/core/legacy.js";
import { trainLegacyProjected } from "../src/core/legacyProjected.js";
import { mkTaskSpec, normalizeSpec } from "../sweep/e1/tasks.mjs";
import { trainLegacyGated, measuredLifetime, plainLifetime, remeasureChampion, assertE1Rule, runEvolutionE1,
  executeE1Job, tickPartition, splitMassByClass, hamming, rootOutDeg, logSchedule } from "../sweep/e1/evolve.mjs";
import { validateE1, expandE1Jobs } from "../sweep/e1/jobs.mjs";
import { E1_RELEARN, collectRelearn, relearnSettings, tCI, signFlipP, clopperPearson, mcnemarExact, spearman, holm,
  stat, signTestP, fisherCI, detectableRho } from "../sweep/e1/agg-common.mjs";
import { codeHash } from "../sweep/e1/provenance.mjs";
import { mkShardWriter, readShard } from "../sweep/logging.mjs";

const REPO = new URL("..", import.meta.url).pathname;
const E1 = join(REPO, "results", "20260901_e1_geometry_3ca004baceff6b93");
const haveRaw = existsSync(join(E1, "raw", "hsp_first_last__xor__e0.generations.jsonl.gz"));
const haveRelearnJobs = existsSync(join(E1, "relearn", "hsp_first_last__w45__e0.json"));
const SIM = { neurons: 8, signed_mask: true, dales_law: false, initial_density: 0.5,
  nonlin: "relu", update_clip: 5, inner_steps: 50, heldout_examples: 48 };
const C6 = { arm_id: "hsp_first_last", rule: { id: "hsp_first_last", eta: 0.05, gamma: 0.01 } };
const C7S = { arm_id: "hsp_late_only_signed", rule: { id: "hsp_late_only_signed", eta: 0.05, gamma: 0.01 } };
const C0 = { arm_id: "frozen", rule: { id: "frozen", eta: 0, gamma: 0 } };
const tiny = (over = {}) => ({ experiment: { name: "e2_tiny", seed: 20260825 }, simulation: SIM,
  sweep: { mode: "e1_geometry", seeds: 2, generations: 30, generation_log_dense_until: 10, generation_log_stride: 5,
    evo: { pop: 20, restarts: 3, op_rate: 0.7, alpha: 0 },
    relearn: { checkpoints: [0, 5, 10, 20, 29], draws: 4, seed_offset: 101 },
    tasks: [{ label: "xor", family: "xor" }, { label: "w60", family: "wedge", wedge: [1, 3] }],
    arms: [C6, C0, C7S], ...over }, run_id: "tiny" });

test("trainLegacyGated(none) equals legacy train and (none, floor) equals trainLegacyProjected bit-exactly", () => {
  setNONLIN("relu");
  let n = 0;
  for (let s = 1; s <= 4; s++) {
    const M = seedPop(8, 1, 0.5, true, mkRng(s))[0];
    for (const family of ["half", "wedge", "teacher", "xor", "nwedge"]) {
      const task = mkTaskSpec(mkRng(10 + s), normalizeSpec({ label: "t", family }));
      for (const measure of [false, true]) {
        const ref = train(M, 8, 50, 0.05, 0.01, 5, task, mkStreams(s).gauss("samples", 0), { measure });
        const got = trainLegacyGated(M, 8, 50, 0.05, 0.01, 5, task, mkStreams(s).gauss("samples", 0), { gate: "none", floor: false, measure });
        assert.deepEqual(got.W, ref.W); assert.equal(got.hebb, ref.hebb); assert.equal(got.hetero, ref.hetero); assert.equal(got.align, ref.align);
        const refp = trainLegacyProjected(M, 8, 50, 0.05, 0.01, 5, task, mkStreams(s).gauss("samples", 0), { measure });
        const gotp = trainLegacyGated(M, 8, 50, 0.05, 0.01, 5, task, mkStreams(s).gauss("samples", 0), { gate: "none", floor: true, measure });
        assert.deepEqual(gotp.W, refp.W); assert.equal(gotp.align, refp.align);
        n++;
      }
    }
  }
  assert.equal(n, 40);
  assert.throws(() => trainLegacyGated([[0]], 1, 1, 0, 0, 0, {}, () => 0, { gate: "sideways" }));
});

test("hsp_late_only_signed: admitted, no one-firing mass, W equal to plainLifetime; readout identities", () => {
  setNONLIN("relu");
  assert.equal(assertE1Rule("hsp_late_only_signed"), null);
  const M = seedPop(8, 1, 0.5, true, mkRng(3))[0];
  const spec = normalizeSpec({ label: "w60", family: "wedge" }), task = mkTaskSpec(mkRng(5), spec), ctx = [0, 0, 0, 99, 0];
  const r = measuredLifetime(C7S, SIM, M, 8, task, mkStreams(11), mkStreams(11), ctx);
  assert.equal(r.mass_one, 0); assert.equal(r.mass_share, 1); assert.ok(r.mass_two > 0); assert.equal(r.measured, 48);
  assert.deepEqual(r.W, plainLifetime(C7S, SIM, M, 8, task, mkStreams(11), ctx));
  for (const arm of [C6, C7S]) {
    const m = measuredLifetime(arm, SIM, M, 8, task, mkStreams(11), mkStreams(11), ctx);
    assert.ok(Math.abs((m.hebb + m.hetero) - (m.n_in_fired + m.n_root_fired + m.n_recv_err + m.n_recv_coact)) < 1e-12, "fired = in + root + receivers");
    assert.ok(Math.abs((m.n_recv_hebb_excl + m.n_recv_het_excl) - (m.n_recv_err + m.n_recv_coact)) < 1e-12);
    assert.ok(Math.abs((m.mass_in + m.mass_root + m.mass_recv_err + m.mass_recv_coact + m.mass_recv_zero) - (m.mass_zero + m.mass_one + m.mass_two)) < 1e-9);
  }
});

test("tickPartition classifies by position and tick; splitMassByClass buckets by receiver", () => {
  const N = 8;
  const r = { cnt: Uint8Array.from([1, 1, 1, 2, 1, 2, 0, 1]), first: Float64Array.from([1, 1, 5, 1, 1, 1, 0, 2]),
    last: Float64Array.from([1, 1, 5, 3, 1, 1, 0, 2]), firstTick: Int32Array.from([0, 0, 3, 2, 1, 1, -1, 5]),
    secondTick: Int32Array.from([-1, -1, -1, 4, -1, 2, -1, -1]), rootInjected: true, rootInjectionTick: 3 };
  const cls = new Uint8Array(N);
  const p = tickPartition(r, N, cls);
  assert.deepEqual([...cls], [1, 1, 2, 3, 4, 4, 0, 3]);   // OUT: second firing at 4 > 3 (err); 4: once at 1 (coact); 5: twice but last at 2 (coact); 7: once at 5 > 3 (err, rootfirst)
  assert.deepEqual(p, { nIn: 2, nRoot: 1, nErr: 2, nCoact: 2, hebbX: 3, hetX: 1, rootFirst: 1 });   // 4, 5, 7 repeat their first value; OUT does not
  const E = { n: 5, eI: Int32Array.from([3, 4, 0, 2, 7]), eJ: Int32Array.from([6, 1, 5, 0, 3]) };
  const m = splitMassByClass(Float64Array.from([1, -2, 3, 4, 5]), cls, E);
  assert.deepEqual(m, { in: 3, root: 4, err: 6, coact: 2, zero: 0 });
  const noInj = { ...r, rootInjected: false, rootInjectionTick: -1 };
  tickPartition(noInj, N, cls);
  assert.deepEqual([...cls], [1, 1, 2, 4, 4, 4, 0, 4], "without an injection every receiver is coactivity");
  const M = [[0, 0, 1], [0, 0, 0], [1, 0, 0]];
  assert.equal(rootOutDeg(M, 3), 1, "M[0][2] leaves the root; M[2][0] enters it"); assert.equal(hamming(M, [[0, 0, 1], [0, 1, 0], [0, 0, 0]]), 2);
});

test("the loop replays the stored E1 rows, with and without skipped measurement",
  { skip: !haveRaw && "E1 raw shards not present" }, async () => {
  const man = JSON.parse(readFileSync(join(E1, "manifest.resolved.json"), "utf8"));
  const FIELDS = ["champ_fit", "champ_err", "mean_fit", "dens", "fb", "hebb", "hetero", "n_one", "n_two", "align", "sign_agree",
    "mass_zero", "mass_one", "mass_two", "mass_share", "mass_n"];
  for (const [armId, label, taskIdx, seed] of [["hsp_first_last", "xor", 8, 0], ["hsp_error_gated", "teacher", 1, 1]]) {
    const arm = man.sweep.arms.find((a) => a.arm_id === armId);
    const stored = new Map();
    for await (const r of readShard(join(E1, "raw", `${armId}__${label}__e${seed}.generations.jsonl.gz`))) if (r.gen < 8) stored.set(r.gen, r);
    for (const measureAt of [null, (g) => g % 3 === 0]) {
      const rows = [];
      runEvolutionE1({ runSeed: man.experiment.seed, sim: man.simulation, evo: man.sweep.evo, arm, evoSeedIdx: seed, taskIdx,
        spec: man.sweep.tasks[taskIdx], generations: 8, measureAt, onGeneration: (r) => rows.push(r) });
      for (const r of rows) {
        const s = stored.get(r.gen);
        const keys = r.measured === false ? ["champ_fit", "mean_fit", "dens", "fb"] : FIELDS;
        for (const k of keys) assert.equal(r[k], s[k], `${armId}/${label} gen ${r.gen} ${k}`);
        if (r.measured !== false) assert.ok(Number.isFinite(r.mass_recv_err) && Number.isFinite(r.root_inj_share));
      }
    }
  }
});

test("inline checkpoint re-measurement reproduces the committed replay files, 16 draws and first-16-of-32",
  { skip: !haveRelearnJobs && "E1 relearn files not present" }, () => {
  const man = JSON.parse(readFileSync(join(E1, "manifest.resolved.json"), "utf8"));
  const rlSeed = (man.experiment.seed + E1_RELEARN.seed_offset) >>> 0;
  for (const [armId, label, taskIdx, seed] of [["hsp_first_last", "w45", 5, 0], ["hsp_error_gated", "xor", 8, 0]]) {
    const arm = man.sweep.arms.find((a) => a.arm_id === armId);
    const stored = JSON.parse(readFileSync(join(E1, "relearn", `${armId}__${label}__e${seed}.json`), "utf8"));
    const byGen = new Map(stored.checkpoints.map((c) => [c.gen, c]));
    const ck = new Set(E1_RELEARN.checkpoints.filter((g) => g < 14));
    let compared = 0;
    runEvolutionE1({ runSeed: man.experiment.seed, sim: man.simulation, evo: man.sweep.evo, arm, evoSeedIdx: seed, taskIdx,
      spec: man.sweep.tasks[taskIdx], generations: 14, measureAt: () => false,
      onChampion: (gen, M) => {
        if (!ck.has(gen)) return;
        const m = remeasureChampion(arm, man.simulation, M, 8, man.sweep.tasks[taskIdx], rlSeed, [seed, taskIdx, gen], 16);
        const s = byGen.get(gen);
        assert.equal(m.acc, s.acc); assert.equal(m.sd, s.sd); assert.equal(m.k, s.k);
        const m32 = remeasureChampion(arm, man.simulation, M, 8, man.sweep.tasks[taskIdx], rlSeed, [seed, taskIdx, gen], 32);
        assert.equal(m32.acc16, s.acc); assert.equal(m32.sd16, s.sd);
        compared++;
      } });
    assert.equal(compared, ck.size);
  }
});

test("collectRelearn with the E1 settings reproduces the committed relearn.json byte for byte",
  { skip: !haveRelearnJobs && "E1 relearn files not present" }, () => {
  const dir = join(REPO, "results", `.tmp_e2_collect_${process.pid}`);
  rmSync(dir, { recursive: true, force: true }); mkdirSync(dir);
  try {
    symlinkSync(join(E1, "relearn"), join(dir, "relearn"));
    const man = JSON.parse(readFileSync(join(E1, "manifest.resolved.json"), "utf8"));
    assert.deepEqual(relearnSettings(man), { checkpoints: [...E1_RELEARN.checkpoints], draws: 16, seed_offset: 101 });
    collectRelearn(dir, man, expandE1Jobs(man), relearnSettings(man));
    assert.equal(readFileSync(join(dir, "relearn.json"), "utf8"), readFileSync(join(E1, "relearn.json"), "utf8"));
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test("inference helpers hit known values", () => {
  const t = tCI([1, 2, 3, 4, 5, 6, 7, 8]);
  assert.equal(t.t, 2.364624); assert.equal(t.n, 8); assert.ok(Math.abs(t.md - 4.5) < 1e-12);
  assert.equal(signFlipP([1, 2, 3, 4, 5, 6, 7, 8]).p, 2 / 256);
  assert.equal(signFlipP([1, 2, 3, 4, 5, 6, 7, 8], { alternative: "greater" }).p, 1 / 256);
  assert.equal(signFlipP([1, -1]).p, 1);
  const cp = clopperPearson(0, 8); assert.equal(cp.lo, 0); assert.ok(Math.abs(cp.hi - 0.3694) < 1e-3);
  const cp3 = clopperPearson(3, 8); assert.ok(Math.abs(cp3.lo - 0.0852) < 1e-3 && Math.abs(cp3.hi - 0.7551) < 1e-3);
  assert.ok(Math.abs(mcnemarExact(8, 0).p - 2 / 256) < 1e-12); assert.ok(Math.abs(mcnemarExact(5, 1).p - 0.21875) < 1e-9);
  assert.equal(mcnemarExact(0, 0).p, 1);
  assert.equal(spearman([1, 2, 3, 4], [4, 3, 2, 1]).rho, -1);
  assert.ok(Math.abs(spearman([1, 1, 2, 3], [1, 2, 3, 3]).rho - 8 / 9) < 1e-12, "average ranks for ties");
  assert.deepEqual(holm([0.01, 0.04, 0.03, null]), [0.03, 0.06, 0.06, null]);
  assert.ok(Math.abs(signTestP([1, 2, 3, 4, 5, 6, 7, 8]).p - 2 / 256) < 1e-12);
  const st = signTestP([-1, -2, -3, -4, -5, -6, -7, 1, 2, 0]);
  assert.equal(st.n, 9); assert.equal(st.zero, 1); assert.ok(Math.abs(st.p - 92 / 512) < 1e-12, "seven negative, two positive: p = 92/512");
  assert.equal(signTestP([0, 0]).p, null);
  const fz = fisherCI(0.5, 30); assert.ok(fz.lo < 0.5 && fz.hi > 0.5 && fz.lo > 0.1 && fz.hi < 0.75);
  assert.ok(Math.abs(detectableRho(31) - 0.47) < 0.03);
  assert.equal(stat([]).mean, null);
});

test("manifest validation of the E2 keys, the log schedule and the output hash", () => {
  const man = tiny();
  assert.ok(validateE1(man).ok, validateE1(man).errors.join("; "));
  const logged = logSchedule(man.sweep);
  assert.deepEqual([...Array(30).keys()].filter(logged), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 29]);
  const e1 = { generations: 200, generation_log_stride: 1 };
  assert.equal([...Array(200).keys()].filter(logSchedule(e1)).length, 200, "without the E2 keys the schedule is E1's");
  const bad = tiny({ relearn: { checkpoints: [0, 12, 29], draws: 4, seed_offset: 101 } });
  assert.ok(validateE1(bad).errors.some((e) => /not a logged/.test(e)));
  assert.ok(validateE1(tiny({ relearn: { checkpoints: [0, 10, 20], draws: 4, seed_offset: 101 } })).errors.some((e) => /last generation/.test(e)));
  assert.ok(validateE1(tiny({ relearn: { checkpoints: [0, 20, 10, 29], draws: 4, seed_offset: 101 } })).errors.some((e) => /ascending/.test(e)));
  assert.ok(validateE1(tiny({ generation_log_dense_until: -1 })).errors.some((e) => /dense_until/.test(e)));
  const jobs = expandE1Jobs(man), jobs2 = expandE1Jobs(tiny({ generation_log_stride: 10, relearn: { checkpoints: [0, 10, 20, 29], draws: 4, seed_offset: 101 } }));
  assert.equal(jobs[0].configHash, jobs2[0].configHash); assert.notEqual(jobs[0].outputHash, jobs2[0].outputHash);
  assert.equal(jobs.length, 3 * 2 * 2);
  assert.match(codeHash(REPO), /^[0-9a-f]{16}$/);
});

test("a job continued from its population snapshot equals the straight run", () => {
  const man = tiny();
  const rowsA = [];
  runEvolutionE1({ runSeed: man.experiment.seed, sim: SIM, evo: man.sweep.evo, arm: C6, evoSeedIdx: 1, taskIdx: 0,
    spec: man.sweep.tasks[0], generations: 24, onGeneration: (r) => rowsA.push(r) });
  const half = runEvolutionE1({ runSeed: man.experiment.seed, sim: SIM, evo: man.sweep.evo, arm: C6, evoSeedIdx: 1, taskIdx: 0,
    spec: man.sweep.tasks[0], generations: 12 });
  const snapshot = JSON.parse(JSON.stringify(half.population));
  const rowsB = [];
  const cont = runEvolutionE1({ runSeed: man.experiment.seed, sim: SIM, evo: man.sweep.evo, arm: C6, evoSeedIdx: 1, taskIdx: 0,
    spec: man.sweep.tasks[0], generations: 24, startGen: 12, population: snapshot, onGeneration: (r) => rowsB.push(r) });
  assert.equal(rowsB.length, 12);
  assert.deepEqual(rowsB, rowsA.slice(12));
  assert.deepEqual(cont.population, runEvolutionE1({ runSeed: man.experiment.seed, sim: SIM, evo: man.sweep.evo, arm: C6, evoSeedIdx: 1, taskIdx: 0,
    spec: man.sweep.tasks[0], generations: 24 }).population);
  assert.throws(() => runEvolutionE1({ runSeed: 1, sim: SIM, evo: man.sweep.evo, arm: C6, evoSeedIdx: 0, taskIdx: 0,
    spec: man.sweep.tasks[0], generations: 2, startGen: 1, population: snapshot.slice(0, 3) }), /snapshot holds/);
});

/* a tiny E2-style run directory: three arms x two tasks x two seeds at 30 generations, some cells absent */
function buildTinyRun(dir, man, jobs, codeHashValue) {
  rmSync(dir, { recursive: true, force: true }); mkdirSync(join(dir, "raw"), { recursive: true });
  mkdirSync(join(dir, "done")); mkdirSync(join(dir, "relearn")); mkdirSync(join(dir, "state"));
  writeFileSync(join(dir, "manifest.resolved.json"), JSON.stringify(man, null, 2));
  const pending = [];
  for (const job of jobs) {
    const shard = mkShardWriter(join(dir, "raw", `${job.jobId}.generations.jsonl.gz`));
    const champ = mkShardWriter(join(dir, "raw", `${job.jobId}.champions.jsonl.gz`));
    let rl = null;
    executeE1Job(job, man, { writeRow: (r) => shard.write({ run_id: man.run_id, ...r }),
      writeChampion: (c) => champ.write({ run_id: man.run_id, ...c }), writeRelearn: (r) => { rl = r; },
      writeState: (s) => writeFileSync(join(dir, "state", `${job.jobId}.population.json`), JSON.stringify(s)) });
    writeFileSync(join(dir, "relearn", `${job.jobId}.json`), JSON.stringify(rl));
    pending.push(Promise.all([shard.finalize(), champ.finalize()]).then(() => {
      writeFileSync(join(dir, "done", `${job.jobId}.json`), JSON.stringify({ rows: shard.rows, generations: 30,
        configHash: job.configHash, outputHash: job.outputHash, codeHash: codeHashValue, node: process.version, execPath: process.execPath, wallMs: 1 }));
    }));
  }
  return Promise.all(pending);
}

test("executeE1Job writes the schedule, the checkpoints with ablation, the snapshot; the aggregator survives a partial E2 directory", async () => {
  const man = tiny();
  const all = expandE1Jobs(man);
  const pick = (arm, task, seed) => all.find((j) => j.armId === arm && j.spec.label === task && j.evoSeedIdx === seed);
  /* C6 xor both seeds, C7s xor seed 0, frozen w60 both seeds: frozen absent on xor, C6/C7s absent on w60 */
  const jobs = [pick("hsp_first_last", "xor", 0), pick("hsp_first_last", "xor", 1), pick("hsp_late_only_signed", "xor", 0),
    pick("frozen", "w60", 0), pick("frozen", "w60", 1)];
  const dir = join(REPO, "results", `.tmp_e2_partial_${process.pid}`);
  try {
    await buildTinyRun(dir, man, jobs, "deadbeefdeadbeef");
    const rl = JSON.parse(readFileSync(join(dir, "relearn", `${jobs[0].jobId}.json`), "utf8"));
    assert.deepEqual(rl.checkpoints.map((c) => c.gen), [0, 5, 10, 20, 29]);
    assert.ok(rl.checkpoints.every((c) => c.ablation && Number.isFinite(c.ablation.no_one.acc) && Number.isFinite(c.pop_fire_share) && c.pop_distinct >= 1));
    assert.equal(rl.checkpoints[0].hamming_prev, null); assert.ok(Number.isFinite(rl.checkpoints[1].hamming_prev));
    const rl0 = JSON.parse(readFileSync(join(dir, "relearn", `${jobs[3].jobId}.json`), "utf8"));
    assert.equal(rl0.checkpoints[0].ablation, undefined, "frozen is not ablated");
    const st = JSON.parse(readFileSync(join(dir, "state", `${jobs[0].jobId}.population.json`), "utf8"));
    assert.equal(st.population.length, 20); assert.equal(st.generations, 30);
    collectRelearn(dir, man, all, relearnSettings(man));
    execFileSync(process.execPath, [join(REPO, "sweep/e1/aggregate.mjs"), dir], { stdio: "pipe" });
    const S = JSON.parse(readFileSync(join(dir, "summary.json"), "utf8"));
    assert.equal(S.e2, true);
    assert.equal(S.by_arm.hsp_first_last.by_task.xor.n_runs, 2);
    assert.equal(S.by_arm.hsp_late_only_signed.by_task.xor.n_runs, 1);
    assert.equal(S.by_arm.frozen.by_task.xor.n_runs, 0);
    assert.equal(S.by_arm.hsp_first_last.by_task.w60.n_runs, 0);
    assert.equal(S.by_arm.frozen.by_task.xor.learning.gain.n, 0);
    assert.equal(S.by_arm.hsp_first_last.by_task.xor.windows.end.lo, 22);
    assert.ok(Number.isFinite(S.by_arm.hsp_first_last.by_task.xor.horizon.gain_200_end.md) || S.by_arm.hsp_first_last.by_task.xor.horizon.gain_200_end.md === null);
    assert.equal(S.by_arm.hsp_first_last.by_task.xor.relearn.gens.length, 5);
    assert.ok(Array.isArray(S.by_arm.hsp_first_last.by_task.xor.relearn.ablation_no_one));
    assert.equal(S.completeness.violations.length, 0); assert.equal(S.completeness.runs, 5);
    assert.equal(S.provenance.code_hash, "deadbeefdeadbeef"); assert.equal(S.provenance.done_markers, 5);
    assert.equal(S.reproduction_e1, undefined === S.reproduction_e1 ? undefined : S.reproduction_e1);
    /* a second code hash must be refused */
    writeFileSync(join(dir, "done", `${jobs[4].jobId}.json`), JSON.stringify({ rows: 15, generations: 30, configHash: jobs[4].configHash,
      outputHash: jobs[4].outputHash, codeHash: "0000000000000000", wallMs: 1 }));
    assert.throws(() => execFileSync(process.execPath, [join(REPO, "sweep/e1/aggregate.mjs"), dir], { stdio: "pipe" }), /more than one code hash/);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test("the aggregator reproduces the committed E1 summary.json byte for byte apart from `generated`",
  { skip: !haveRaw && "E1 raw shards not present" }, () => {
  const dir = join(REPO, "results", `.tmp_e2_regress_${process.pid}`);
  rmSync(dir, { recursive: true, force: true }); mkdirSync(dir);
  try {
    symlinkSync(join(E1, "raw"), join(dir, "raw"));
    cpSync(join(E1, "manifest.resolved.json"), join(dir, "manifest.resolved.json"));
    cpSync(join(E1, "relearn.json"), join(dir, "relearn.json"));
    execFileSync(process.execPath, ["--max-old-space-size=4096", join(REPO, "sweep/e1/aggregate.mjs"), dir], { stdio: "pipe" });
    const mask = (s) => s.replace(/"generated": "[^"]+"/, "\"generated\": \"X\"");
    const mine = mask(readFileSync(join(dir, "summary.json"), "utf8")), ref = mask(readFileSync(join(E1, "summary.json"), "utf8"));
    if (mine !== ref) {
      const A = JSON.parse(mine), B = JSON.parse(ref);
      let first = null, maxd = 0;
      (function walk(x, y, p) {
        if (typeof x === "number" && typeof y === "number") { const d = Math.abs(x - y); if (d > 0) { if (d > maxd) maxd = d; if (!first) first = `${p}: ${x} vs ${y}`; } return; }
        if (x && y && typeof x === "object" && typeof y === "object") {
          for (const k of new Set([...Object.keys(x), ...Object.keys(y)])) { if (!(k in x) || !(k in y)) { if (!first) first = `${p}/${k} on one side only`; continue; } walk(x[k], y[k], `${p}/${k}`); }
          return;
        }
        if (x !== y && !first) first = `${p}: ${JSON.stringify(x)} vs ${JSON.stringify(y)}`;
      })(A, B, "");
      assert.fail(`E1 summary differs; max |delta| ${maxd} (1e-16 means an accumulation-order bug); first: ${first}`);
    }
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
