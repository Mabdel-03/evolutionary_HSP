/* E1 (sweep/e1): task specs restore the simulator's globals and reproduce mkTask at the
 * family defaults; the credit-mass split; the one-step measured lifetime agrees with a
 * full measured lifetime bit-exactly for every admitted rule; the E1 loop at the default
 * wedge/teacher specs replays the stored stage1_mode2 rows; manifest validation. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { mkRng, mkStreams } from "../src/core/prng.js";
import { mkTask, TASK_WEDGE, TASK_NOISE } from "../src/core/tasks.js";
import { setNONLIN } from "../src/core/nonlin.js";
import { seedPop } from "../src/core/evolution.js";
import { train } from "../src/core/legacy.js";
import { trainLegacyProjected } from "../src/core/legacyProjected.js";
import { trainWithRule } from "../src/plasticity/pipeline.js";
import { mkTaskSpec, normalizeSpec, taskGeometry, wedgeOf } from "../sweep/e1/tasks.mjs";
import { measuredLifetime, splitMass, runEvolutionE1, compositeGauss, LEGACY_IDS }
  from "../sweep/e1/evolve.mjs";
import { validateE1, expandE1Jobs } from "../sweep/e1/jobs.mjs";
import { readShard } from "../sweep/logging.mjs";

const REPO = new URL("..", import.meta.url).pathname;
const SIM = { neurons: 8, signed_mask: true, dales_law: false, initial_density: 0.5,
  nonlin: "relu", update_clip: 5, inner_steps: 50, heldout_examples: 48 };
const ARMS = {
  frozen: { eta: 0, gamma: 0 }, oracle_gradient: { eta: 0.04, gamma: 0.01 },
  hebbian: { eta: 0.01, gamma: 0 }, hsp_first_last_projected: { eta: 0.05, gamma: 0.01 },
  hsp_late_only: { eta: 0.05, gamma: 0.01 }, hsp_late_minus_early: { eta: 0.2, gamma: 0 },
  hsp_error_gated: { eta: 0.05, gamma: 0.0025 }, hsp_first_last: { eta: 0.05, gamma: 0.01 },
  hsp_first_last_legacy_projected: { eta: 0.05, gamma: 0.01 },
  oja: { eta: 0.04, gamma: 0.04 }, stdp_pair: { eta: 0.0025, gamma: 0.001, tau_plus: 0.5, tau_minus: 0.5 },
  hsp_first_last_reserved_injection: { eta: 0.05, gamma: 0.01 },
};
const armOf = (id) => ({ arm_id: id, rule: { id, ...ARMS[id] } });

test("default specs reproduce mkTask bit-exactly; the globals are restored", () => {
  const w0 = TASK_WEDGE, p0 = TASK_NOISE;
  for (const family of ["half", "wedge", "nwedge", "teacher", "xor"]) {
    const a = mkTask(mkRng(7), family);
    const b = mkTaskSpec(mkRng(7), normalizeSpec({ label: "t", family }));
    assert.deepEqual(b, a, family);
  }
  const narrow = mkTaskSpec(mkRng(9), normalizeSpec({ label: "w15", family: "wedge", wedge: [1, 12] }));
  assert.equal(narrow.w, Math.PI / 12);
  assert.equal(wedgeOf({ wedge: [1, 3] }), Math.PI / 3);
  assert.equal(wedgeOf({ wedge: [5, 12] }), 5 * Math.PI / 12);
  const noisy = mkTaskSpec(mkRng(9), normalizeSpec({ label: "nw", family: "nwedge", wedge: [1, 4], noise: 0.3 }));
  assert.equal(noisy.w, Math.PI / 4);
  assert.equal(noisy.p, 0.3);
  assert.equal(TASK_WEDGE, w0);
  assert.equal(TASK_NOISE, p0);
  assert.throws(() => normalizeSpec({ label: "x", family: "half", wedge: [1, 3] }));
  assert.throws(() => normalizeSpec({ label: "x", family: "wedge", noise: 0.1 }));
  assert.throws(() => normalizeSpec({ label: "x", family: "wedge", wedge: [3, 2] }));
  assert.throws(() => normalizeSpec({ label: "x_y", family: "wedge" }));
});

test("task geometry separates the wedge ladder by +1 share, not by crossings", () => {
  const g = (spec) => taskGeometry(normalizeSpec(spec), { draws: 4, n: 2000 });
  const half = g({ label: "half", family: "half" });
  const w15 = g({ label: "w15", family: "wedge", wedge: [1, 12] });
  const w60 = g({ label: "w60", family: "wedge", wedge: [1, 3] });
  const xor = g({ label: "xor", family: "xor" });
  assert.equal(half.crossings, 2);
  assert.equal(w15.crossings, 2);
  assert.equal(xor.crossings, 4);
  assert.ok(Math.abs(half.share - 0.5) < 0.01);
  assert.ok(Math.abs(w15.share - 1 / 12) < 0.01);
  assert.ok(Math.abs(w60.share - 1 / 3) < 0.01);
  assert.ok(w15.majority > w15.line_ceiling, "at pi/12 the constant answer beats the best line");
  assert.ok(half.line_ceiling > 0.98);
});

test("splitMass buckets |credit| by the receiver's event count", () => {
  const E = { n: 4, eI: Int32Array.from([0, 1, 2, 1]), eJ: Int32Array.from([3, 3, 3, 0]) };
  const cnt = Uint8Array.from([1, 2, 0, 1]);
  const m = splitMass(Float64Array.from([1, -2, 3, 4]), cnt, E);
  assert.deepEqual(m, { zero: 3, one: 1, two: 6 });
});

test("the one-step measured lifetime equals a full measured lifetime for every admitted rule", () => {
  setNONLIN("relu");
  const N = 8;
  const M = seedPop(N, 1, 0.5, true, mkRng(3))[0];
  const spec = normalizeSpec({ label: "w60", family: "wedge" });
  const task = mkTaskSpec(mkRng(5), spec);
  const ctx = [0, 0, 0, 99, 0];
  for (const id of Object.keys(ARMS)) {
    const arm = armOf(id);
    const res = measuredLifetime(arm, SIM, M, N, task, mkStreams(11), mkStreams(11), ctx);
    // reference: one full lifetime with measurement on, fresh streams at the same contexts
    const S = mkStreams(11);
    const gW = S.gauss("weights", ...ctx), gS = S.gauss("samples", ...ctx);
    let ref;
    if (LEGACY_IDS.includes(id)) {
      const fn = id === "hsp_first_last" ? train : trainLegacyProjected;
      const nnz = M.flat().filter((v) => v !== 0).length;
      ref = fn(M, N, 50, arm.rule.eta, arm.rule.gamma, 5, task, compositeGauss(nnz, gW, gS), { measure: true });
    } else {
      const { id: _, ...ruleParams } = arm.rule;
      ref = trainWithRule(M, N, 50, arm.rule.eta, arm.rule.gamma, 5, task, gS,
        { ruleId: id, ruleParams, gInit: gW, ruleRng: S.uniform("rule", ...ctx), measure: true });
    }
    assert.deepEqual(res.W, ref.W, `${id}: W`);
    assert.equal(res.hebb, ref.hebb, `${id}: hebb`);
    assert.equal(res.hetero, ref.hetero, `${id}: hetero`);
    assert.equal(res.align, ref.align, `${id}: align`);
    if (!LEGACY_IDS.includes(id)) assert.equal(res.sign_agree, ref.signAgree, `${id}: signAgree`);
    assert.equal(res.measured, 48, `${id}: measured samples`);
    assert.ok(Math.abs(res.n_one + res.n_two - (res.hebb + res.hetero)) < 1e-12, `${id}: fired/N identity`);
    if (id === "frozen") {
      assert.equal(res.mass_one + res.mass_two + res.mass_zero, 0);
      assert.equal(res.mass_share, null);
    } else {
      assert.ok(res.mass_one + res.mass_two > 0, `${id}: some credit mass`);
      assert.equal(res.mass_zero, 0, `${id}: silent receivers carry no credit`);
    }
    if (["hsp_late_only", "hsp_late_minus_early", "hsp_error_gated"].includes(id)) {
      assert.equal(res.mass_one, 0, `${id}: late-gated rules put no mass on one-event receivers`);
      assert.equal(res.mass_share, 1);
    }
  }
});

test("E1 refuses rules with cross-sample state and arms with modules", () => {
  const base = JSON.parse(readFileSync(join(REPO, "sweep/manifests/e1_smoke.json"), "utf8"));
  assert.ok(validateE1(base).ok, validateE1(base).errors.join("; "));
  const bad = JSON.parse(JSON.stringify(base));
  bad.sweep.arms.push({ arm_id: "bcm", rule: { id: "bcm", eta: 0.04, gamma: 0.001 } });
  bad.sweep.arms.push({ arm_id: "dev", rule: { id: "hsp_late_only" }, development: { homeostatic_scaling: {} } });
  bad.sweep.tasks.push({ label: "w60", family: "wedge" });
  const v = validateE1(bad);
  assert.ok(!v.ok);
  assert.ok(v.errors.some((e) => /bcm/.test(e)));
  assert.ok(v.errors.some((e) => /plain rules only/.test(e)));
  assert.ok(v.errors.some((e) => /duplicate task label/.test(e)));
  const jobs = expandE1Jobs(base);
  assert.equal(jobs.length, base.sweep.arms.length * base.sweep.tasks.length * base.sweep.seeds);
  assert.equal(new Set(jobs.map((j) => j.jobId)).size, jobs.length);
});

/* The stored run's raw shards are gitignored; the replay check runs where they exist. */
const mode2Dir = (() => {
  const hits = readdirSync(join(REPO, "results")).filter((d) => /^\d{8}_stage1_mode2_[0-9a-f]{16}$/.test(d));
  return hits.length === 1 ? join(REPO, "results", hits[0]) : null;
})();
const shardOf = (arm, family) => mode2Dir && join(mode2Dir, "raw", `${arm}__${family}__e0.generations.jsonl.gz`);
const haveShards = mode2Dir && existsSync(shardOf("hsp_first_last", "wedge"));

test("E1 at the default wedge/teacher specs replays stage1_mode2 bit-exactly",
  { skip: !haveShards && "stage1_mode2 raw shards not present" }, async () => {
  const manifest = JSON.parse(readFileSync(join(mode2Dir, "manifest.resolved.json"), "utf8"));
  const cases = [["hsp_first_last", "wedge", 0, 11], ["hsp_first_last_projected", "wedge", 0, 11],
    ["hsp_error_gated", "teacher", 1, 6]];
  for (const [armId, family, taskIdx, generations] of cases) {
    const arm = manifest.sweep.arms.find((a) => a.arm_id === armId);
    const stored = [];
    for await (const r of readShard(shardOf(armId, family))) if (r.gen < generations) stored.push(r);
    assert.ok(stored.length >= 2, `${armId}: stored rows`);
    const rows = [];
    runEvolutionE1({ runSeed: manifest.experiment.seed, sim: manifest.simulation,
      evo: manifest.sweep.evo, arm, evoSeedIdx: 0, taskIdx,
      spec: { label: family, family }, generations, onGeneration: (rec) => rows.push(rec) });
    for (const s of stored) {
      const r = rows[s.gen];
      for (const k of ["champ_fit", "champ_err", "mean_fit", "dens"]) {
        assert.equal(r[k], s[k], `${armId}/${family} gen ${s.gen}: ${k}`);
      }
      assert.ok(r.hebb + r.hetero > 0 && r.hebb + r.hetero <= 1);
    }
  }
});
