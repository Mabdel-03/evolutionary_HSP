/* Spec §59 Dale's-law tests.
 *
 * Dale's law has two halves in this simulator and each needs its own proof:
 *
 *   STRUCTURAL — every column of M is sign-uniform, at birth AND after every generation
 *     of mutation. `mutateProt`'s Dale branch is what must maintain it, and the sweep's
 *     job is to keep handing it a live type vector.
 *   PLASTIC — no live synapse's effective coefficient M_ij*W_ij may change sign within a
 *     lifetime. The pipeline's W >= 0 floor guarantees it; the verbatim legacy train()
 *     deliberately violates it, and that violation is the +13.34pp the published Mode II
 *     table reports. Both directions are asserted here, because a contrast where the
 *     "violating" arm quietly stopped violating would look like a finding.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { RULES } from "../src/plasticity/rules.js";
import { trainDispatch, trainWithRule } from "../src/plasticity/pipeline.js";
import { buildEdges } from "../src/core/circuit.js";
import { signsFor, daleProject, seedPop } from "../src/core/evolution.js";
import { mkRng, mkGauss, mkStreams } from "../src/core/prng.js";
import { mkTask } from "../src/core/tasks.js";
import { setNONLIN } from "../src/core/nonlin.js";
import { daleCfgFor, daleSignVector, columnsUniform, assertDale, excitatoryFraction }
  from "../sweep/dale.mjs";
import { runEvolutionModeII, runLifetimeModeI } from "../sweep/modes.mjs";
import { rebuildInputs } from "./helpers/replay.js";
import { makeEngine } from "./helpers/extracted.js";

const N = 8;
const zeros = (n = N) => Array.from({ length: n }, () => new Array(n).fill(0));
const nnz = (M) => M.reduce((s, r) => s + r.filter((v) => v !== 0).length, 0);

/* ───────── the helper equivalence that lets src/core stay untouched ───────── */

test("daleSignVector(N, r, 0.5) reproduces the certified signsFor draw for draw", () => {
  for (const n of [4, 6, 8, 14]) for (const seed of [1, 777, 20260825, 20260828]) {
    assert.deepEqual(daleSignVector(n, mkRng(seed), 0.5), signsFor(n, mkRng(seed)),
      `n=${n} seed=${seed}`);
  }
});

test("a non-0.5 excitatory fraction shifts the E/I balance in the right direction", () => {
  const count = (p) => {
    const r = mkRng(4242);
    let exc = 0, tot = 0;
    for (let k = 0; k < 400; k++) for (const v of daleSignVector(N, r, p)) { tot++; if (v > 0) exc++; }
    return exc / tot;
  };
  assert.ok(Math.abs(count(0.5) - 0.5) < 0.03, "p=0.5 is balanced");
  assert.ok(Math.abs(count(0.8) - 0.8) < 0.03, "p=0.8 is 80% excitatory");
  assert.ok(Math.abs(count(0.2) - 0.2) < 0.03, "p=0.2 is 20% excitatory");
});

/* ───────── structural Dale ───────── */

test("daleProject preserves nnz(M) and yields sign-uniform columns", () => {
  for (let m = 0; m < 200; m++) {
    const r = mkRng(1000 + m);
    const M = seedPop(N, 1, 0.5, true, r)[0];
    const before = nnz(M);
    const S = daleSignVector(N, r, 0.5);
    daleProject(M, S);
    assert.equal(nnz(M), before, "projection must not add or remove an edge");
    assert.ok(columnsUniform(M).ok, "columns must be sign-uniform");
    assertDale(M, S, `mask ${m}`);
  }
});

test("columnsUniform / assertDale actually catch a violation", () => {
  const M = zeros();
  M[3][0] = 1; M[4][0] = -1;              // same sender, opposite signs
  const c = columnsUniform(M);
  assert.equal(c.ok, false);
  assert.equal(c.violations, 1);
  assert.throws(() => assertDale(M, [1, 1, 1, 1, 1, 1, 1, 1], "unit"), /contradicts/);
});

test("daleCfgFor: the arm overrides the simulation block, and off means off", () => {
  const sim = { dales_law: false };
  assert.equal(daleCfgFor({}, sim), null);
  assert.equal(daleCfgFor({}, { dales_law: true }).excFrac, 0.5);
  assert.equal(daleCfgFor({ dale: { enabled: true } }, sim).excFrac, 0.5);
  assert.equal(daleCfgFor({ dale: { enabled: true, excitatory_fraction: 0.8 } }, sim).excFrac, 0.8);
  assert.equal(daleCfgFor({ dale: { enabled: false } }, { dales_law: true }), null,
    "an arm may opt OUT of a Dale simulation block");
  assert.equal(daleCfgFor({ dale: { enabled: true } }, sim).init, "random");
});

/* The invariant `mutateProt`'s Dale branch must maintain, checked at EVERY generation of
 * a real Mode II run rather than only at seeding. */
test("Mode II under Dale: every genome stays column-uniform for the whole run", () => {
  const sim = { neurons: N, signed_mask: true, dales_law: true, initial_density: 0.5,
    nonlin: "relu", update_clip: 5, inner_steps: 20, heldout_examples: 24,
    task_families: ["wedge"] };
  const evo = { pop: 10, restarts: 1, op_rate: 0.7, alpha: 0 };
  const arm = { arm_id: "t", rule: { id: "hsp_first_last_projected", eta: 0.05, gamma: 0.01 } };
  let gens = 0;
  const out = runEvolutionModeII({ runSeed: 20260828, sim, evo, arm, evoSeedIdx: 0,
    family: "wedge", familyIdx: 0, generations: 10,
    onPopulation: (gen, mem) => {
      gens++;
      for (let a = 0; a < mem.length; a++) {
        const rec = mem[a];
        assert.ok(rec.S && rec.S.length === N, `gen ${gen} member ${a}: missing types`);
        for (const v of rec.S) assert.ok(v === 1 || v === -1);
        assertDale(rec.M, rec.S, `gen ${gen} member ${a}`);
        /* Aliasing is the likeliest silent failure: mutateProt flips a whole neuron with
         * `S[q] = -S[q]` IN PLACE, so a shared array would let one child rewrite the
         * elite's types with no mask edit to show for it. */
        for (let b = a + 1; b < mem.length; b++) {
          assert.notEqual(rec.S, mem[b].S, `gen ${gen}: members ${a}/${b} share an S array`);
        }
      }
    } });
  assert.equal(gens, 10);
  assert.ok(out.championSigns && out.championSigns.length === N);
  assertDale(out.championMask, out.championSigns, "champion");
});

test("Mode II with Dale off: types stay null and mixed-sign columns do occur", () => {
  const sim = { neurons: N, signed_mask: true, dales_law: false, initial_density: 0.5,
    nonlin: "relu", update_clip: 5, inner_steps: 20, heldout_examples: 24,
    task_families: ["wedge"] };
  const evo = { pop: 10, restarts: 1, op_rate: 0.7, alpha: 0 };
  const arm = { arm_id: "t", rule: { id: "hsp_first_last_projected", eta: 0.05, gamma: 0.01 } };
  let mixedSeen = 0, checked = 0;
  runEvolutionModeII({ runSeed: 20260828, sim, evo, arm, evoSeedIdx: 0, family: "wedge",
    familyIdx: 0, generations: 6,
    onPopulation: (gen, mem) => {
      for (const rec of mem) {
        assert.equal(rec.S, null, "no type vector when Dale is off");
        checked++;
        if (!columnsUniform(rec.M).ok) mixedSeen++;
      }
    } });
  assert.ok(mixedSeen > 0,
    `free-sign genomes must actually contain mixed columns (${mixedSeen}/${checked}) — ` +
    "otherwise the Dale contrast is vacuous");
});

test("Mode I under Dale projects the mask and reports the E/I balance", () => {
  const sim = { neurons: N, signed_mask: true, dales_law: true, initial_density: 0.5,
    nonlin: "relu", update_clip: 5, inner_steps: 20, heldout_examples: 24,
    task_families: ["wedge"] };
  const arm = { arm_id: "t", rule: { id: "hsp_error_gated", eta: 0.05, gamma: 0.01 } };
  const row = runLifetimeModeI({ runSeed: 20260828, sim, arm, maskIdx: 0, seedIdx: 0,
    taskIdx: 0, family: "wedge", familyIdx: 0, checkpoints: [10, 20] });
  assert.equal(row.dale, true);
  assert.ok(row.dale_signs && row.dale_signs.length === N);
  assert.ok(row.exc_frac >= 0 && row.exc_frac <= 1);
  assert.ok(row.w_min >= 0, "a pipeline rule must leave W >= 0");
});

/* ───────── plastic Dale ───────── */

test("no pipeline rule ever flips an effective sign on a Dale mask", () => {
  setNONLIN("relu");
  const S = mkStreams(20260828);
  const M = seedPop(N, 1, 0.5, true, S.uniform("mask", 0))[0];
  const signs = daleSignVector(N, S.uniform("dale", 0), 0.5);
  daleProject(M, signs);
  const task = mkTask(S.uniform("task", 0), "wedge");
  const ids = [...Object.keys(RULES), "hsp_first_last_legacy_projected"];
  for (const id of ids) {
    const trainFn = RULES[id] ? null : trainDispatch(id);
    let W = null;
    /* one sample at a time, carrying W forward, so the invariant is checked after EVERY
     * update rather than only at the end (the idiom of invariants.test.js) */
    for (let s = 0; s < 12; s++) {
      const g = S.gauss("samples", 0, s), gI = S.gauss("weights", 0, 0);
      const res = trainFn
        ? trainFn(M, N, 1, 0.05, 0.01, 5, task, g, W ? { W } : {})
        : trainWithRule(M, N, 1, 0.05, 0.01, 5, task, g,
          { ruleId: id, gInit: gI, ruleRng: S.uniform("rule", 0, s), ...(W ? { W } : {}) });
      W = res.W;
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        if (M[i][j] === 0) continue;
        const eff = M[i][j] * W[i][j];
        assert.ok(eff === 0 || Math.sign(eff) === Math.sign(M[i][j]),
          `${id} sample ${s}: effective sign of (${i},${j}) inverted (W=${W[i][j]})`);
      }
    }
    assert.ok(columnsUniform(M).ok, `${id} mutated the genome`);
  }
});

/* The teeth check, on a Dale genome specifically: the legacy arm must reproduce a stored
 * fixture bit-exactly, negatives included, and those negatives must be numerous. */
test("the exact-legacy arm DOES violate plastic Dale, and the projected arm does not", () => {
  const E = makeEngine();
  const fixture = JSON.parse(
    readFileSync(new URL("./fixtures/legacy-traces.v1.json", import.meta.url), "utf8"));
  const row = fixture.cases.find((c) => c.spec.dale && c.W.some((r) => r.some((v) => v < 0)));
  assert.ok(row, "no Dale fixture case with a negative final weight found");
  const spec = row.spec;

  const inputs = rebuildInputs(E, spec);
  assert.deepEqual(structuredClone(inputs.M), row.M, "rebuilt mask mismatch");
  assert.ok(columnsUniform(inputs.M).ok, "the fixture genome must itself be Dale-legal");
  assertDale(inputs.M, inputs.S, "fixture genome");

  const r1 = trainDispatch("hsp_first_last")(inputs.M, spec.N, spec.steps, spec.eta,
    spec.gam, spec.clip, inputs.task, inputs.g);
  let flips = 0;
  for (let i = 0; i < spec.N; i++) for (let j = 0; j < spec.N; j++) {
    assert.ok(Object.is(r1.W[i][j], row.W[i][j]), `legacy W[${i}][${j}] not bit-exact`);
    if (inputs.M[i][j] !== 0
      && Math.sign(inputs.M[i][j] * r1.W[i][j]) === -Math.sign(inputs.M[i][j])) flips++;
  }
  assert.ok(flips > 0,
    "the legacy arm must invert effective signs on a Dale genome — if this ever reaches " +
    "zero the 2x2's signed-W row has silently become Dale-compliant and means nothing");

  const in2 = rebuildInputs(E, spec);
  const r2 = trainDispatch("hsp_first_last_legacy_projected")(in2.M, spec.N, spec.steps,
    spec.eta, spec.gam, spec.clip, in2.task, in2.g);
  let flips2 = 0, differs = false;
  for (let i = 0; i < spec.N; i++) for (let j = 0; j < spec.N; j++) {
    assert.ok(r2.W[i][j] >= 0, `projected W[${i}][${j}] < 0`);
    if (in2.M[i][j] !== 0
      && Math.sign(in2.M[i][j] * r2.W[i][j]) === -Math.sign(in2.M[i][j])) flips2++;
    if (r2.W[i][j] !== row.W[i][j]) differs = true;
  }
  assert.equal(flips2, 0, "the projected arm must be Dale-compliant");
  assert.ok(differs, "the projection must have teeth on this case");
});

/* ───────── the Dale rules ───────── */

const ETA = 0.1, GAMMA = 0.01;
function fixture() {
  const M = zeros(), W = zeros();
  M[3][0] = 1;  W[3][0] = 1.5;
  M[4][0] = 1;  W[4][0] = 2.0;
  M[4][1] = -1; W[4][1] = 0.5;
  return { M, W, ctx: { N, M, W, E: buildEdges(M, N), steps: 1, sampleIndex: 0,
    rng: null, oracleGrad: null } };
}
function mkTrace() {
  return { first: new Float64Array(N), last: new Float64Array(N), second: new Float64Array(N),
    cnt: new Uint8Array(N), firstTick: new Int32Array(N).fill(-1),
    secondTick: new Int32Array(N).fill(-1), rootInjected: false, rootInjectionTick: -1 };
}
function lateTrace() {
  const tr = mkTrace();
  tr.first[0] = tr.last[0] = 1.5; tr.cnt[0] = 1; tr.firstTick[0] = 0;
  tr.first[1] = tr.last[1] = -0.5; tr.cnt[1] = 1; tr.firstTick[1] = 0;
  tr.first[3] = tr.last[3] = 0.7; tr.cnt[3] = 1; tr.firstTick[3] = 1;
  tr.first[4] = 5; tr.second[4] = -2; tr.last[4] = -2; tr.cnt[4] = 2;
  tr.firstTick[4] = 1; tr.secondTick[4] = 4;
  return tr;
}
function runRule(id, ctx, tr, over) {
  const rule = RULES[id];
  const cfg = { ...rule.defaults, eta: ETA, gamma: GAMMA, ...(over || {}) };
  const credit = new Float64Array(ctx.E.n), decay = new Float64Array(ctx.E.n);
  const state = rule.initState ? rule.initState(ctx, cfg) : {};
  if (rule.observeTrace) rule.observeTrace(ctx, tr, state, cfg);
  rule.credit(ctx, tr, state, cfg, credit, decay);
  return { credit, decay, state };
}
const close = (a, b, m) => assert.ok(Math.abs(a - b) <= 1e-12, `${m}: ${a} !== ${b}`);

test("C6e: effective space negates credit on the inhibitory edge, and decay is M-invariant", () => {
  const { ctx } = fixture();
  const base = runRule("hsp_first_last_projected", ctx, lateTrace());
  const eff = runRule("hsp_first_last_effective", ctx, lateTrace());
  // credit = eta * M * l_i * x_j
  close(eff.credit[0], 0.1 * 1 * 0.7 * 1.5, "k0 excitatory");
  close(eff.credit[1], 0.1 * 1 * -2 * 1.5, "k1 excitatory");
  close(eff.credit[2], 0.1 * -1 * -2 * -0.5, "k2 inhibitory");
  close(base.credit[2], 0.1 * -2 * -0.5, "k2 in magnitude space");
  assert.notEqual(eff.credit[2], base.credit[2], "the inhibitory edge must differ");
  // M^2 = 1, so gamma*W is the same in both spaces; carrying eM into decay is the trap
  assert.deepEqual(Array.from(eff.decay), Array.from(base.decay));
});

test("C10e is C10 with the mask folded in, on the inhibitory edge only", () => {
  const { ctx } = fixture();
  const tr = lateTrace();
  tr.rootInjected = true; tr.rootInjectionTick = 3;
  const base = runRule("hsp_error_gated", ctx, tr);
  const eff = runRule("hsp_error_gated_effective", ctx, tr);
  for (let k = 0; k < 3; k++) {
    const m = ctx.E.eM[k];
    close(eff.credit[k], m * base.credit[k], `k${k}`);
  }
  assert.deepEqual(Array.from(eff.decay), Array.from(base.decay));
});

test("C11 at unit multipliers is bit-identical to the C6p baseline", () => {
  const { ctx } = fixture();
  const a = runRule("hsp_first_last_projected", ctx, lateTrace());
  const b = runRule("hsp_dale_typed", ctx, lateTrace(), { etaInhMult: 1, gammaInhMult: 1 });
  assert.deepEqual(Array.from(b.credit), Array.from(a.credit));
  assert.deepEqual(Array.from(b.decay), Array.from(a.decay));
});

test("C11 scales only the inhibitory column; etaInhMult 0 freezes inhibition", () => {
  const { ctx } = fixture();
  const base = runRule("hsp_first_last_projected", ctx, lateTrace());
  const h = runRule("hsp_dale_typed", ctx, lateTrace(), { etaInhMult: 4, gammaInhMult: 0.5 });
  close(h.credit[0], base.credit[0], "excitatory credit untouched");
  close(h.credit[1], base.credit[1], "excitatory credit untouched");
  close(h.credit[2], 4 * base.credit[2], "inhibitory credit scaled");
  close(h.decay[2], 0.5 * base.decay[2], "inhibitory decay scaled");
  const frozen = runRule("hsp_dale_typed", ctx, lateTrace(), { etaInhMult: 0 });
  assert.equal(frozen.credit[2], 0, "etaInhMult 0 must freeze inhibitory learning");
  assert.notEqual(frozen.credit[1], 0, "…without touching excitatory learning");
});

test("C12: inhibitory columns run homeostatic, excitatory columns run HSP", () => {
  const { ctx } = fixture();
  const base = runRule("hsp_first_last_projected", ctx, lateTrace());
  const cfg = { etaInh: 0.1, rho0: 0.5, rateCap: 5, activityMode: "abs" };
  const r = runRule("inhibitory_homeostatic", ctx, lateTrace(), cfg);
  close(r.credit[0], base.credit[0], "excitatory edge is the HSP credit");
  close(r.credit[1], base.credit[1], "excitatory edge is the HSP credit");
  // k2 = (4,1): x_1 = |-0.5| = 0.5, r_4 = |first_4| = 5 -> capped to 5, rho0 = 0.5
  close(r.credit[2], 0.1 * 0.5 * (5 - 0.5), "inhibitory edge is Vogels-Sprekeler");
});

test("C12: the fixed point is exact, the cap engages, and inhibition is ungated", () => {
  const { ctx } = fixture();
  const at = runRule("inhibitory_homeostatic", ctx, lateTrace(),
    { etaInh: 0.1, rho0: 5, rateCap: 5, activityMode: "abs" });
  assert.equal(at.credit[2], 0, "r_i == rho0 must give EXACTLY zero credit");
  const capped = runRule("inhibitory_homeostatic", ctx, lateTrace(),
    { etaInh: 0.1, rho0: 0.5, rateCap: 1, activityMode: "abs" });
  close(capped.credit[2], 0.1 * 0.5 * (1 - 0.5), "rateCap must bound a saturating receiver");
  /* Homeostatic plasticity is not instructive: it must keep running on the samples where
   * the root injection never fired. */
  const tr = lateTrace();
  tr.rootInjected = false;
  const ungated = runRule("inhibitory_homeostatic", ctx, tr,
    { etaInh: 0.1, rho0: 0.5, rateCap: 5, activityMode: "abs" });
  close(ungated.credit[2], 0.1 * 0.5 * (5 - 0.5), "inhibitory branch must be ungated");
});

/* ───────── the floor ───────── */

test('floorMode "clamp" with wFloor 0 is bit-identical to the option being absent', () => {
  setNONLIN("relu");
  const S = mkStreams(20260828);
  const M = seedPop(N, 1, 0.5, true, S.uniform("mask", 3))[0];
  daleProject(M, daleSignVector(N, S.uniform("dale", 3), 0.5));
  const task = mkTask(S.uniform("task", 3), "wedge");
  for (const id of ["hsp_first_last_projected", "hsp_error_gated", "oja"]) {
    /* a fresh bundle per run: mkStreams caches one generator per (name, ...ctx), so
     * reusing S here would hand the second run an already-advanced stream */
    const run = (extra) => {
      const T = mkStreams(20260828);
      return trainWithRule(M, N, 40, 0.05, 0.01, 5, task,
        T.gauss("samples", 3, 0), { ruleId: id, gInit: T.gauss("weights", 3, 0), ...extra });
    };
    const a = run({}), b = run({ floorMode: "clamp", wFloor: 0 });
    assert.deepEqual(b.W, a.W, `${id}: default floor changed behaviour`);
    assert.deepEqual(b.diag, a.diag, `${id}: default floor changed diagnostics`);
  }
});

test("a positive wFloor keeps synapses alive and is reported as lost mass", () => {
  setNONLIN("relu");
  const S = mkStreams(20260828);
  const M = seedPop(N, 1, 0.5, true, S.uniform("mask", 5))[0];
  daleProject(M, daleSignVector(N, S.uniform("dale", 5), 0.5));
  const task = mkTask(S.uniform("task", 5), "wedge");
  const run = (extra) => {
    const T = mkStreams(20260828);
    return trainWithRule(M, N, 50, 0.2, 0.01, 5, task,
      T.gauss("samples", 5, 0), { ruleId: "hsp_late_minus_early",
        gInit: T.gauss("weights", 5, 0), ...extra });
  };
  const hard = run({});
  const soft = run({ floorMode: "soft_floor", wFloor: 1e-3 });
  assert.ok(hard.diag.projectedToZero > 0, "the test config must actually hit the floor");
  assert.ok(hard.diag.projectedMass > 0, "discarded magnitude must be logged");
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    if (M[i][j] === 0) continue;
    assert.ok(soft.W[i][j] >= 1e-3 - 1e-15, `soft floor left W[${i}][${j}] below wFloor`);
  }
  assert.equal(hard.diag.projectedToZero,
    hard.diag.projectedToZeroExc + hard.diag.projectedToZeroInh,
    "the E/I split must account for every floor hit");
});

test("an unknown floorMode is rejected rather than silently ignored", () => {
  const M = zeros(); M[3][0] = 1;
  assert.throws(() => trainWithRule(M, N, 1, 0.05, 0.01, 5, "half", mkGauss(mkRng(1)),
    { ruleId: "hsp_first_last_projected", floorMode: "reflect" }), /unknown floorMode/);
});
