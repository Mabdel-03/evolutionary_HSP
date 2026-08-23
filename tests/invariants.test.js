/* Spec §40 invariant tests for the fast-rule pipeline (trainWithRule / trainDispatch).
 *
 * Covered here (numbers are the spec §40 items):
 *   1. Absent-edge invariant   — M[i][j]===0 ⇒ W[i][j]===0 after full lifetimes.
 *   2. Magnitude invariant     — W >= 0 after every update for all pipeline rules;
 *                                the exact-legacy arm is exempt (|W| <= WCLIP=1e4 only),
 *                                the legacy-projected arm must satisfy W >= 0.
 *   3. Sign invariant          — fast learning never mutates M.
 *   6. Deterministic replay    — identical seeds/streams ⇒ bit-identical W and diag.
 *   7. No hidden task leakage  — rule.credit sees only ctx {N,M,W,E,steps,sampleIndex,
 *                                rng,oracleGrad} and the trace; no y/label/task field.
 *   8. Combined clipping       — ONE Frobenius clip over credit+decay combined
 *                                (spec §3.2), factor clip/||Δ||_F, disabled for clip<=0.
 *   9. State reset             — a prior lifetime leaves no residue in a later one
 *                                (stateful rules: bcm, eligibility_three_factor).
 *   plus the projected-divergence contrast: the exact-legacy arm reproduces a stored
 *   fixture W with a NEGATIVE entry bit-exactly, while the legacy-projected arm on the
 *   same rebuilt inputs diverges and stays >= 0 (spec §3.3 / §6.3-style teeth check).
 *
 * NOT covered (needs structural development D1-D8, which does not exist yet):
 *   4. Shape invariant after neuron growth/deletion.
 *  10. Genome immutability under within-lifetime structural development.
 * Also: §40.1's "zero state" clause for absent edges is vacuous today — rule state is
 * indexed by the edge list E, which contains present edges only; and §40.5 (legacy
 * equivalence on stored traces) is owned by legacyReplay.test.js.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { RULES } from "../src/plasticity/rules.js";
import { trainDispatch, trainWithRule } from "../src/plasticity/pipeline.js";
import { buildEdges } from "../src/core/circuit.js";
import { WCLIP } from "../src/core/constants.js";
import { train as legacyTrain } from "../src/core/legacy.js";
import { trainLegacyProjected } from "../src/core/legacyProjected.js";
import { mkRng, mkStreams } from "../src/core/prng.js";
import { makeEngine } from "./helpers/extracted.js";
import { hashMask, hashW, rebuildInputs } from "./helpers/replay.js";

const E = makeEngine();
/* Snapshot the registry BEFORE any probe-rule injection below. */
const RULE_IDS = Object.keys(RULES);

function assertClose(a, b, tol = 1e-12, msg = "") {
  assert.ok(Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= tol,
    `${msg}: |${a} - ${b}| = ${Math.abs(a - b)} > ${tol}`);
}

/* ── one full lifetime under a registry rule, scientific stream discipline ──────
 * Everything is (re)derivable from `seed` alone: the mask, the task, the W0 stream,
 * the sample stream, and the rule's rng all come from fixed named derivations, so
 * calling lifetime(rule, seed, ...) twice consumes bit-identical randomness (§28). */
const N = 6, ETA = 0.05, GAM = 0.01, CLIP = 5;
function mkMask(seed, signed) { return E.seedPop(N, 1, 0.5, signed, mkRng(seed))[0]; }
function lifetime(ruleId, seed, signed, steps, ruleParams) {
  E.setNONLIN("linear");
  const M = mkMask(seed * 13 + 1, signed);
  const task = E.mkTask(mkRng(seed), "wedge");
  const S = mkStreams(seed);
  const res = trainWithRule(M, N, steps, ETA, GAM, CLIP, task, S.gauss("samples"),
    { ruleId, ruleParams, gInit: S.gauss("winit"), ruleRng: S.uniform("rule") });
  return { M, res };
}

const COMBOS = [[11, true], [11, false], [29, true], [29, false]]; // [seed, signed mask]

/* ═══ §40.1 absent-edge invariant ═══════════════════════════════════════════════ */
test("invariant 1: absent edges (M=0) have W=0 after full lifetimes, every rule", () => {
  for (const ruleId of RULE_IDS) {
    for (const [seed, signed] of COMBOS) {
      const { M, res } = lifetime(ruleId, seed, signed, 40);
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        if (M[i][j] === 0) {
          assert.equal(res.W[i][j], 0,
            `${ruleId} seed=${seed} signed=${signed}: absent edge W[${i}][${j}]`);
        }
      }
    }
  }
});

/* ═══ §40.2 magnitude invariant: final W ════════════════════════════════════════ */
test("invariant 2a: W >= 0 after full lifetimes for every pipeline rule", () => {
  for (const ruleId of RULE_IDS) {
    for (const [seed, signed] of [...COMBOS, [57, true], [57, false]]) {
      const { res } = lifetime(ruleId, seed, signed, 40);
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        assert.ok(res.W[i][j] >= 0,
          `${ruleId} seed=${seed} signed=${signed}: W[${i}][${j}]=${res.W[i][j]} < 0`);
        assert.ok(res.W[i][j] <= WCLIP,
          `${ruleId} seed=${seed} signed=${signed}: W[${i}][${j}] > WCLIP`);
      }
    }
  }
});

/* ═══ §40.2 magnitude invariant: mid-lifetime, after EVERY update ═══════════════
 * Progressive single-step calls carrying W forward via opts.W: with steps=1 each
 * call performs exactly one combined update, so inspecting W between calls checks
 * the projection after every update (the sample stream g persists across calls). */
test("invariant 2b: W >= 0 after every single update (progressive steps via opts.W)", () => {
  for (const ruleId of RULE_IDS) {
    E.setNONLIN("linear");
    const M = mkMask(97, true);
    const task = E.mkTask(mkRng(91), "wedge");
    const S = mkStreams(91);
    const g = S.gauss("samples"), ruleRng = S.uniform("rule");
    let W = null;
    for (let u = 0; u < 6; u++) {
      const opts = { ruleId, ruleRng };
      if (W) opts.W = W; else opts.gInit = S.gauss("winit");
      const res = trainWithRule(M, N, 1, ETA, GAM, CLIP, task, g, opts);
      W = res.W;
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        assert.ok(W[i][j] >= 0, `${ruleId} after update ${u}: W[${i}][${j}]=${W[i][j]} < 0`);
      }
    }
  }
});

/* ═══ §40.3 sign invariant ══════════════════════════════════════════════════════ */
test("invariant 3: fast rules never mutate M (mask hash before/after lifetime)", () => {
  for (const ruleId of RULE_IDS) {
    E.setNONLIN("linear");
    const M = mkMask(313, true);
    const before = hashMask(M);
    const copy = M.map(r => r.slice());
    const task = E.mkTask(mkRng(311), "wedge");
    const S = mkStreams(311);
    trainWithRule(M, N, 40, ETA, GAM, CLIP, task, S.gauss("samples"),
      { ruleId, gInit: S.gauss("winit"), ruleRng: S.uniform("rule") });
    assert.equal(hashMask(M), before, `${ruleId}: mask hash changed`);
    assert.deepEqual(M, copy, `${ruleId}: mask entries changed`);
  }
});

/* ═══ §40.6 deterministic replay ════════════════════════════════════════════════ */
test("invariant 6: identical seeds/streams give bit-identical W and diag, every rule", () => {
  for (const ruleId of RULE_IDS) {
    const a = lifetime(ruleId, 4242, true, 35);
    const b = lifetime(ruleId, 4242, true, 35);
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      assert.ok(Object.is(a.res.W[i][j], b.res.W[i][j]),
        `${ruleId}: W[${i}][${j}] replay mismatch ${a.res.W[i][j]} vs ${b.res.W[i][j]}`);
    }
    assert.equal(hashW(a.res.W), hashW(b.res.W), `${ruleId}: W byte-hash mismatch`);
    assert.deepEqual(a.res.diag, b.res.diag, `${ruleId}: diag counters differ`);
  }
});

/* ═══ §40.7 no hidden task leakage ══════════════════════════════════════════════
 * The label may reach a rule ONLY through the root-injection trace channel
 * (errTick / rootInjection*). The ctx object must carry no task/label field, and
 * the trace must not carry y or the task object. */
test("invariant 7: rule.credit receives only ctx {N,M,W,E,steps,sampleIndex,rng,oracleGrad} and a label-free trace", () => {
  let ctxKeys = null, trKeys = null, calls = 0;
  RULES._probe = {
    id: "_probe", label: "probe", defaults: { eta: 0, gamma: 0 },
    credit(ctx, tr) { calls++; ctxKeys = Object.keys(ctx); trKeys = Object.keys(tr); },
  };
  try {
    E.setNONLIN("linear");
    const M = mkMask(51, false);
    const task = E.mkTask(mkRng(53), "wedge");
    const S = mkStreams(53);
    trainWithRule(M, N, 3, 0, 0, CLIP, task, S.gauss("samples"),
      { ruleId: "_probe", gInit: S.gauss("winit") });
  } finally {
    delete RULES._probe;
  }
  assert.equal(calls, 3, "probe rule was not invoked every sample");
  const allowed = new Set(["N", "M", "W", "E", "steps", "sampleIndex", "rng", "oracleGrad"]);
  for (const k of ctxKeys) assert.ok(allowed.has(k), `ctx leaks field "${k}"`);
  const forbidden = ["y", "label", "task", "target", "yTrue"];
  for (const k of forbidden) {
    assert.ok(!ctxKeys.includes(k), `ctx carries task field "${k}"`);
    assert.ok(!trKeys.includes(k), `trace carries task field "${k}"`);
  }
  assert.equal(RULES._probe, undefined, "probe rule not removed from registry");
});

/* ═══ §40.8 combined clipping ═══════════════════════════════════════════════════
 * Spec §3.2: ΔW ← ΔW·min(1, c/||ΔW||_F) applied to the COMBINED credit+decay,
 * never per component; c<=0 disables (existing convention). A probe rule emits
 * known per-edge constants so the expected post-update W is derivable by hand. */
test("invariant 8: one Frobenius clip over combined credit+decay", () => {
  /* Hand mask, 4 edges; every edge starts at W=1 so projection never engages. */
  const nP = 5;
  const M = Array.from({ length: nP }, () => new Array(nP).fill(0));
  M[3][0] = 1; M[4][1] = 1; M[3][4] = 1; M[2][3] = 1;
  const Ed = buildEdges(M, nP);
  assert.equal(Ed.n, 4);

  const CP = { c: k => 0, d: k => 0 };
  RULES._clipProbe = {
    id: "_clipProbe", label: "clipProbe", defaults: { eta: 0, gamma: 0 },
    credit(ctx, tr, state, cfg, credit, decay) {
      for (let k = 0; k < ctx.E.n; k++) { credit[k] = CP.c(k); decay[k] = CP.d(k); }
    },
  };
  const run = (clip) => {
    E.setNONLIN("linear");
    const W = Array.from({ length: nP }, () => new Array(nP).fill(0));
    for (let k = 0; k < Ed.n; k++) W[Ed.eI[k]][Ed.eJ[k]] = 1;
    const task = E.mkTask(mkRng(3), "wedge");
    const S = mkStreams(3);
    return trainWithRule(M, nP, 1, 0, 0, clip, task, S.gauss("samples"),
      { ruleId: "_clipProbe", W });
  };
  /* Expected update, same arithmetic as spec §3.2 with the legacy conventions:
   * d2_k = credit_k + decay_k;  nrm = Σ d2_k²;
   * scale = (clip>0 && nrm>clip²) ? clip/√nrm : 1;  W'_k = W_k + scale·d2_k. */
  const expected = (clip) => {
    const d2 = []; let nrm = 0;
    for (let k = 0; k < Ed.n; k++) { const v = CP.c(k) + CP.d(k); d2.push(v); nrm += v * v; }
    const scale = (clip > 0 && nrm > clip * clip) ? clip / Math.sqrt(nrm) : 1;
    return d2.map(v => 1 + scale * v);
  };

  try {
    /* (a) clip smaller than ||Δ||: elementwise W' = 1 + (clip/||Δ||)·d2_k.
     * d2 = [0.03, 0.05, 0.07, 0.09] ⇒ nrm = 0.0009+0.0025+0.0049+0.0081 = 0.0164,
     * ||Δ|| = √0.0164 ≈ 0.12806 > clip = 0.05 ⇒ clipFactor ≈ 0.390434. */
    CP.c = k => 0.02 * (k + 1); CP.d = () => 0.01;
    let res = run(0.05), exp = expected(0.05);
    for (let k = 0; k < Ed.n; k++) {
      assertClose(res.W[Ed.eI[k]][Ed.eJ[k]], exp[k], 1e-12, `clipped edge ${k}`);
    }
    assert.equal(res.diag.clippedSamples, 1, "clip should have engaged once");

    /* (b) clip <= 0 disables scaling entirely: W' = 1 + d2_k exactly. */
    res = run(0); exp = expected(0);
    for (let k = 0; k < Ed.n; k++) {
      assertClose(res.W[Ed.eI[k]][Ed.eJ[k]], exp[k], 1e-12, `unclipped edge ${k}`);
    }
    assert.equal(res.diag.clippedSamples, 0, "clip<=0 must never count as clipped");

    /* (c) COMBINED, not per-component: credit = +1, decay = -0.999 per edge.
     * Component norms: ||credit|| = √4 = 2, ||decay|| = 1.998 — both far above
     * clip = 0.5, so per-component clipping would rescale each by a DIFFERENT
     * factor (0.25 vs ≈0.2503) and the sum would no longer be 0.001/edge.
     * Combined: d2 = 0.001 ⇒ ||Δ|| = 0.002 < 0.5 ⇒ no clip at all. */
    CP.c = () => 1; CP.d = () => -0.999;
    res = run(0.5); exp = expected(0.5);
    for (let k = 0; k < Ed.n; k++) {
      assertClose(res.W[Ed.eI[k]][Ed.eJ[k]], exp[k], 1e-12, `combined edge ${k}`);
    }
    assert.equal(res.diag.clippedSamples, 0,
      "combined norm is below clip; per-component clipping would have engaged");
  } finally {
    delete RULES._clipProbe;
  }
});

/* ═══ §40.9 state reset between lifetimes ═══════════════════════════════════════
 * Running lifetime A before lifetime B must not change B: rule state (BCM θ,
 * eligibility e) is per-lifetime. B is rebuilt from the same seed both times, so
 * any difference can only come from residue left by A. */
test("invariant 9: stateful rules leave no residue across lifetimes (bcm, eligibility)", () => {
  const cases = [
    ["bcm", undefined],
    ["eligibility_three_factor", { consumeFraction: 0.5 }],  // exercises afterUpdate state writes
  ];
  for (const [ruleId, params] of cases) {
    const b1 = lifetime(ruleId, 8080, true, 30, params);
    lifetime(ruleId, 1717, true, 30, params);                // interloper lifetime A
    const b2 = lifetime(ruleId, 8080, true, 30, params);
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      assert.ok(Object.is(b1.res.W[i][j], b2.res.W[i][j]),
        `${ruleId}: W[${i}][${j}] differs after a prior lifetime ran`);
    }
    assert.equal(hashW(b1.res.W), hashW(b2.res.W), `${ruleId}: W byte-hash differs`);
    assert.deepEqual(b1.res.diag, b2.res.diag, `${ruleId}: diag differs`);
  }
});

/* ═══ projected-divergence contrast (§3.3 projection has teeth; §40.2 exemption) ═
 * The exact-legacy arm must reproduce a stored fixture lifetime bit-exactly —
 * negative final weights included (it is exempt from W>=0; only |W| <= WCLIP
 * holds). The legacy-projected arm on the SAME rebuilt inputs must diverge and
 * end with min(W) >= 0. */
test("projected divergence: exact-legacy reproduces negative fixture W; projected arm diverges, stays >= 0", () => {
  const fixture = JSON.parse(
    readFileSync(new URL("./fixtures/legacy-traces.v1.json", import.meta.url), "utf8"));
  const row = fixture.cases.find(c =>
    !c.spec.dale && c.W.some(r => r.some(v => v < 0)));
  assert.ok(row, "no non-Dale fixture case with a negative final weight found");
  const spec = row.spec;

  /* trainDispatch must hand back the verbatim implementations, not wrappers. */
  assert.equal(trainDispatch("hsp_first_last"), legacyTrain);
  assert.equal(trainDispatch("hsp_first_last_legacy_projected"), trainLegacyProjected);

  /* Arm 1: exact legacy, fixture stream discipline. */
  const in1 = rebuildInputs(E, spec);
  assert.deepEqual(in1.M, row.M, "rebuilt mask mismatch");
  const r1 = trainDispatch("hsp_first_last")(
    in1.M, spec.N, spec.steps, spec.eta, spec.gam, spec.clip, in1.task, in1.g);
  let neg = 0;
  for (let i = 0; i < spec.N; i++) for (let j = 0; j < spec.N; j++) {
    assert.ok(Object.is(r1.W[i][j], row.W[i][j]),
      `legacy arm W[${i}][${j}] = ${r1.W[i][j]} !== fixture ${row.W[i][j]}`);
    if (r1.W[i][j] < 0) neg++;
    assert.ok(Math.abs(r1.W[i][j]) <= WCLIP, `legacy arm |W[${i}][${j}]| > WCLIP`);
  }
  assert.ok(neg > 0, "chosen fixture case must exhibit a negative legacy weight");

  /* Arm 2: identical inputs rebuilt fresh (fresh g stream), projected variant. */
  const in2 = rebuildInputs(E, spec);
  assert.deepEqual(in2.M, row.M, "second rebuild mask mismatch");
  const r2 = trainDispatch("hsp_first_last_legacy_projected")(
    in2.M, spec.N, spec.steps, spec.eta, spec.gam, spec.clip, in2.task, in2.g);
  let differs = false;
  for (let i = 0; i < spec.N; i++) for (let j = 0; j < spec.N; j++) {
    assert.ok(r2.W[i][j] >= 0, `projected arm W[${i}][${j}] = ${r2.W[i][j]} < 0`);
    if (!Object.is(r2.W[i][j], row.W[i][j])) differs = true;
  }
  assert.ok(differs, "projected arm produced the identical final W — projection had no teeth");
});
