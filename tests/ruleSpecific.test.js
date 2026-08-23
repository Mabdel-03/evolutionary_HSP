/* Rule-specific unit tests (spec §41) plus targeted behaviors for C7, C8, C9, C10,
 * BCM, the reserved-injection control (§29/§49), random_norm_matched (§29), and the
 * oracle (§6.5). Every expected number is derived in a comment from the SPEC formulas,
 * never copied from src/plasticity/rules.js.
 *
 * Shared micro-fixture (N=5; roles 0,1 inputs; 2 root; 3 out; 4 latent):
 *   edges (row-major, so k0=(3,0), k1=(4,0), k2=(4,1)):
 *     M[3][0]=+1 W=1.5    M[4][0]=+1 W=2.0    M[4][1]=-1 W=0.5
 *   standard late trace:
 *     x_0 = 1.5 (t0)   x_1 = -0.5 (t0)
 *     receiver 3: ONE event   y_3 = 0.7  (t1)            -> l_3 = 0.7, z_3 absent
 *     receiver 4: TWO events  y_4 = 5 (t1), z_4 = -2 (t4) -> l_4 = z_4 = -2
 * With eta=0.1, gamma=0.01 throughout unless stated.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { buildEdges, runCircuit } from "../src/core/circuit.js";
import { setNONLIN } from "../src/core/nonlin.js";
import { mkGauss, mkRng } from "../src/core/prng.js";
import { mkTask } from "../src/core/tasks.js";
import { trainWithRule } from "../src/plasticity/pipeline.js";
import { RULES } from "../src/plasticity/rules.js";

const N = 5;
const ETA = 0.1, GAMMA = 0.01;

function assertClose(a, b, eps = 1e-12, msg = "") {
  assert.ok(Math.abs(a - b) <= eps, `${msg} |${a} - ${b}| > ${eps}`);
}
const zeros = (n = N) => Array.from({ length: n }, () => new Array(n).fill(0));

function mkTrace(n = N) {
  return {
    first: new Float64Array(n), last: new Float64Array(n), second: new Float64Array(n),
    cnt: new Uint8Array(n),
    firstTick: new Int32Array(n).fill(-1), secondTick: new Int32Array(n).fill(-1),
    rootInjected: false, rootInjectionTick: -1,
  };
}
function fire1(tr, i, v, t) {
  tr.first[i] = v; tr.last[i] = v; tr.cnt[i] = 1; tr.firstTick[i] = t;
}
function fire2(tr, i, v1, t1, v2, t2) {
  tr.first[i] = v1; tr.second[i] = v2; tr.last[i] = v2; tr.cnt[i] = 2;
  tr.firstTick[i] = t1; tr.secondTick[i] = t2;
}

function fixture() {
  const M = zeros(), W = zeros();
  M[3][0] = 1;  W[3][0] = 1.5;
  M[4][0] = 1;  W[4][0] = 2.0;
  M[4][1] = -1; W[4][1] = 0.5;
  const E = buildEdges(M, N);
  const ctx = { N, M, W, E, steps: 1, sampleIndex: 0, rng: null, oracleGrad: null };
  return { M, W, E, ctx };
}

function lateTrace() {
  const tr = mkTrace();
  fire1(tr, 0, 1.5, 0); fire1(tr, 1, -0.5, 0);
  fire1(tr, 3, 0.7, 1);            // one-event receiver
  fire2(tr, 4, 5, 1, -2, 4);       // first=5, second=-2 (values differ in sign AND size)
  return tr;
}

/* C10 trace: root injects at tick 3; receiver 3's second event lands BEFORE it,
 * receiver 4's second event lands AFTER it. */
function gatedTrace() {
  const tr = mkTrace();
  fire1(tr, 0, 1.5, 0); fire1(tr, 1, -0.5, 0);
  fire2(tr, 3, 0.7, 1, -1.2, 2);
  fire2(tr, 4, 5, 1, -2, 4);
  tr.rootInjected = true; tr.rootInjectionTick = 3;
  return tr;
}

/* build cfg from the rule's defaults + overrides, run observeTrace (if any) + credit */
function runRule(id, ctx, tr, over) {
  const rule = RULES[id];
  const cfg = { ...rule.defaults, eta: ETA, gamma: GAMMA, ...(over || {}) };
  const credit = new Float64Array(ctx.E.n), decay = new Float64Array(ctx.E.n);
  const state = rule.initState ? rule.initState(ctx, cfg) : {};
  if (rule.observeTrace) rule.observeTrace(ctx, tr, state, cfg);
  rule.credit(ctx, tr, state, cfg, credit, decay);
  return { credit, decay, state, cfg, rule };
}

test("fixture sanity: row-major edge order (3,0), (4,0), (4,1)", () => {
  const { E } = fixture();
  assert.deepEqual(Array.from(E.eI), [3, 4, 4]);
  assert.deepEqual(Array.from(E.eJ), [0, 0, 1]);
  assert.deepEqual(Array.from(E.eM), [1, 1, -1]);
});

/* ───────────────────────── C7 (spec §12, §41) ───────────────────────── */

test("C7: one receiver event -> zero credit; two events use the SECOND value", () => {
  const { ctx } = fixture();
  const { credit } = runRule("hsp_late_only", ctx, lateTrace());
  // spec §12.2: Δcredit = η·1[n_i=2]·z_i·x_j
  // k0=(3,0): n_3=1 -> credit 0 exactly (NOT η·y_3·x_0 = 0.1·0.7·1.5 = 0.105)
  assert.equal(Math.abs(credit[0]), 0);
  // k1=(4,0): η·z_4·x_0 = 0.1·(−2)·1.5 = −0.3  — must use z=−2, not first=5 (0.75)
  assertClose(credit[1], 0.1 * (-2) * 1.5, 1e-12, "k1");
  assert.ok(Math.abs(credit[1] - 0.1 * 5 * 1.5) > 0.1, "must not use the FIRST value");
  // k2=(4,1): η·z_4·x_1 = 0.1·(−2)·(−0.5) = 0.1
  assertClose(credit[2], 0.1 * (-2) * (-0.5), 1e-12, "k2");
});

test("C7: decay policies always / when_late / never on a one-event receiver", () => {
  const { ctx } = fixture();
  const tr = lateTrace();
  // spec §12.3: always -> every active edge; when_late -> only n_i=2 receivers; never -> 0
  const a = runRule("hsp_late_only", ctx, tr, { decayPolicy: "always" });
  // −γW: k0 = −0.01·1.5 = −0.015, k1 = −0.01·2 = −0.02, k2 = −0.01·0.5 = −0.005
  assertClose(a.decay[0], -0.01 * 1.5); assertClose(a.decay[1], -0.01 * 2.0);
  assertClose(a.decay[2], -0.01 * 0.5);
  const w = runRule("hsp_late_only", ctx, tr, { decayPolicy: "when_late" });
  assert.equal(Math.abs(w.decay[0]), 0);              // receiver 3 had no second event
  assertClose(w.decay[1], -0.01 * 2.0); assertClose(w.decay[2], -0.01 * 0.5);
  const nv = runRule("hsp_late_only", ctx, tr, { decayPolicy: "never" });
  assert.deepEqual(Array.from(nv.decay), [0, 0, 0]);
  // credit is identical under every decay policy
  assert.deepEqual(Array.from(a.credit), Array.from(w.credit));
  assert.deepEqual(Array.from(a.credit), Array.from(nv.credit));
});

/* ───────────────────────── C8 (spec §13, §41) ───────────────────────── */

test("C8: z == y -> exactly zero credit; decay still applies", () => {
  const { ctx } = fixture();
  const tr = mkTrace();
  fire1(tr, 0, 1.5, 0); fire1(tr, 1, -0.5, 0);
  fire2(tr, 4, 1.7, 1, 1.7, 3);    // second exactly reproduces first
  const { credit, decay } = runRule("hsp_late_minus_early", ctx, tr);
  // spec §13.2: Δcredit = η·1[n=2]·(z−y)·x; z−y = 1.7−1.7 = 0 -> EXACT zero
  assert.equal(Math.abs(credit[1]), 0);
  assert.equal(Math.abs(credit[2]), 0);
  // decay (default always): −γW on every active edge
  assertClose(decay[0], -0.01 * 1.5); assertClose(decay[1], -0.01 * 2.0);
  assertClose(decay[2], -0.01 * 0.5);
});

test("C8: missing second event -> credit 0, no accidental -y term", () => {
  const { ctx } = fixture();
  const tr = mkTrace();
  fire1(tr, 0, 1.5, 0); fire1(tr, 1, -0.5, 0);
  fire1(tr, 3, 0.7, 1);            // n_3 = 1: z absent (stored as 0)
  const { credit } = runRule("hsp_late_minus_early", ctx, tr);
  // A buggy z−y with z=0 would give η·(0−0.7)·1.5 = −0.105. Spec: term is 0 when n<2.
  assert.equal(Math.abs(credit[0]), 0);
  assert.ok(Math.abs(credit[0] - (-0.105)) > 1e-6, "must not use −y when z is absent");
});

/* ───────────────────────── C9 (spec §14, §41) ───────────────────────── */

test("C9: eligibility decays geometrically (lambda^k) under zero activity", () => {
  const { ctx } = fixture();
  const rule = RULES.eligibility_three_factor;
  const cfg = { ...rule.defaults, eta: ETA, gamma: GAMMA, basis: "pre_post", lambda: 0.9 };
  const state = rule.initState(ctx, cfg);
  assert.deepEqual(Array.from(state.e), [0, 0, 0]);   // fresh lifetime state
  const e0 = [0.5, -0.25, 0.8];
  state.e.set(e0);
  const silent = mkTrace();                            // first all 0 -> ξ = x·y = 0
  for (let k = 0; k < 4; k++) rule.observeTrace(ctx, silent, state, cfg);
  // spec §14.2 with ξ=0: e^{(s)} = λ·e^{(s−1)}, four times -> λ⁴·e0
  let f = 1; for (let k = 0; k < 4; k++) f *= 0.9;
  for (let k = 0; k < 3; k++) assertClose(state.e[k], f * e0[k], 1e-12, `edge ${k}`);
});

test("C9: modulation uses the CURRENT sample's eligibility (spec 14.6)", () => {
  // single edge 0 -> 4 to keep the arithmetic bare
  const M = zeros(), W = zeros();
  M[4][0] = 1; W[4][0] = 0.3;
  const E = buildEdges(M, N);
  const ctx = { N, M, W, E, steps: 1, sampleIndex: 0, rng: null, oracleGrad: null };
  const rule = RULES.eligibility_three_factor;
  const cfg = { ...rule.defaults, eta: ETA, gamma: GAMMA,
    basis: "pre_post", modulator: "second", lambda: 0.9 };
  const state = rule.initState(ctx, cfg);
  state.e[0] = 0.7;                                   // previous-sample eligibility e0
  const tr = mkTrace();
  fire1(tr, 0, 1.25, 0);                              // x = 1.25 sets ξ this sample
  fire2(tr, 4, -0.4, 1, 2.5, 3);                      // y = −0.4, modulator m = z = 2.5
  rule.observeTrace(ctx, tr, state, cfg);
  // spec §14.2: e = λ·e0 + ξ, ξ = x·y = 1.25·(−0.4) = −0.5 -> e = 0.9·0.7 − 0.5 = 0.13
  const eNew = 0.9 * 0.7 + 1.25 * (-0.4);
  assertClose(state.e[0], eNew, 1e-12, "e after observe");
  const credit = new Float64Array(1), decay = new Float64Array(1);
  rule.credit(ctx, tr, state, cfg, credit, decay);
  // spec §14.4+14.6: Δcredit = η·m·(λe0 + ξ) = 0.1·2.5·0.13 = 0.0325 — NOT η·m·e0 = 0.175
  assertClose(credit[0], 0.1 * 2.5 * eNew, 1e-12, "current-sample eligibility");
  assert.ok(Math.abs(credit[0] - 0.1 * 2.5 * 0.7) > 0.1, "stale eligibility used");
  assertClose(decay[0], -0.01 * 0.3, 1e-12, "decay −γW");
});

test("C9: per_sample persistence resets e to xi alone", () => {
  const { ctx } = fixture();
  const rule = RULES.eligibility_three_factor;
  const cfg = { ...rule.defaults, eta: ETA, gamma: GAMMA,
    basis: "pre_post", persistence: "per_sample", lambda: 0.9 };
  const state = rule.initState(ctx, cfg);
  state.e.set([5, -3, 7]);                            // garbage that must NOT survive
  const tr = mkTrace();
  fire1(tr, 0, 1.5, 0); fire1(tr, 1, -0.5, 0);
  fire1(tr, 3, 0.7, 1); fire2(tr, 4, -2, 1, 0.5, 3);
  rule.observeTrace(ctx, tr, state, cfg);
  // spec §14.5 per_sample: e resets at sample start, so e = ξ alone (no λ·old term):
  //   k0=(3,0): 1.5·0.7 = 1.05   k1=(4,0): 1.5·(−2) = −3   k2=(4,1): (−0.5)·(−2) = 1
  assertClose(state.e[0], 1.5 * 0.7);
  assertClose(state.e[1], 1.5 * (-2));
  assertClose(state.e[2], (-0.5) * (-2));
});

test("C9: consume_fraction=1 clears modulated traces in afterUpdate", () => {
  const { ctx } = fixture();
  const rule = RULES.eligibility_three_factor;
  const cfg = { ...rule.defaults, eta: ETA, gamma: GAMMA,
    basis: "pre_post", modulator: "second", consumeFraction: 1 };
  const state = rule.initState(ctx, cfg);
  state.e.set([0.3, 0.4, 0.5]);
  const tr = mkTrace();
  fire1(tr, 0, 1.5, 0); fire1(tr, 1, -0.5, 0);
  fire1(tr, 3, 0.7, 1);                               // receiver 3: no modulator (m=0)
  fire2(tr, 4, -2, 1, 0.5, 3);                        // receiver 4: m = 0.5 ≠ 0
  rule.afterUpdate(ctx, tr, state, cfg);
  // spec §14.5 consume: e <- (1−c)e only where the modulator was nonzero
  assertClose(state.e[0], 0.3, 1e-15, "unmodulated edge untouched");
  assert.equal(state.e[1], 0);
  assert.equal(state.e[2], 0);
});

test("C9: after_root modulator honors secondTick vs rootInjectionTick", () => {
  const M = zeros(), W = zeros();
  M[4][0] = 1; W[4][0] = 0.3;
  const E = buildEdges(M, N);
  const ctx = { N, M, W, E, steps: 1, sampleIndex: 0, rng: null, oracleGrad: null };
  const rule = RULES.eligibility_three_factor;
  const cfg = { ...rule.defaults, eta: ETA, gamma: GAMMA, modulator: "after_root" };
  const run = (secondTick, rootInjected, rootTick) => {
    const state = rule.initState(ctx, cfg);
    state.e[0] = 0.7;                                 // eligibility already in place
    const tr = mkTrace();
    fire1(tr, 0, 1.25, 0);
    fire2(tr, 4, -0.4, 1, 2.5, secondTick);
    tr.rootInjected = rootInjected; tr.rootInjectionTick = rootTick;
    const credit = new Float64Array(1), decay = new Float64Array(1);
    rule.credit(ctx, tr, state, cfg, credit, decay);  // no observeTrace: e held at 0.7
    return credit[0];
  };
  // spec §14.3 after_root: m = z only if secondTick >= rootInjectionTick
  assert.equal(Math.abs(run(2, true, 3)), 0);         // second BEFORE injection -> 0
  assertClose(run(3, true, 3), 0.1 * 2.5 * 0.7, 1e-12, "second AT injection tick");
  assertClose(run(4, true, 3), 0.1 * 2.5 * 0.7, 1e-12, "second AFTER injection tick");
  assert.equal(Math.abs(run(2, false, -1)), 0);       // no injection at all -> 0
});

/* ───────────────────────── C10 (spec §15, §41) ───────────────────────── */

test("C10: global gate zero when rootInjected=false", () => {
  const { ctx } = fixture();
  const tr = gatedTrace();
  tr.rootInjected = false; tr.rootInjectionTick = -1;
  const { credit, decay } = runRule("hsp_error_gated", ctx, tr,
    { gate: "global_root", signal: "second", decayPolicy: "when_gated" });
  // spec §15.2 gate 1: g = 1[rootInjected] = 0 -> zero credit everywhere
  // (compare magnitudes: η·0·s·x is −0 when s·x < 0, which is still exactly zero)
  assert.deepEqual(Array.from(credit, Math.abs), [0, 0, 0]);
  // and when_gated decay is −γ·g·W = 0 too
  assert.deepEqual(Array.from(decay, Math.abs), [0, 0, 0]);
  // with decayPolicy always the decay survives the closed gate
  const a = runRule("hsp_error_gated", ctx, tr,
    { gate: "global_root", signal: "second", decayPolicy: "always" });
  assertClose(a.decay[0], -0.01 * 1.5); assertClose(a.decay[1], -0.01 * 2.0);
  assertClose(a.decay[2], -0.01 * 0.5);
});

test("C10: local_after_root zero before injection tick, active at/after", () => {
  const { ctx } = fixture();
  const tr = gatedTrace();          // root tick 3; t²_3 = 2 (before), t²_4 = 4 (after)
  const { credit } = runRule("hsp_error_gated", ctx, tr,
    { gate: "local_after_root", signal: "second", decayPolicy: "when_gated" });
  // spec §15.2 gate 2: g_i = 1[n=2]·1[t²_i >= t_root]
  assert.equal(Math.abs(credit[0]), 0);               // receiver 3 gated out
  // receiver 4 passes: η·z_4·x_j -> k1: 0.1·(−2)·1.5 = −0.3, k2: 0.1·(−2)·(−0.5) = 0.1
  assertClose(credit[1], 0.1 * (-2) * 1.5);
  assertClose(credit[2], 0.1 * (-2) * (-0.5));
});

test("C10: any_late + signal second reduces to gated C7 form", () => {
  const { ctx } = fixture();
  const tr = lateTrace();           // receiver 3 one event, receiver 4 two events
  const g = runRule("hsp_error_gated", ctx, tr,
    { gate: "any_late", signal: "second", decayPolicy: "always" });
  // spec §15.2 gate 3 + §15.3 second == §12.2: η·1[n=2]·z_i·x_j
  assert.equal(Math.abs(g.credit[0]), 0);
  assertClose(g.credit[1], 0.1 * (-2) * 1.5);
  assertClose(g.credit[2], 0.1 * (-2) * (-0.5));
  // and matches C7 buffer-for-buffer under the same cfg
  const c7 = runRule("hsp_late_only", ctx, tr, { decayPolicy: "always" });
  assert.deepEqual(Array.from(g.credit), Array.from(c7.credit));
  assert.deepEqual(Array.from(g.decay), Array.from(c7.decay));
});

test("C10: decay policy independent of signal choice; spec decay values", () => {
  const { ctx } = fixture();
  const tr = gatedTrace();          // local gate: g_3 = 0, g_4 = 1
  const signals = ["last", "second", "late_minus_early"];
  // spec §15.4: D is chosen independently of s
  const expect = {
    always: [-0.01 * 1.5, -0.01 * 2.0, -0.01 * 0.5],
    when_gated: [0, -0.01 * 2.0, -0.01 * 0.5],        // −γ·g_i·W
    never: [0, 0, 0],
  };
  for (const policy of Object.keys(expect)) {
    let ref = null;
    for (const signal of signals) {
      const { decay } = runRule("hsp_error_gated", ctx, tr,
        { gate: "local_after_root", signal, decayPolicy: policy });
      for (let k = 0; k < 3; k++)
        assertClose(decay[k], expect[policy][k], 1e-12, `${policy}/${signal}/k${k}`);
      if (ref) assert.deepEqual(Array.from(decay), ref, `${policy}: signal changed decay`);
      ref = Array.from(decay);
    }
  }
});

test("C10: signal choices last / second / late_minus_early formulas", () => {
  const { ctx } = fixture();
  // one-event receiver 3 (l=y=0.7) + two-event receiver 4 (y=5, z=l=−2), global gate open
  const tr = lateTrace();
  tr.rootInjected = true; tr.rootInjectionTick = 3;
  const over = { gate: "global_root", decayPolicy: "always" };
  // spec §15.3 last: s_i = l_i (for n=1 that is y_i)
  const L = runRule("hsp_error_gated", ctx, tr, { ...over, signal: "last" });
  assertClose(L.credit[0], 0.1 * 0.7 * 1.5, 1e-12, "last, one-event receiver");
  assertClose(L.credit[1], 0.1 * (-2) * 1.5);
  assertClose(L.credit[2], 0.1 * (-2) * (-0.5));
  // spec §15.3 second: s_i = z_i, absent -> 0
  const S = runRule("hsp_error_gated", ctx, tr, { ...over, signal: "second" });
  assert.equal(Math.abs(S.credit[0]), 0);
  assertClose(S.credit[1], 0.1 * (-2) * 1.5);
  assertClose(S.credit[2], 0.1 * (-2) * (-0.5));
  // spec §15.3 late_minus_early: s_i = z_i − y_i if n=2 else 0; z_4−y_4 = −2−5 = −7
  const D = runRule("hsp_error_gated", ctx, tr, { ...over, signal: "late_minus_early" });
  assert.equal(Math.abs(D.credit[0]), 0);
  assertClose(D.credit[1], 0.1 * (-7) * 1.5);
  assertClose(D.credit[2], 0.1 * (-7) * (-0.5));
});

/* ───────────────────────── BCM (spec §9) ───────────────────────── */

test("BCM: theta trajectory over 3 hand-fed samples; credit uses previous theta", () => {
  const { ctx, E } = fixture();
  const rule = RULES.bcm;
  const rho = 0.1;
  const cfg = { ...rule.defaults, eta: ETA, gamma: GAMMA,
    thetaRate: rho, thetaInit: 1.0, activityMode: "abs", weightSpace: "effective" };
  const state = rule.initState(ctx, cfg);
  assert.equal(state.theta[3], 1.0); assert.equal(state.theta[4], 1.0);

  // spec §9.2 recursion θ' = (1−ρ)θ + ρ·r², r = |y| (abs mode), computed here from
  // the spec formula and compared after every afterUpdate.
  const samples = [
    [1.5, -0.5, 0, 0.7, -0.5],
    [2, 0, 0, 1, 2],
    [1, 1, 0, 0.5, 3],
  ];
  const th = new Array(N).fill(1.0);                  // expected trajectory
  const credit = new Float64Array(E.n), decay = new Float64Array(E.n);
  for (const f of samples) {
    const tr = mkTrace(); tr.first.set(f);
    credit.fill(0); decay.fill(0);
    rule.credit(ctx, tr, state, cfg, credit, decay);
    // spec §9.3: Δcredit = η·M_ij·x_j·y_i·(r_i − θ_i) with θ from the PREVIOUS sample
    const eM = [1, 1, -1];
    const exp = [
      ETA * eM[0] * f[0] * f[3] * (Math.abs(f[3]) - th[3]),
      ETA * eM[1] * f[0] * f[4] * (Math.abs(f[4]) - th[4]),
      ETA * eM[2] * f[1] * f[4] * (Math.abs(f[4]) - th[4]),
    ];
    for (let k = 0; k < 3; k++) assertClose(credit[k], exp[k], 1e-12, `credit k${k}`);
    // decay −γW is unconditional (spec §9.3)
    assertClose(decay[0], -GAMMA * 1.5); assertClose(decay[1], -GAMMA * 2.0);
    assertClose(decay[2], -GAMMA * 0.5);
    rule.afterUpdate(ctx, tr, state, cfg);
    for (let i = 0; i < N; i++) {
      const r = Math.abs(f[i]);
      th[i] = (1 - rho) * th[i] + rho * r * r;
      assertClose(state.theta[i], th[i], 1e-12, `theta[${i}]`);
    }
  }
  // hand-checked endpoints of the recursion:
  //   θ_3: 1 -> .9+.1·0.49=.949 -> .9·.949+.1·1=.9541 -> .9·.9541+.1·.25=.88369
  //   θ_4: 1 -> .9+.1·0.25=.925 -> .9·.925+.1·4=1.2325 -> .9·1.2325+.1·9=2.00925
  assertClose(state.theta[3], 0.88369, 1e-9);
  assertClose(state.theta[4], 2.00925, 1e-9);
});

test("BCM: plasticity sign flips when r crosses theta", () => {
  const { ctx, E } = fixture();
  const rule = RULES.bcm;
  const cfg = { ...rule.defaults, eta: ETA, gamma: 0,
    thetaRate: 0.1, thetaInit: 1.0, activityMode: "abs", weightSpace: "effective" };
  const creditFor = (y3) => {
    const state = rule.initState(ctx, cfg);           // θ = 1
    const tr = mkTrace();
    tr.first[0] = 1.5; tr.first[3] = y3;
    const credit = new Float64Array(E.n), decay = new Float64Array(E.n);
    rule.credit(ctx, tr, state, cfg, credit, decay);
    return credit[0];                                 // edge (3,0), M=+1
  };
  // x>0, y>0, M=+1: sign of Δ is the sign of (r − θ)
  assert.ok(creditFor(0.5) < 0, "r=0.5 < θ=1 -> depression");
  assert.ok(creditFor(2.0) > 0, "r=2 > θ=1 -> potentiation");
  // exact values: η·x·y·(r−θ): 0.1·1.5·0.5·(−0.5) = −0.0375; 0.1·1.5·2·1 = 0.3
  assertClose(creditFor(0.5), 0.1 * 1.5 * 0.5 * (0.5 - 1));
  assertClose(creditFor(2.0), 0.1 * 1.5 * 2 * (2 - 1));
});

/* ─────────────── reserved-injection control (spec §29, §49) ─────────────── */

test("reserved-injection: exhausted root still receives the teaching event", () => {
  setNONLIN("linear");
  // in1(0) -> root fires t1; root self-loop fires t2 (both firings spent);
  // in1 -> latent 4 (t1) -> out (t2), so errT = 3 lands after exhaustion.
  const M = zeros(), W = zeros();
  M[2][0] = 1; W[2][0] = 1;
  M[2][2] = 1; W[2][2] = 1;
  M[4][0] = 1; W[4][0] = 1;
  M[3][4] = 1; W[3][4] = 1;
  // x1=2: ŷ = out(t2) = 2, y = −1 -> y·ŷ = −2 < 1 -> dLdy = ŷ−y = 3 (squared hinge)
  const base = runCircuit(W, M, N, 2, 0, -1, false);
  assert.equal(base.cnt[2], 2);
  assert.equal(base.rootInjectionAttempted, true);
  assert.equal(base.rootInjected, false);             // both firings spent -> no injection
  assert.equal(base.rootInjectionTick, -1);
  assert.equal(base.second[2], 2);                    // self-loop echo, NOT the error
  assert.equal(base.secondTick[2], 2);

  const res = runCircuit(W, M, N, 2, 0, -1, false, undefined, { reservedRoot: true });
  assert.equal(res.rootInjected, true);
  assert.equal(res.rootInjectionTick, 3);             // errT = outTick+1 = 3
  assert.equal(res.rootInjectionValue, 3);            // dLdy = 2 − (−1) = 3
  assert.equal(res.secondTick[2], 3);                 // teaching event recorded as second
  assert.equal(res.second[2], 3);
  assert.equal(res.cnt[2], 2);                        // spikeCount stays <= 2
  assert.equal(res.last[2], 3);                       // invariant second == last at cnt=2
});

/* ─────────────── random_norm_matched control (spec §29) ─────────────── */

test("random_norm_matched: credit norm equals the C6 delta norm; decay stays zero", () => {
  const { ctx, E } = fixture();
  const rule = RULES.random_norm_matched;
  const cfg = { ...rule.defaults, eta: ETA, gamma: GAMMA };
  const tr = lateTrace();                             // l_3 = 0.7, l_4 = −2
  ctx.rng = mkRng(42);
  const credit = new Float64Array(E.n), decay = new Float64Array(E.n);
  rule.credit(ctx, tr, {}, cfg, credit, decay);
  // C6 delta (spec §11.1): d_k = η·l_i·x_j − γ·W_ij
  //   k0: 0.1·0.7·1.5 − 0.01·1.5 = 0.105−0.015 = 0.09
  //   k1: 0.1·(−2)·1.5 − 0.01·2.0 = −0.3−0.02 = −0.32
  //   k2: 0.1·(−2)·(−0.5) − 0.01·0.5 = 0.1−0.005 = 0.095
  const d = [0.1 * 0.7 * 1.5 - 0.01 * 1.5,
    0.1 * (-2) * 1.5 - 0.01 * 2.0,
    0.1 * (-2) * (-0.5) - 0.01 * 0.5];
  const target = Math.hypot(d[0], d[1], d[2]);
  assertClose(Math.hypot(credit[0], credit[1], credit[2]), target, 1e-9, "norm matched");
  assert.ok(credit.some((v) => v !== 0), "direction must be nonzero");
  assert.deepEqual(Array.from(decay), [0, 0, 0], "decay buffer stays zero");

  // deterministic under the same rng seed
  const c2 = new Float64Array(E.n), d2 = new Float64Array(E.n);
  ctx.rng = mkRng(42);
  rule.credit(ctx, tr, {}, cfg, c2, d2);
  assert.deepEqual(Array.from(c2), Array.from(credit));

  // zero C6 delta (silent trace, gamma=0) -> zero credit
  const c3 = new Float64Array(E.n), d3 = new Float64Array(E.n);
  ctx.rng = mkRng(42);
  rule.credit(ctx, mkTrace(), {}, { ...cfg, gamma: 0 }, c3, d3);
  assert.deepEqual(Array.from(c3), [0, 0, 0]);
  assert.deepEqual(Array.from(d3), [0, 0, 0]);
});

test("random_norm_matched: pipeline run deterministic given the same ruleRng seed", () => {
  setNONLIN("linear");
  const mkM = () => {
    const M = zeros();
    M[3][0] = 1; M[3][1] = -1; M[2][3] = 1; M[4][0] = 1; M[3][4] = 1;
    return M;
  };
  const run = () => trainWithRule(mkM(), N, 40, 0.05, 0.01, 5,
    mkTask(mkRng(7)), mkGauss(mkRng(11)),
    { ruleId: "random_norm_matched", ruleRng: mkRng(1234), curve: true });
  const a = run(), b = run();
  assert.deepEqual(a.W, b.W);
  assert.deepEqual(a.curve, b.curve);
});

/* ─────────────── oracle_gradient alignment (spec §6.5) ─────────────── */

test("oracle_gradient: alignment 1.0 and signAgree 1.0 (its credit IS -gradient)", () => {
  setNONLIN("linear");
  const n8 = 8;
  const M = zeros(n8);
  M[3][0] = 1; M[3][1] = 1;        // out fires t1 from both inputs
  M[2][3] = 1;                     // root driven by out
  M[4][0] = 1; M[4][1] = -1;       // latent path
  M[3][4] = 1;                     // out second event at t2
  M[5][2] = 1; M[6][5] = -1;       // error propagates onward
  const res = trainWithRule(M, n8, 60, 0.01, 0, 0,
    mkTask(mkRng(3)), mkGauss(mkRng(5)),
    { ruleId: "oracle_gradient", measure: true });
  assert.notEqual(res.align, null, "at least one measured sample with defined gradient");
  // cos(−η·g, −g) = 1 exactly for any η > 0
  assertClose(res.align, 1.0, 1e-9, "cosine alignment");
  assert.equal(res.signAgree, 1, "every nonzero credit agrees in sign with −g");
});
