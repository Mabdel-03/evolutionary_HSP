/* Spec §39 "Deterministic unit-test trace" — hand-built one-edge traces fed straight
 * into rule.credit(), asserting the PRE-CLIP credit/decay numbers derived from the
 * spec's formulas (arithmetic shown in comments; nothing copied from rules.js).
 *
 * Canonical §39 setup, active edge j -> i:
 *   M[i][j] = +1, W[i][j] = 0.5, x_j = 2, first receiver y_i = 3,
 *   second receiver z_i = -1 (so cnt[i] = 2 and last l_i = -1),
 *   eta = 0.1, gamma = 0.01.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { buildEdges } from "../src/core/circuit.js";
import { RULES } from "../src/plasticity/rules.js";

const N = 5;
const I = 4, J = 1; // receiver i (latent), sender j (input) — roles don't matter here

function assertClose(a, b, eps = 1e-12, msg) {
  assert.ok(
    Math.abs(a - b) <= eps,
    (msg ? msg + ": " : "") + `expected ${b}, got ${a} (|diff| = ${Math.abs(a - b)})`,
  );
}

function mkNet({ m = +1, w = 0.5 } = {}) {
  const M = Array.from({ length: N }, () => new Array(N).fill(0));
  const W = Array.from({ length: N }, () => new Array(N).fill(0));
  M[I][J] = m;
  W[I][J] = w;
  const E = buildEdges(M, N);
  assert.equal(E.n, 1); // exactly the one edge under test
  const ctx = { N, M, W, E, steps: 1, sampleIndex: 0, rng: null, oracleGrad: null };
  return ctx;
}

function mkTrace() {
  return {
    first: new Float64Array(N),
    last: new Float64Array(N),
    second: new Float64Array(N),
    cnt: new Uint8Array(N),
    firstTick: new Int32Array(N).fill(-1),
    secondTick: new Int32Array(N).fill(-1),
    rootInjected: false,
    rootInjectionTick: -1,
  };
}

/* one firing: last = first, second stays 0 */
function fire1(tr, n, v, tick = 0) {
  tr.first[n] = v; tr.last[n] = v; tr.cnt[n] = 1; tr.firstTick[n] = tick;
}
/* two firings: last = second */
function fire2(tr, n, v1, v2, t1 = 0, t2 = 1) {
  tr.first[n] = v1; tr.second[n] = v2; tr.last[n] = v2; tr.cnt[n] = 2;
  tr.firstTick[n] = t1; tr.secondTick[n] = t2;
}

/* invoke the rule AS A METHOD (some rules use `this`), return the k=0 edge buffers */
function runRule(id, ctx, tr, over = {}) {
  const rule = RULES[id];
  const cfg = { ...rule.defaults, ...over };
  const credit = new Float64Array(ctx.E.n);
  const decay = new Float64Array(ctx.E.n);
  const state = rule.initState ? rule.initState(ctx, cfg) : {};
  if (rule.observeTrace) rule.observeTrace(ctx, tr, state, cfg);
  rule.credit(ctx, tr, state, cfg, credit, decay);
  return { credit: credit[0], decay: decay[0], total: credit[0] + decay[0], state, cfg };
}

const ETA = 0.1, GAMMA = 0.01, Wij = 0.5;
const XJ = 2, YI = 3, ZI = -1;

/* canonical two-event trace of the §39 table */
function tableTrace() {
  const tr = mkTrace();
  fire1(tr, J, XJ, 0);          // sender: one event, x_j = 2
  fire2(tr, I, YI, ZI, 1, 3);   // receiver: y_i = 3 then z_i = -1, so l_i = -1
  return tr;
}

/* ───────────────────────── §39 one-edge table (cnt[i] = 2) ───────────────────────── */

test("§39 table: C2 hebbian — credit 0.6, decay -0.005, total 0.595", () => {
  const ctx = mkNet();
  const r = runRule("hebbian", ctx, tableTrace(), { eta: ETA, gamma: GAMMA });
  // spec §7.1: ΔW = η·y_i·x_j − γ·W = 0.1*3*2 − 0.01*0.5 = 0.6 − 0.005 = 0.595
  assertClose(r.credit, 0.6, 1e-12, "C2 credit");
  assertClose(r.decay, -0.005, 1e-12, "C2 decay");
  assertClose(r.total, 0.595, 1e-12, "C2 total");
});

test("§39 table: C6 formula (hsp_first_last_projected) — total -0.205", () => {
  const ctx = mkNet();
  const r = runRule("hsp_first_last_projected", ctx, tableTrace(), { eta: ETA, gamma: GAMMA });
  // spec §11.1: ΔW = η·l_i·x_j − γ·W, l_i = z_i = −1 (n_i = 2)
  //           = 0.1*(−1)*2 − 0.005 = −0.2 − 0.005 = −0.205
  assertClose(r.credit, -0.2, 1e-12, "C6 credit");
  assertClose(r.decay, -0.005, 1e-12, "C6 decay");
  assertClose(r.total, -0.205, 1e-12, "C6 total");
});

test("§39 table: reserved-injection control uses the identical C6 formula", () => {
  const ctx = mkNet();
  const r = runRule("hsp_first_last_reserved_injection", ctx, tableTrace(),
    { eta: ETA, gamma: GAMMA });
  // same formula as C6 (spec §29 control differs only in circuit wiring): total −0.205
  assertClose(r.total, -0.205, 1e-12, "reserved-injection total");
});

test("§39 table: C7 late-only — credit -0.2, total -0.205", () => {
  const ctx = mkNet();
  const r = runRule("hsp_late_only", ctx, tableTrace(),
    { eta: ETA, gamma: GAMMA, decayPolicy: "always" });
  // spec §12.2: ΔW = η·1[n_i=2]·z_i·x_j − γ·W = 0.1*(−1)*2 − 0.005 = −0.205
  assertClose(r.credit, -0.2, 1e-12, "C7 credit");
  assertClose(r.decay, -0.005, 1e-12, "C7 decay");
  assertClose(r.total, -0.205, 1e-12, "C7 total");
});

test("§39 table: C8 late-minus-early — credit -0.8, total -0.805", () => {
  const ctx = mkNet();
  const r = runRule("hsp_late_minus_early", ctx, tableTrace(),
    { eta: ETA, gamma: GAMMA, decayPolicy: "always" });
  // spec §13.2: ΔW = η·1[n_i=2]·(z_i − y_i)·x_j − γ·W
  //           = 0.1*(−1 − 3)*2 − 0.005 = −0.8 − 0.005 = −0.805
  assertClose(r.credit, -0.8, 1e-12, "C8 credit");
  assertClose(r.decay, -0.005, 1e-12, "C8 decay");
  assertClose(r.total, -0.805, 1e-12, "C8 total");
});

/* ─────────────────────── §39 no-second-event rows (cnt[i] = 1) ─────────────────────── */

function oneEventTrace() {
  const tr = mkTrace();
  fire1(tr, J, XJ, 0);  // x_j = 2
  fire1(tr, I, YI, 1);  // y_i = 3, no second event: last = first = 3, second = 0
  return tr;
}

test("§39 no-second-event: C6 uses last = first and totals 0.595", () => {
  const ctx = mkNet();
  const r = runRule("hsp_first_last_projected", ctx, oneEventTrace(), { eta: ETA, gamma: GAMMA });
  // §11.1: l_i = y_i = 3 when n_i = 1 → 0.1*3*2 − 0.005 = 0.595
  assertClose(r.total, 0.595, 1e-12, "C6 one-event total");
});

test("§39 no-second-event: C7 has zero credit, totals -0.005 under decay_policy=always", () => {
  const ctx = mkNet();
  const r = runRule("hsp_late_only", ctx, oneEventTrace(),
    { eta: ETA, gamma: GAMMA, decayPolicy: "always" });
  assertClose(r.credit, 0, 1e-12, "C7 one-event credit must be exactly zero");
  assertClose(r.total, -0.005, 1e-12, "C7 one-event total");
});

test("§12.3 decay policies gate the no-late decay (when_late / never give 0 total)", () => {
  const ctx = mkNet();
  const whenLate = runRule("hsp_late_only", ctx, oneEventTrace(),
    { eta: ETA, gamma: GAMMA, decayPolicy: "when_late" });
  assertClose(whenLate.total, 0, 1e-12, "when_late without a late event: no decay");
  const never = runRule("hsp_late_only", ctx, oneEventTrace(),
    { eta: ETA, gamma: GAMMA, decayPolicy: "never" });
  assertClose(never.total, 0, 1e-12, "never: no decay");
  // and with a late event, when_late decays: total −0.2 − 0.005 = −0.205
  const gated = runRule("hsp_late_only", ctx, tableTrace(),
    { eta: ETA, gamma: GAMMA, decayPolicy: "when_late" });
  assertClose(gated.total, -0.205, 1e-12, "when_late with a late event");
});

test("§39 no-second-event: C8 has zero credit, totals -0.005", () => {
  const ctx = mkNet();
  const r = runRule("hsp_late_minus_early", ctx, oneEventTrace(),
    { eta: ETA, gamma: GAMMA, decayPolicy: "always" });
  assertClose(r.credit, 0, 1e-12, "C8 one-event credit must be exactly zero");
  assertClose(r.total, -0.005, 1e-12, "C8 one-event total");
});

/* ───────────────────────────── §39.1 Oja (effective space) ───────────────────────────── */

test("§39.1 Oja effective, gamma=0: total 0.15", () => {
  const ctx = mkNet(); // M = +1, W = 0.5
  const r = runRule("oja", ctx, oneEventTrace(),
    { eta: ETA, gamma: 0, weightSpace: "effective" });
  // spec §8.1: ΔW = η·M·y·x − η·y²·W − γ·W
  //          = 0.1*1*3*2 − 0.1*9*0.5 − 0 = 0.6 − 0.45 = 0.15
  assertClose(r.total, 0.15, 1e-12, "Oja gamma=0 total");
});

test("§39.1 Oja effective, gamma=0.01: total 0.145", () => {
  const ctx = mkNet();
  const r = runRule("oja", ctx, oneEventTrace(),
    { eta: ETA, gamma: GAMMA, weightSpace: "effective" });
  // 0.15 − 0.01*0.5 = 0.145; decay component is exactly −γW = −0.005
  assertClose(r.decay, -0.005, 1e-12, "Oja decay component");
  assertClose(r.total, 0.145, 1e-12, "Oja gamma=0.01 total");
});

test("§39.1 Oja effective on an INHIBITORY edge follows ΔW = ηMyx − ηy²W − γW", () => {
  const ctx = mkNet({ m: -1, w: Wij });
  const r = runRule("oja", ctx, oneEventTrace(),
    { eta: ETA, gamma: GAMMA, weightSpace: "effective" });
  // M = −1: ΔW = 0.1*(−1)*3*2 − 0.1*9*0.5 − 0.01*0.5
  //            = −0.6 − 0.45 − 0.005 = −1.055
  assertClose(r.credit, -1.05, 1e-12, "Oja inhibitory credit (−0.6 − 0.45)");
  assertClose(r.decay, -0.005, 1e-12, "Oja inhibitory decay");
  assertClose(r.total, -1.055, 1e-12, "Oja inhibitory total");
});

/* ─────────────────────────────── §39.2 timing (C5 STDP) ─────────────────────────────── */

/* t_pre = 1, t_post = 2 → Δt = t_i − t_j = +1; with A_+ = 1, τ_+ = 1:
 * K = A_+ · e^{−Δt/τ_+} = e^{−1}  (spec §10.2) */
function timingTrace(yVal = YI) {
  const tr = mkTrace();
  fire1(tr, J, XJ, 1); // pre at tick 1, x = 2
  fire1(tr, I, yVal, 2); // post at tick 2
  return tr;
}
const STDP_CFG = {
  eta: ETA, gamma: GAMMA, aPlus: 1, aMinus: 1, tauPlus: 1, tauMinus: 1, zeroLag: 0,
};
const K1 = Math.exp(-1);

test("§39.2 stdp_pair signed_product: credit = η·(x·y)·e^{-1}, exact sign", () => {
  const ctx = mkNet();
  const pos = runRule("stdp_pair", ctx, timingTrace(3),
    { ...STDP_CFG, amplitudeMode: "signed_product" });
  // q = x·y = 2*3 = 6 → credit = 0.1*6*e^{−1}; total adds decay −0.005
  assertClose(pos.credit, 0.1 * 6 * K1, 1e-12, "signed_product credit (pre-before-post > 0)");
  assertClose(pos.total, 0.1 * 6 * K1 - 0.005, 1e-12, "signed_product total");

  const neg = runRule("stdp_pair", ctx, timingTrace(-3),
    { ...STDP_CFG, amplitudeMode: "signed_product" });
  // q = 2*(−3) = −6 → credit = −0.1*6*e^{−1}: the signed value flips the sign
  assertClose(neg.credit, -0.1 * 6 * K1, 1e-12, "signed_product credit with negative post");
});

test("§39.2 stdp_pair absolute_product: credit = η·|x·y|·e^{-1} regardless of sign", () => {
  const ctx = mkNet();
  const r = runRule("stdp_pair", ctx, timingTrace(-3),
    { ...STDP_CFG, amplitudeMode: "absolute_product" });
  // q = |2·(−3)| = 6 → credit = 0.1*6*e^{−1} > 0 even with the negative post value
  assertClose(r.credit, 0.1 * 6 * K1, 1e-12, "absolute_product credit");
});

test("§39.2 stdp_pair unit_event: credit = η·1·e^{-1}", () => {
  const ctx = mkNet();
  const r = runRule("stdp_pair", ctx, timingTrace(3),
    { ...STDP_CFG, amplitudeMode: "unit_event" });
  // q = 1 → credit = 0.1*e^{−1}
  assertClose(r.credit, 0.1 * K1, 1e-12, "unit_event credit");
});

test("§39.2 stdp_pair missing event: zero credit, decay only (spec §10.1/§10.5)", () => {
  const ctx = mkNet();
  // post never fires: firstTick[i] stays -1
  const noPost = mkTrace();
  fire1(noPost, J, XJ, 1);
  const a = runRule("stdp_pair", ctx, noPost, { ...STDP_CFG, amplitudeMode: "signed_product" });
  assertClose(a.credit, 0, 1e-12, "no-post credit");
  assertClose(a.total, -0.005, 1e-12, "no-post total = −γW");
  // pre never fires: firstTick[j] stays -1
  const noPre = mkTrace();
  fire1(noPre, I, YI, 2);
  const b = runRule("stdp_pair", ctx, noPre, { ...STDP_CFG, amplitudeMode: "signed_product" });
  assertClose(b.credit, 0, 1e-12, "no-pre credit");
  assertClose(b.total, -0.005, 1e-12, "no-pre total = −γW");
});

/* ─────────────────────── BCM first sample uses theta_init (spec §9) ─────────────────────── */

test("BCM first-sample credit uses theta_init: η·x·y·(|y|−θ₀) on a positive edge", () => {
  const ctx = mkNet(); // M = +1
  const r = runRule("bcm", ctx, oneEventTrace(), {
    eta: ETA, gamma: GAMMA, thetaRate: 0.01, thetaInit: 1.0,
    activityMode: "abs", weightSpace: "effective",
  });
  // §9.2 init θ_i = thetaInit = 1.0; §9.3: ΔW = η·M·x·y·(r − θ) − γW, r = |y| = 3
  // credit = 0.1*1*2*3*(3 − 1) = 0.6*2 = 1.2 ; decay = −0.005 ; total = 1.195
  assertClose(r.credit, 1.2, 1e-12, "BCM credit at theta_init");
  assertClose(r.decay, -0.005, 1e-12, "BCM decay");
  assertClose(r.total, 1.195, 1e-12, "BCM total");
  // theta must have been INITIALIZED to thetaInit for every neuron (deterministic mode)
  for (let n = 0; n < N; n++) assert.equal(r.state.theta[n], 1.0);
});

test("BCM abs activity mode: negative y still gives r = |y| (sign lives in x·y)", () => {
  const ctx = mkNet();
  const tr = mkTrace();
  fire1(tr, J, XJ, 0);
  fire1(tr, I, -3, 1); // y = −3 → r = |−3| = 3
  const r = runRule("bcm", ctx, tr, {
    eta: ETA, gamma: GAMMA, thetaRate: 0.01, thetaInit: 1.0,
    activityMode: "abs", weightSpace: "effective",
  });
  // credit = 0.1*1*2*(−3)*(3 − 1) = −1.2
  assertClose(r.credit, -1.2, 1e-12, "BCM credit with negative y under abs mode");
});

/* ──────────────── §3.4 component separation: C2 credit vs decay buffers ──────────────── */

test("§3.4 component logging: C2 fills decay = -γW and credit = η·y·x exactly", () => {
  const ctx = mkNet();
  const rule = RULES.hebbian;
  const cfg = { ...rule.defaults, eta: ETA, gamma: GAMMA };
  const credit = new Float64Array(ctx.E.n), decay = new Float64Array(ctx.E.n);
  rule.credit(ctx, tableTrace(), {}, cfg, credit, decay);
  // components must be SEPARATED, not pre-summed:
  //   credit buffer: η·y_i·x_j = 0.1*3*2 = 0.6      (no decay folded in)
  //   decay buffer:  −γ·W_ij  = −0.01*0.5 = −0.005  (no credit folded in)
  assertClose(credit[0], 0.1 * 3 * 2, 1e-15, "credit component pure");
  assertClose(decay[0], -0.01 * 0.5, 1e-15, "decay component pure");
  assertClose(credit[0] + decay[0], 0.595, 1e-12, "components sum to the table total");
});
