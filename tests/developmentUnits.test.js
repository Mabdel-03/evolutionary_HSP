/* Unit tests for the developmental modules D1-D8 plus devState/topology plumbing,
 * derived from the SPEC (synaptic_learning_rules_implementation_spec.md §17-§24, §41),
 * never from the implementations. Every expected number is hand-computed in a comment
 * from the spec formulas.
 *
 * Everything is constructed by hand — no pipeline: makeTopology on small hand masks,
 * allocDevState with explicit needs, hand-built SampleTrace objects, and stub streams
 * from mkRng/mkGauss. Structural hooks are called directly in the §27.4 order the
 * orchestrator uses.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { makeTopology, rebuild, pruneEdge, growEdge, topoStats, remapEdgeBuffer }
  from "../src/core/topology.js";
import { allocDevState, resetEdgeState, remapDevState, computeRelShares }
  from "../src/plasticity/devState.js";
import { mkRng, mkGauss } from "../src/core/prng.js";
import { D1, D2, D3 } from "../src/plasticity/developmentAdditive.js";
import { D6, D7 } from "../src/plasticity/developmentGrowth.js";
import { D4, D5, D8 } from "../src/plasticity/developmentStructural.js";

/* ── shared scaffolding ────────────────────────────────────────────────────── */

function assertClose(a, b, eps = 1e-12, msg = "") {
  assert.ok(Number.isFinite(a) && Math.abs(a - b) <= eps,
    `${msg} expected ${b}, got ${a} (|diff| > ${eps})`);
}
const zeros = (n) => Array.from({ length: n }, () => new Array(n).fill(0));

const ALL_NEEDS = ["activityEma", "efficacyEma", "relShare", "heteroSupportEma",
  "correlationEma", "stabilityScore", "lowScoreStreak", "capCandidate", "budget",
  "growthScoreCo", "growthScoreLate", "snapshotRing"];

/** Minimal SampleTrace (spec §2.1); D1-D3 read only EMAs, so an empty trace suffices. */
function mkTrace(n) {
  return {
    first: new Float64Array(n), second: new Float64Array(n), last: new Float64Array(n),
    cnt: new Uint8Array(n),
    firstTick: new Int32Array(n).fill(-1), secondTick: new Int32Array(n).fill(-1),
    rootInjected: false, rootInjectionTick: -1,
  };
}

/** Hand fixture: cells = [[i,j,sign]...], weights = [[i,j,w]...]. */
function mkFixture({ N, cells, weights = [], signedMask = true,
  sampleIndex = 30, steps = 50 }) {
  const MGenome = zeros(N);
  for (const [i, j, s] of cells) MGenome[i][j] = s;
  const topo = makeTopology(MGenome, N);
  const W = zeros(N);
  for (const [i, j, w] of weights) W[i][j] = w;
  const dev = allocDevState(topo, ALL_NEEDS);
  const ctx = {
    N, topo, W, sampleIndex, steps, signedMask,
    schedule: { etaMult: 1, competitionMult: 1, growthAllowed: true,
      pruningAllowed: true, structuralOpen: true },
    streams: { growth: mkRng(1), growthGauss: mkGauss(mkRng(2)), takeover: mkRng(3) },
    resetEdge: (i, j) => resetEdgeState(dev, topo, i, j),
  };
  return { MGenome, topo, W, dev, ctx };
}

const edgeK = (topo, i, j) => topo.edgeIndex[i * topo.N + j];
const inDegOf = (MLife, i) => MLife[i].reduce((c, v) => c + (v !== 0 ? 1 : 0), 0);
const snapW = (W) => W.map((r) => r.slice());

/** softmax(s/T) as spec §21.3 (max-shift is mathematically identical). */
function softmaxShares(scores, T) {
  const m = Math.max(...scores);
  const e = scores.map((s) => Math.exp((s - m) / T));
  const Z = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / Z);
}

/* ── topology / devState plumbing ──────────────────────────────────────────── */

test("T: remapEdgeBuffer carries values by (i,j) across a pruned-edge rebuild", () => {
  // edges row-major: k0=(1,0) k1=(2,0) k2=(2,1) k3=(3,2)
  const { topo, W, ctx } = mkFixture({ N: 4,
    cells: [[1, 0, 1], [2, 0, 1], [2, 1, 1], [3, 2, 1]] });
  const buf = Float64Array.from([10, 20, 30, 40]);
  const oldEdges = topo.edges;
  pruneEdge(topo, 2, 0, W, ctx.resetEdge, {});
  rebuild(topo);
  // new edges: (1,0) (2,1) (3,2) -> values 10, 30, 40 carried by (i,j)
  assert.equal(topo.edges.n, 3);
  const out = remapEdgeBuffer(buf, oldEdges, topo.edges, 4);
  assert.deepEqual(Array.from(out), [10, 30, 40]);
});

test("T: resetEdgeState zeroes exactly the (i,j) slots", () => {
  const { topo, dev } = mkFixture({ N: 4,
    cells: [[1, 0, 1], [2, 0, 1], [2, 1, 1], [3, 2, 1]] });
  dev.efficacyEma.set([1, 2, 3, 4]);       // k1 = (2,0)
  dev.stabilityScore.set([5, 6, 7, 8]);
  dev.lowScoreStreak.fill(5);
  dev.capCandidate.fill(1);
  dev.growthScoreCo.fill(2.5);
  dev.budget.set([1, 2, 3, 4]);
  dev.activityEma.set([5, 6, 7, 8]);
  dev.snapshotRing.set(2 * 4 + 0, [{ step: 1 }]);
  dev.snapshotRing.set(1 * 4 + 0, [{ step: 2 }]);
  resetEdgeState(dev, topo, 2, 0);
  assert.deepEqual(Array.from(dev.efficacyEma), [1, 0, 3, 4]);
  assert.deepEqual(Array.from(dev.stabilityScore), [5, 0, 7, 8]);
  assert.equal(dev.lowScoreStreak[2 * 4 + 0], 0);
  assert.equal(dev.lowScoreStreak[2 * 4 + 1], 5);   // untouched neighbor cell
  assert.equal(dev.capCandidate[2 * 4 + 0], 0);
  assert.equal(dev.capCandidate[3 * 4 + 2], 1);
  assert.equal(dev.growthScoreCo[2 * 4 + 0], 0);
  assert.equal(dev.growthScoreCo[2 * 4 + 1], 2.5);
  assert.ok(!dev.snapshotRing.has(2 * 4 + 0));
  assert.ok(dev.snapshotRing.has(1 * 4 + 0));
  // per-neuron state is NOT per-edge state and must survive
  assert.deepEqual(Array.from(dev.budget), [1, 2, 3, 4]);
  assert.deepEqual(Array.from(dev.activityEma), [5, 6, 7, 8]);
});

test("T: topoStats counts live edges by origin (spec §22.6)", () => {
  const { topo, W, ctx } = mkFixture({ N: 4, cells: [[1, 0, 1], [2, 0, 1]] });
  growEdge(topo, 3, 1, 1, 0.1, W, ctx.resetEdge, { origin: 2, step: 0 });
  growEdge(topo, 3, 2, 1, 0.1, W, ctx.resetEdge, { origin: 3, step: 4 });
  assert.deepEqual(topoStats(topo),
    { live: { inherited: 2, exuberant: 1, grown: 1 }, total: 4 });
  pruneEdge(topo, 1, 0, W, ctx.resetEdge, {});
  assert.deepEqual(topoStats(topo),
    { live: { inherited: 1, exuberant: 1, grown: 1 }, total: 3 });
});

/* ── D1: homeostatic scaling (spec §17.6, §41) ─────────────────────────────── */

// fixture: k0=(2,0) W=1.0, k1=(3,0) W=1.5, k2=(3,1) W=0.5
function d1Fixture() {
  const fx = mkFixture({ N: 4, cells: [[2, 0, 1], [3, 0, 1], [3, 1, 1]],
    weights: [[2, 0, 1.0], [3, 0, 1.5], [3, 1, 0.5]] });
  fx.cfg = { ...D1.defaults, eta: 0.001, targetActivity: 1.0 };
  return fx;
}

test("D1: activityEma == targetActivity gives zero delta (spec §17.6)", () => {
  const { dev, ctx, cfg } = d1Fixture();
  dev.activityEma[2] = 1.0; dev.activityEma[3] = 1.0;
  const out = new Float64Array(ctx.topo.edges.n);
  D1.computeAdditiveDelta(ctx, mkTrace(4), dev, cfg, out);
  assert.deepEqual(Array.from(out), [0, 0, 0]);
});

test("D1: under-activity scales all incoming edges up, ratio-preserving (§17.3)", () => {
  const { dev, ctx, cfg, W } = d1Fixture();
  dev.activityEma[2] = 1.0; dev.activityEma[3] = 0.4;
  const out = new Float64Array(ctx.topo.edges.n);
  D1.computeAdditiveDelta(ctx, mkTrace(4), dev, cfg, out);
  // dW = eta*(a* - ema)*W: k1 = 0.001*0.6*1.5 = 9e-4, k2 = 0.001*0.6*0.5 = 3e-4
  assertClose(out[1], 0.001 * 0.6 * 1.5, 1e-15, "k1");
  assertClose(out[2], 0.001 * 0.6 * 0.5, 1e-15, "k2");
  assert.equal(out[0], 0);                                 // receiver 2 at target
  assert.ok(out[1] > 0 && out[2] > 0);
  // §17.3: proportional scaling preserves the incoming ratio W1/W2 = 3
  assertClose((W[3][0] + out[1]) / (W[3][1] + out[2]), W[3][0] / W[3][1], 1e-12, "ratio");
});

test("D1: over-activity scales all incoming edges down proportionally (§17.6)", () => {
  const { dev, ctx, cfg } = d1Fixture();
  dev.activityEma[2] = 1.0; dev.activityEma[3] = 1.8;
  const out = new Float64Array(ctx.topo.edges.n);
  D1.computeAdditiveDelta(ctx, mkTrace(4), dev, cfg, out);
  // k1 = 0.001*(1-1.8)*1.5 = -1.2e-3, k2 = 0.001*(-0.8)*0.5 = -4e-4
  assertClose(out[1], -0.0012, 1e-15, "k1");
  assertClose(out[2], -0.0004, 1e-15, "k2");
});

/* ── D2: relative-efficacy competition (spec §18, §41) ─────────────────────── */

// fixture: k0=(2,0) single-input receiver; k1..k3 = (3,0),(3,1),(3,2), d_3 = 3
function d2Fixture(overrides = {}) {
  const fx = mkFixture({ N: 4, cells: [[2, 0, 1], [3, 0, 1], [3, 1, 1], [3, 2, 1]],
    weights: [[2, 0, 0.7], [3, 0, 1.0], [3, 1, 0.5], [3, 2, 0.25]] });
  fx.cfg = { ...D2.defaults, beta: 0.005, centering: "uniform_share",
    epsilon: 1e-8, ...overrides };
  return fx;
}

test("D2: equal efficacy EMAs give exactly zero uniform_share delta (§18.4, §41)", () => {
  const { dev, ctx, cfg } = d2Fixture();
  dev.efficacyEma.set([0.9, 0.4, 0.4, 0.4]);
  const out = new Float64Array(ctx.topo.edges.n);
  D2.computeAdditiveDelta(ctx, mkTrace(4), dev, cfg, out);
  // r = (0.4+eps)/(3*(0.4+eps)) = 1/3 = center -> delta 0
  for (let k = 0; k < 4; k++) assertClose(out[k], 0, 1e-15, `k${k}`);
});

test("D2: single-input target has zero competition delta (§18.3, §41)", () => {
  const { dev, ctx, cfg } = d2Fixture();
  dev.efficacyEma.set([0.9, 0.6, 0.3, 0.1]);
  const out = new Float64Array(ctx.topo.edges.n);
  D2.computeAdditiveDelta(ctx, mkTrace(4), dev, cfg, out);
  assert.equal(out[0], 0);                                 // d_2 = 1 -> zero (§18.3)
});

test("D2: above-average share grows, below-average shrinks, exact magnitudes (§18.4)", () => {
  const { dev, ctx, cfg } = d2Fixture();
  dev.efficacyEma.set([0.9, 0.6, 0.3, 0.1]);
  const out = new Float64Array(ctx.topo.edges.n);
  D2.computeAdditiveDelta(ctx, mkTrace(4), dev, cfg, out);
  // r_k = (u_k+eps)/S, S accumulated in edge order (§18.3), eps = 1e-8:
  const e = cfg.epsilon;
  const S = (0.6 + e) + (0.3 + e) + (0.1 + e);
  const r = [(0.6 + e) / S, (0.3 + e) / S, (0.1 + e) / S];
  // dW = beta*W*(r - 1/3): k1 ~ 0.005*1.0*(0.6-1/3)  = +1.3333e-3
  //                        k2 ~ 0.005*0.5*(0.3-1/3)  = -8.3333e-5
  //                        k3 ~ 0.005*0.25*(0.1-1/3) = -2.9167e-4
  assertClose(out[1], 0.005 * 1.0 * (r[0] - 1 / 3), 1e-12, "k1");
  assertClose(out[2], 0.005 * 0.5 * (r[1] - 1 / 3), 1e-12, "k2");
  assertClose(out[3], 0.005 * 0.25 * (r[2] - 1 / 3), 1e-12, "k3");
  assert.ok(out[1] > 0 && out[2] < 0 && out[3] < 0);
});

test("D2: weight_mass centering conserves total incoming magnitude (§18.5)", () => {
  const { dev, ctx, cfg } = d2Fixture({ centering: "weight_mass", epsilon: 1e-30 });
  dev.efficacyEma.set([0.9, 0.6, 0.3, 0.1]);
  const out = new Float64Array(ctx.topo.edges.n);
  D2.computeAdditiveDelta(ctx, mkTrace(4), dev, cfg, out);
  // §18.5: with rbar_i^W = sum(W r)/sum(W), sum_k dW_ik = beta*(sum(Wr) - rbar*sumW) = 0
  assertClose(out[1] + out[2] + out[3], 0, 1e-12, "sum dW over receiver 3");
  assert.ok(out[1] !== 0, "variant must still move individual weights");
  assert.equal(out[0], 0);                                 // single-input still zero
});

/* ── D3: axon-wide resource budget (spec §19.6) ────────────────────────────── */

// fixture: sender 0 -> receivers 2,3 (two branches); sender 1 -> receiver 3
// edges row-major: k0=(2,0), k1=(3,0), k2=(3,1)
function d3Fixture(w20, w30, w31, overrides = {}) {
  const fx = mkFixture({ N: 4, cells: [[2, 0, 1], [3, 0, 1], [3, 1, 1]],
    weights: [[2, 0, w20], [3, 0, w30], [3, 1, w31]] });
  fx.cfg = { ...D3.defaults, mode: "soft", kappa: 0.005, epsilon: 1e-30, ...overrides };
  fx.dev.budget.set([1, 1, 0, 0]);
  return fx;
}

test("D3: sender below budget gets zero soft penalty (§19.2, §19.6)", () => {
  const { dev, ctx, cfg } = d3Fixture(0.3, 0.3, 0.4);      // Q_0=0.6<1, Q_1=0.4<1
  const out = new Float64Array(ctx.topo.edges.n);
  D3.computeAdditiveDelta(ctx, mkTrace(4), dev, cfg, out);
  assert.deepEqual(Array.from(out), [0, 0, 0]);
});

test("D3: over-budget soft penalty is -kappa*W*(Q/B - 1) exactly (§19.2)", () => {
  const { dev, ctx, cfg } = d3Fixture(0.8, 0.7, 0.4);      // Q_0=1.5, B_0=1 -> over=0.5
  const out = new Float64Array(ctx.topo.edges.n);
  D3.computeAdditiveDelta(ctx, mkTrace(4), dev, cfg, out);
  // k0 = -0.005*0.8*0.5 = -2e-3; k1 = -0.005*0.7*0.5 = -1.75e-3; Q_1=0.4<1 -> k2 = 0
  assertClose(out[0], -0.002, 1e-12, "k0");
  assertClose(out[1], -0.00175, 1e-12, "k1");
  assert.equal(out[2], 0);
});

test("D3: two branches of one sender are coupled through Q_j (§19.6)", () => {
  // raising branch (2,0) alone raises the penalty on the OTHER branch (3,0)
  const a = d3Fixture(0.8, 0.7, 0.4);                      // Q_0 = 1.5, over = 0.5
  const outA = new Float64Array(a.ctx.topo.edges.n);
  D3.computeAdditiveDelta(a.ctx, mkTrace(4), a.dev, a.cfg, outA);
  const b = d3Fixture(1.3, 0.7, 0.4);                      // Q_0 = 2.0, over = 1.0
  const outB = new Float64Array(b.ctx.topo.edges.n);
  D3.computeAdditiveDelta(b.ctx, mkTrace(4), b.dev, b.cfg, outB);
  // (3,0)'s own W is unchanged, yet its penalty doubles: -1.75e-3 -> -3.5e-3
  assertClose(outA[1], -0.00175, 1e-12, "before");
  assertClose(outB[1], -0.0035, 1e-12, "after");
  assert.ok(outB[1] < outA[1]);
});

test("D3: hard projection enforces Q_j <= B_j + 1e-9 for every sender (§19.3, §19.6)", () => {
  const { dev, ctx, cfg, W } = d3Fixture(0.8, 0.7, 0.4, { mode: "hard" });
  dev.budget.set([0.5, 1, 0, 0]);                          // Q_0 = 1.5 over B_0 = 0.5
  D3.projectWeights(ctx, dev, cfg);
  // column scale = 0.5/1.5 = 1/3: W[2][0] = 0.8/3, W[3][0] = 0.7/3
  for (let j = 0; j < 4; j++) {
    let Q = 0;
    for (let i = 0; i < 4; i++) if (ctx.topo.MLife[i][j] !== 0) Q += W[i][j];
    assert.ok(Q <= dev.budget[j] + 1e-9, `Q_${j} = ${Q} > B = ${dev.budget[j]}`);
  }
  assertClose(W[2][0] / W[3][0], 0.8 / 0.7, 1e-9, "branch ratio preserved");
  assertClose(W[2][0] + W[3][0], 0.5, 1e-6, "column lands on the budget");
  assert.equal(W[3][1], 0.4);                              // under-budget sender untouched
});

test("D3: initial_multiple budgets are b * Q_j at initialization (§19.4)", () => {
  const { dev, ctx, cfg } = d3Fixture(0.8, 0.7, 0.4,
    { budgetMode: "initial_multiple", budgetMultiplier: 2 });
  dev.budget.fill(0);
  D3.initState(ctx, dev, cfg);
  // Q_0 = 0.8+0.7 = 1.5 -> B_0 = 3; Q_1 = 0.4 -> B_1 = 0.8; no out-edges -> 0
  assertClose(dev.budget[0], 3.0, 1e-12, "B_0");
  assertClose(dev.budget[1], 0.8, 1e-12, "B_1");
  assert.equal(dev.budget[2], 0);
  assert.equal(dev.budget[3], 0);
});

/* ── D4: branch-specific pruning with patience (spec §20, §41) ─────────────── */

function d4Cfg(overrides = {}) {
  return { ...D4.defaults,
    relativeEfficacyWeight: 0.5, heteroSupportWeight: 0.3, correlationWeight: 0.2,
    burdenWeight: 0.2, heteroScale: 1.0, burdenClipMax: 2.0,
    thresholdMode: "within_target_quantile", bottomQuantile: 0.25, patienceChecks: 3,
    structuralInterval: 5, epsilon: 1e-8, ...overrides };
}

test("D4: stability score matches §20.1-§20.2 by hand on a 3-edge fixture", () => {
  // receiver 3 <- senders 0,1,2; k0=(3,0) W=1.0, k1=(3,1) W=0.5, k2=(3,2) W=0.25
  const { dev, ctx } = mkFixture({ N: 4,
    cells: [[3, 0, 1], [3, 1, 1], [3, 2, -1]],
    weights: [[3, 0, 1.0], [3, 1, 0.5], [3, 2, 0.25]] });
  const cfg = d4Cfg();
  dev.budget.set([1, 1, 1, 0]);                    // Q_j: 1.0, 0.5, 0.25 (one edge each)
  dev.efficacyEma.set([0.6, 0.3, 0.1]);            // r ~ 0.6, 0.3, 0.1 (sum 1.0)
  dev.heteroSupportEma.set([0.2, 0.05, 0]);        // hN = h/(h+1): 1/6, 1/21, 0
  dev.correlationEma.set([0.5, -0.25, 0.8]);       // cN = (c+1)/2: 0.75, 0.375, 0.9
  computeRelShares(ctx, dev, 1e-8);
  D4.updateScores(ctx, dev, cfg);
  // bN_j = clip(Q/B, 0, 2)/2: 0.5, 0.25, 0.125
  // s0 = 0.5*0.6 + 0.3*(0.2/1.2)  + 0.2*0.75  - 0.2*0.5   = 0.3+0.05      +0.15 -0.1   = 0.4
  // s1 = 0.5*0.3 + 0.3*(0.05/1.05)+ 0.2*0.375 - 0.2*0.25  = 0.15+0.0142857+0.075-0.05  = 0.1892857
  // s2 = 0.5*0.1 + 0.3*0          + 0.2*0.9   - 0.2*0.125 = 0.05+0        +0.18 -0.025 = 0.205
  assertClose(dev.stabilityScore[0], 0.4, 1e-6, "s0");
  assertClose(dev.stabilityScore[1], 0.15 + 0.3 * (0.05 / 1.05) + 0.075 - 0.05, 1e-6, "s1");
  assertClose(dev.stabilityScore[2], 0.205, 1e-6, "s2");
});

// receiver 4 <- senders 0..3 (d=4, q=0.25 -> exactly 1 marked); W all 0.5
function d4StreakFixture() {
  const fx = mkFixture({ N: 5,
    cells: [[4, 0, 1], [4, 1, 1], [4, 2, 1], [4, 3, 1]],
    weights: [[4, 0, 0.5], [4, 1, 0.5], [4, 2, 0.5], [4, 3, 0.5]] });
  fx.dev.budget.fill(1);
  return fx;
}

test("D4: within_target_quantile marks exactly the bottom-quantile edge (§20.3)", () => {
  const { dev, ctx } = d4StreakFixture();
  dev.stabilityScore.set([0.2, 0.5, 0.6, 0.7]);    // bottom-1 of d=4 at q=0.25: (4,0)
  D4.updateStreaks(ctx, dev, d4Cfg());
  assert.equal(dev.lowScoreStreak[4 * 5 + 0], 1);
  assert.equal(dev.lowScoreStreak[4 * 5 + 1], 0);
  assert.equal(dev.lowScoreStreak[4 * 5 + 2], 0);
  assert.equal(dev.lowScoreStreak[4 * 5 + 3], 0);
});

test("D4: quantile tie breaks to the ascending sender (§20.3, determinism)", () => {
  const { dev, ctx } = d4StreakFixture();
  dev.stabilityScore.set([0.2, 0.2, 0.6, 0.7]);    // senders 0 and 1 tied at the bottom
  D4.updateStreaks(ctx, dev, d4Cfg());
  assert.equal(dev.lowScoreStreak[4 * 5 + 0], 1);  // lower sender takes the single slot
  assert.equal(dev.lowScoreStreak[4 * 5 + 1], 0);
});

test("D4: no prune before patienceChecks consecutive marks; event + reset state (§20.4-20.5)", () => {
  const { MGenome, topo, dev, ctx, W } = d4StreakFixture();
  Object.freeze(MGenome);                          // §40.10: genome immutability
  for (const row of MGenome) Object.freeze(row);
  const cfg = d4Cfg();                             // patienceChecks 3
  dev.efficacyEma.set([0.3, 0.4, 0.5, 0.6]);       // nonzero, to verify the reset
  dev.stabilityScore.set([0.2, 0.5, 0.6, 0.7]);
  for (let c = 1; c <= 3; c++) {
    ctx.sampleIndex = 5 * c;
    D4.updateStreaks(ctx, dev, cfg);
    const evs = D4.prunePass(ctx, dev, cfg) ?? [];
    if (c < 3) {                                   // §41 D4: not pruned before 3 checks
      assert.equal(evs.length, 0, `no prune at check ${c}`);
      assert.equal(topo.MLife[4][0], 1);
    } else {
      assert.equal(evs.length, 1);
      const ev = evs[0];
      assert.equal(ev.type, "prune");
      assert.equal(ev.pre, 0);
      assert.equal(ev.post, 4);
      assertClose(ev.magnitude, 0.5, 1e-12, "lostMagnitude");
      assertClose(ev.score, 0.2, 1e-9, "score carried on the event");
      // §20.5: MLife and W zeroed, per-edge dev state zeroed, genome untouched
      assert.equal(topo.MLife[4][0], 0);
      assert.equal(W[4][0], 0);
      assert.equal(dev.efficacyEma[0], 0);         // old edge index 0 = (4,0)
      assert.equal(dev.stabilityScore[0], 0);
      assert.equal(dev.lowScoreStreak[4 * 5 + 0], 0);
      assert.equal(MGenome[4][0], 1);              // frozen genome intact (§40.10)
    }
  }
});

test("D4: one above-threshold check resets the streak (§20.4, §41)", () => {
  const { topo, dev, ctx } = d4StreakFixture();
  const cfg = d4Cfg();
  const below = () => dev.stabilityScore.set([0.2, 0.5, 0.6, 0.7]);
  // two below-marks -> streak 2
  below(); D4.updateStreaks(ctx, dev, cfg);
  below(); D4.updateStreaks(ctx, dev, cfg);
  assert.equal(dev.lowScoreStreak[4 * 5 + 0], 2);
  // one above-threshold check -> streak resets to 0
  dev.stabilityScore.set([0.9, 0.5, 0.6, 0.7]);    // (4,0) now the best, (4,1) bottom
  D4.updateStreaks(ctx, dev, cfg);
  assert.equal(dev.lowScoreStreak[4 * 5 + 0], 0);
  // three more consecutive below-marks are again required before the prune
  for (let c = 1; c <= 3; c++) {
    ctx.sampleIndex = 20 + 5 * c;
    below(); D4.updateStreaks(ctx, dev, cfg);
    const evs = D4.prunePass(ctx, dev, cfg) ?? [];
    if (c < 3) {
      assert.equal(evs.filter((e) => e.pre === 0 && e.post === 4).length, 0);
      assert.equal(topo.MLife[4][0], 1);
    } else {
      assert.equal(evs.length, 1);
      assert.equal(topo.MLife[4][0], 0);
    }
  }
});

test("D4: prune event history has monotone steps and at most 10 snapshots (§20.8)", () => {
  const { dev, ctx } = d4StreakFixture();
  const cfg = d4Cfg();
  // static EMAs: r_0 ~ 0.05/1.25 = 0.04, others ~ 0.32 -> (4,0) always the bottom edge.
  // s_0 = 0.5*0.04 + 0.3*0 + 0.2*0.5 - 0.2*(0.5/1 clipped /2 = 0.25) = 0.02+0.1-0.05 = 0.07
  dev.efficacyEma.set([0.05, 0.4, 0.4, 0.4]);
  let evs = [];
  for (let t = 1; t <= 12; t++) {                  // 12 checks at steps 5,10,...,60
    ctx.sampleIndex = 5 * t;
    computeRelShares(ctx, dev, 1e-8);
    D4.updateScores(ctx, dev, cfg);
    if (t >= 10) D4.updateStreaks(ctx, dev, cfg);  // streak 3 reached at t = 12
    if (t === 12) evs = D4.prunePass(ctx, dev, cfg) ?? [];
  }
  assert.equal(evs.length, 1);
  const ev = evs[0];
  assertClose(ev.score, 0.07, 1e-6, "final stability score");
  assert.ok(Array.isArray(ev.history), "prune event must carry history (§20.8)");
  assert.ok(ev.history.length <= 10, `history capped at 10, got ${ev.history.length}`);
  assert.equal(ev.history.length, 10, "12 checks ran; the FINAL ten are kept");
  for (let t = 1; t < ev.history.length; t++) {
    assert.ok(Number.isFinite(ev.history[t].step), "snapshot carries its step");
    assert.ok(ev.history[t].step > ev.history[t - 1].step, "steps strictly increase");
  }
  assert.equal(ev.history[ev.history.length - 1].step, 60, "last snapshot = last check");
});

/* ── D5: synaptic takeover (spec §21.7) ────────────────────────────────────── */

// receiver 4 <- senders 0..3; k0=(2,0) is an unrelated receiver's edge.
// stabilityScore by edge: (2,0)=0.5, (4,0)=0.1, (4,1)=0.9, (4,2)=0.5, (4,3)=0.3
function d5Fixture() {
  const fx = mkFixture({ N: 5,
    cells: [[2, 0, 1], [4, 0, 1], [4, 1, 1], [4, 2, 1], [4, 3, 1]],
    weights: [[2, 0, 0.6], [4, 0, 0.8], [4, 1, 0.4], [4, 2, 0.3], [4, 3, 0.2]] });
  fx.dev.stabilityScore.set([0.5, 0.1, 0.9, 0.5, 0.3]);
  return fx;
}
const d5Cfg = (o = {}) => ({ ...D5.defaults, redistributionFraction: 0.5,
  temperature: 0.25, signPolicy: "all_survivors", ...o });

test("D5: redistribution conserved before any budget projection (§21.2-21.3, §21.7)", () => {
  const { topo, dev, ctx, W } = d5Fixture();
  const before = snapW(W);
  const pv = pruneEdge(topo, 4, 0, W, ctx.resetEdge, { step: 30 });  // lost = 0.8
  const evs = D5.takeover(ctx, dev, d5Cfg(), [pv]) ?? [];
  const R = 0.5 * 0.8;                                     // = 0.4
  // p = softmax([0.9, 0.5, 0.3]/0.25) = softmax([3.6, 2.0, 1.2])
  //   ~ [0.77367, 0.15620, 0.07013]; adds ~ [0.309467, 0.062481, 0.028052]
  const p = softmaxShares([0.9, 0.5, 0.3], 0.25);
  assertClose(W[4][1], 0.4 + R * p[0], 1e-9, "top survivor");
  assertClose(W[4][2], 0.3 + R * p[1], 1e-9, "mid survivor");
  assertClose(W[4][3], 0.2 + R * p[2], 1e-9, "low survivor");
  const added = (W[4][1] - before[4][1]) + (W[4][2] - before[4][2])
    + (W[4][3] - before[4][3]);
  assertClose(added, R, 1e-12, "sum of survivor increases == rho*lost");
  assert.equal(W[2][0], 0.6, "other receivers untouched");
  const tev = evs.find((e) => e.type === "takeover");
  assert.ok(tev && Array.isArray(tev.recipients), "takeover event with recipients");
  const evSum = tev.recipients.reduce((a, r) => a + (r.amount ?? r.added), 0);
  assertClose(evSum, R, 1e-12, "sum(recipients.amount) == rho*lostMagnitude");
});

test("D5: redistributionFraction = 0 is a no-op on W (§21.7)", () => {
  const { topo, dev, ctx, W } = d5Fixture();
  const pv = pruneEdge(topo, 4, 0, W, ctx.resetEdge, { step: 30 });
  const before = snapW(W);                                 // after the prune itself
  D5.takeover(ctx, dev, d5Cfg({ redistributionFraction: 0 }), [pv]);
  assert.deepEqual(snapW(W), before);
});

test("D5: lower temperature concentrates mass on the top-score survivor (§21.7)", () => {
  const run = (T) => {
    const { topo, dev, ctx, W } = d5Fixture();
    const pv = pruneEdge(topo, 4, 0, W, ctx.resetEdge, { step: 30 });
    D5.takeover(ctx, dev, d5Cfg({ temperature: T }), [pv]);
    return (W[4][1] - 0.4) / 0.4;                          // top survivor's share of R
  };
  const sharp = run(0.05), flat = run(5);
  // T=0.05: p_top = 1/(1+e^-8+e^-12) ~ 0.99966;  T=5: p_top ~ 0.35586
  assert.ok(sharp > flat, `share(T=0.05)=${sharp} must exceed share(T=5)=${flat}`);
  assert.ok(sharp > 0.99, "near-argmax at T=0.05");
  assert.ok(flat < 0.45, "near-uniform at T=5");
});

test("D5: no survivors -> capacity discarded, unallocated event, W unchanged (§21.3)", () => {
  const { topo, dev, ctx, W } = mkFixture({ N: 3,
    cells: [[1, 0, 1], [2, 0, 1]], weights: [[1, 0, 0.3], [2, 0, 0.5]] });
  dev.stabilityScore.set([0.5, 0.5]);
  const pv = pruneEdge(topo, 2, 0, W, ctx.resetEdge, { step: 30 });
  const before = snapW(W);
  const evs = D5.takeover(ctx, dev, d5Cfg(), [pv]) ?? [];
  assert.deepEqual(snapW(W), before);                      // nothing redistributed
  assert.equal(W[1][0], 0.3);
  assert.ok(evs.some((e) => e.unallocated), "unallocated takeover logged");
});

test("D5: same_mask_sign policy filters recipients on a mixed-sign fixture (§21.4)", () => {
  // pruned (4,0) has mask sign +1; survivors: (4,1)=+1 s=0.9, (4,2)=-1 s=0.5, (4,3)=+1 s=0.3
  const { topo, dev, ctx, W } = mkFixture({ N: 5,
    cells: [[4, 0, 1], [4, 1, 1], [4, 2, -1], [4, 3, 1]],
    weights: [[4, 0, 0.8], [4, 1, 0.4], [4, 2, 0.3], [4, 3, 0.2]] });
  dev.stabilityScore.set([0.1, 0.9, 0.5, 0.3]);
  const pv = pruneEdge(topo, 4, 0, W, ctx.resetEdge, { step: 30 });
  D5.takeover(ctx, dev, d5Cfg({ signPolicy: "same_mask_sign" }), [pv]);
  assert.equal(W[4][2], 0.3, "opposite-sign survivor receives nothing");
  // softmax over the two same-sign survivors only: p1 = e^3.6/(e^3.6+e^1.2) ~ 0.91683
  const p = softmaxShares([0.9, 0.3], 0.25);
  const R = 0.5 * 0.8;
  assertClose(W[4][1], 0.4 + R * p[0], 1e-9, "same-sign top");
  assertClose(W[4][3], 0.2 + R * p[1], 1e-9, "same-sign low");
  assertClose((W[4][1] - 0.4) + (W[4][3] - 0.2), R, 1e-12, "R conserved over the filtered set");
});

/* ── D6: exuberant connectivity and growth (spec §22, §41) ─────────────────── */

test("D6: initialExtraProbability = 1 fills every off-diagonal absent cell (§22.1)", () => {
  const { topo, dev, ctx, W } = mkFixture({ N: 4, cells: [[1, 0, 1], [2, 1, 1]] });
  const cfg = { ...D6.defaults, initialExtraProbability: 1 };
  const evs = D6.initStructure(ctx, dev, cfg) ?? [];
  assert.equal(evs.length, 10, "12 off-diagonal cells - 2 inherited = 10 new");
  for (const ev of evs) {
    assert.equal(ev.origin, 2, "temporary exuberant origin");
    assert.ok(ev.magnitude >= 0, "birth weight = scale*|gauss| >= 0 (§22.5)");
  }
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
    if (i === j) { assert.equal(topo.MLife[i][j], 0, "diagonal stays empty"); continue; }
    assert.ok(topo.MLife[i][j] === 1 || topo.MLife[i][j] === -1, `cell (${i},${j}) filled`);
    assert.ok(W[i][j] >= 0);
    assert.equal(topo.birthStep[i * 4 + j], 0, "birth step zero at lifetime start");
  }
  assert.ok(evs.some((e) => W[e.post][e.pre] > 0), "some birth weights are positive");
  rebuild(topo);
  assert.equal(topo.edges.n, 12);
  assert.deepEqual(topoStats(topo).live, { inherited: 2, exuberant: 10, grown: 0 });
});

test("D6: growth proposals never land on an active edge (§22.4, §41)", () => {
  // nearly-full mask: all 12 off-diagonal cells present except (0,1), (0,2), (0,3)
  const cells = [], weights = [];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
    if (i === j || (i === 0 && j >= 1)) continue;
    cells.push([i, j, 1]); weights.push([i, j, 0.9]);
  }
  const { topo, dev, ctx, W } = mkFixture({ N: 4, cells, weights });
  const cfg = { ...D6.defaults, ongoingGrowth: true, growthEventsPerCheck: 1 };
  ctx.schedule.growthAllowed = false;                      // §23.2 gate
  assert.equal((D6.grow(ctx, dev, cfg) ?? []).length, 0, "no growth when disallowed");
  ctx.schedule.growthAllowed = true;
  const grown = [];
  for (let t = 0; t < 200; t++) grown.push(...(D6.grow(ctx, dev, cfg) ?? []));
  // only 3 absent candidates exist; 200 proposals must fill exactly those, once each
  assert.equal(grown.length, 3);
  const landed = grown.map((e) => `${e.post},${e.pre}`).sort();
  assert.deepEqual(landed, ["0,1", "0,2", "0,3"]);
  for (const [i, j] of [[1, 0], [2, 0], [3, 0]]) assert.equal(W[i][j], 0.9, "no overwrite");
  for (const ev of grown) assert.ok(W[ev.post][ev.pre] >= 0);
  assert.equal(topo.MLife[0][1] !== 0 && topo.MLife[0][2] !== 0 && topo.MLife[0][3] !== 0,
    true);
});

test("D6: binary mask forces sign +1 regardless of signPolicy (§22.2)", () => {
  const { topo, dev, ctx } = mkFixture({ N: 3, cells: [[1, 0, 1]], signedMask: false });
  const cfg = { ...D6.defaults, initialExtraProbability: 1, signPolicy: "signed_uniform" };
  const evs = D6.initStructure(ctx, dev, cfg) ?? [];
  assert.equal(evs.length, 5);                             // 6 off-diagonal - 1 inherited
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    if (i !== j) assert.equal(topo.MLife[i][j], 1, `(${i},${j}) must be +1`);
  }
});

test("D6: grown edge enters the edge list after rebuild with zeroed dev state (§22.4)", () => {
  const { topo, dev, ctx, W } = mkFixture({ N: 4, cells: [[1, 0, 1], [2, 0, 1]],
    weights: [[1, 0, 0.5], [2, 0, 0.5]] });
  dev.efficacyEma.fill(7);                                 // sentinel on existing edges
  const oldEdges = topo.edges;
  const cfg = { ...D6.defaults, ongoingGrowth: true, growthEventsPerCheck: 1 };
  const evs = D6.grow(ctx, dev, cfg) ?? [];
  assert.equal(evs.length, 1);
  const gi = evs[0].post, gj = evs[0].pre;
  assert.equal(topo.birthStep[gi * 4 + gj], 30, "birth step = ctx.sampleIndex");
  assert.equal(topo.origin[gi * 4 + gj], 3, "origin grown");
  assert.ok(W[gi][gj] >= 0);
  rebuild(topo);
  remapDevState(dev, oldEdges, topo.edges, 4);
  assert.equal(topo.edges.n, 3);
  const kNew = edgeK(topo, gi, gj);
  assert.ok(kNew >= 0, "grown edge present in the rebuilt edge list");
  assert.equal(dev.efficacyEma[kNew], 0, "fresh edge starts with zero state");
  assert.equal(dev.efficacyEma[edgeK(topo, 1, 0)], 7, "existing state carried");
  assert.equal(dev.efficacyEma[edgeK(topo, 2, 0)], 7);
});

/* ── D7: critical-period schedule (spec §23, §41) ──────────────────────────── */

test("D7: piecewise schedule table is exact at the §23.3 boundaries", () => {
  const cfg = { ...D7.defaults, growthEndFraction: 0.25, structuralCloseFraction: 0.75,
    earlyCompetitionMultiplier: 0.1, matureCompetitionMultiplier: 1.0,
    earlyPruningEnabled: false, etaFloorFraction: 0.25 };
  const growth = { etaMult: 1, competitionMult: 0.1, growthAllowed: true,
    pruningAllowed: false, structuralOpen: true };
  const mature = { etaMult: 1, competitionMult: 1.0, growthAllowed: false,
    pruningAllowed: true, structuralOpen: true };
  // §23.2 closure at p >= close: no growth, no pruning, no top-K deletions
  const closed = { etaMult: 0.25, competitionMult: 1.0, growthAllowed: false,
    pruningAllowed: false, structuralOpen: false };
  const table = [
    [0, growth], [0.2, growth],
    [0.25, mature], [0.5, mature], [0.74, mature],
    [0.75, closed], [1, closed],
  ];
  for (const [p, want] of table) {
    const s = D7.scheduleFor(p, cfg);
    assert.deepEqual({ etaMult: s.etaMult, competitionMult: s.competitionMult,
      growthAllowed: s.growthAllowed, pruningAllowed: s.pruningAllowed,
      structuralOpen: s.structuralOpen }, want, `schedule at p=${p}`);
  }
});

/* ── D8: target-winner cap (spec §24.4) ────────────────────────────────────── */

// receiver 2 (inDeg 2, already within cap) and receiver 4 (inDeg 4, over cap).
// stabilityScore by edge: (2,0)=0.5 (2,1)=0.5 (4,0)=0.9 (4,1)=0.2 (4,2)=0.8 (4,3)=0.1
function d8Fixture() {
  const fx = mkFixture({ N: 5,
    cells: [[2, 0, 1], [2, 1, 1], [4, 0, 1], [4, 1, 1], [4, 2, 1], [4, 3, 1]],
    weights: [[2, 0, 0.5], [2, 1, 0.5], [4, 0, 0.5], [4, 1, 0.5], [4, 2, 0.5],
      [4, 3, 0.5]] });
  fx.dev.stabilityScore.set([0.5, 0.5, 0.9, 0.2, 0.8, 0.1]);
  return fx;      // ctx: sampleIndex 30 / steps 50 -> p ~ 0.612 >= activeAfter 0.25
}
const d8Cfg = (o = {}) => ({ ...D8.defaults, mode: "hard_top_k", k: 2,
  usePruningPatience: false, activeAfterFraction: 0.25, ...o });

test("D8: immediate mode leaves every receiver with inDeg <= K (§24.1, §24.4)", () => {
  const { topo, dev, ctx, W } = d8Fixture();
  const evs = D8.enforceCap(ctx, dev, d8Cfg()) ?? [];
  // receiver 4 top-2 by score: senders 0 (0.9) and 2 (0.8); losers 1 and 3
  assert.equal(topo.MLife[4][0], 1);
  assert.equal(topo.MLife[4][2], 1);
  assert.equal(topo.MLife[4][1], 0);
  assert.equal(topo.MLife[4][3], 0);
  assert.equal(W[4][1], 0);
  assert.equal(W[4][3], 0);
  assert.equal(topo.MLife[2][0], 1, "receiver already within cap untouched");
  assert.equal(topo.MLife[2][1], 1);
  for (let i = 0; i < 5; i++) assert.ok(inDegOf(topo.MLife, i) <= 2, `inDeg(${i}) <= K`);
  assert.equal(evs.length, 2);
  for (const ev of evs) assert.equal(ev.type, "cap_prune");
});

test("D8: patience mode marks capCandidate but deletes nothing (§24.1.3, §24.4)", () => {
  const { topo, dev, ctx, W } = d8Fixture();
  const MBefore = topo.MLife.map((r) => r.slice());
  const WBefore = snapW(W);
  D8.markCandidates(ctx, dev, d8Cfg({ usePruningPatience: true }));
  assert.equal(dev.capCandidate[4 * 5 + 1], 1);
  assert.equal(dev.capCandidate[4 * 5 + 3], 1);
  assert.equal(dev.capCandidate[4 * 5 + 0], 0);
  assert.equal(dev.capCandidate[4 * 5 + 2], 0);
  assert.equal(dev.capCandidate[2 * 5 + 0], 0);
  assert.equal(dev.capCandidate[2 * 5 + 1], 0);
  assert.deepEqual(topo.MLife, MBefore, "no deletions in patience mode");
  assert.deepEqual(snapW(W), WBefore);
});

test("D8: k = null is a no-op that touches no state (§24.4)", () => {
  const { topo, dev, ctx, W } = d8Fixture();
  const MBefore = topo.MLife.map((r) => r.slice());
  const WBefore = snapW(W);
  const evs = D8.enforceCap(ctx, dev, d8Cfg({ k: null })) ?? [];
  D8.markCandidates(ctx, dev, d8Cfg({ k: null, usePruningPatience: true }));
  assert.equal(evs.length, 0);
  assert.deepEqual(topo.MLife, MBefore);
  assert.deepEqual(snapW(W), WBefore);
  assert.ok(dev.capCandidate.every((v) => v === 0), "no cap marks");
  assert.ok(dev.lowScoreStreak.every((v) => v === 0), "no streaks");
});

test("D8: equal-score tie is broken deterministically, lower sender survives, twice", () => {
  const run = () => {
    const { topo, dev, ctx } = mkFixture({ N: 5, cells: [[4, 0, 1], [4, 1, 1]],
      weights: [[4, 0, 0.5], [4, 1, 0.5]] });
    dev.stabilityScore.set([0.7, 0.7]);                    // exact tie for the one slot
    D8.enforceCap(ctx, dev, d8Cfg({ k: 1 }));
    return [topo.MLife[4][0], topo.MLife[4][1]];
  };
  assert.deepEqual(run(), [1, 0], "lower sender index survives");
  assert.deepEqual(run(), [1, 0], "identical on a second run");
});
