/* Unit tests for the extended SampleTrace fields on runCircuit (spec §2.1).
 * Hand-built micro-circuits where every tick is computable by inspection.
 * Roles: 0,1 inputs; 2 root; 3 out. Default NONLIN=linear so nothing rectifies. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { runCircuit } from "../src/core/circuit.js";
import { setNONLIN } from "../src/core/nonlin.js";

const N = 5;
function mask() {
  return Array.from({ length: N }, () => new Array(N).fill(0));
}
function weights() {
  return Array.from({ length: N }, () => new Array(N).fill(0));
}
/* One chain: in1(0) -> out(3), and out -> root(2) so the root gets forward drive too. */
function chainCircuit() {
  const M = mask(), W = weights();
  M[3][0] = 1; W[3][0] = 1;      // out fires at t1 with x1
  M[2][3] = 1; W[2][3] = 1;      // root driven by out at t2
  return { M, W };
}

test("pre-charged inputs: firstTick 0, spikeCount 1, no second event", () => {
  setNONLIN("linear");
  const { M, W } = chainCircuit();
  const r = runCircuit(W, M, N, 2, 3, 1, false);
  assert.equal(r.firstTick[0], 0);
  assert.equal(r.firstTick[1], 0);
  assert.equal(r.cnt[0], 1);
  assert.equal(r.first[0], 2);
  assert.equal(r.first[1], 3);
  assert.equal(r.second[0], 0);
  assert.equal(r.secondTick[0], -1);
});

test("output firing: outputFired/outputTick/outputValue; silent output reported", () => {
  setNONLIN("linear");
  const { M, W } = chainCircuit();
  const r = runCircuit(W, M, N, 2, 0, 1, false);   // x2=0: only x1 drives
  assert.equal(r.outputFired, true);
  assert.equal(r.outputTick, 1);
  assert.equal(r.outputValue, 2);                  // ŷ = 1·x1
  assert.equal(r.firstTick[3], 1);

  const empty = runCircuit(weights(), mask(), N, 2, 3, 1, false); // no edges at all
  assert.equal(empty.outputFired, false);
  assert.equal(empty.outputValue, 0);
  assert.equal(empty.outputTick, -1);
  assert.equal(empty.rootInjectionAttempted, false);
});

test("root injection replaces summed input one tick after output, and is recorded", () => {
  setNONLIN("linear");
  const { M, W } = chainCircuit();
  // ŷ = 2, y = -1 -> y·ŷ = -2 < 1 -> dLdy = ŷ - y = 3, injected at t2
  const r = runCircuit(W, M, N, 2, 0, -1, false);
  assert.equal(r.rootInjectionAttempted, true);
  assert.equal(r.rootInjected, true);
  assert.equal(r.rootInjectionTick, 2);
  assert.equal(r.rootInjectionValue, 3);
  assert.equal(r.errTick, 2);
  // The root's firing at t2 is the INJECTED value, not the forward drive from out.
  assert.equal(r.first[2], 3);
  assert.equal(r.firstTick[2], 2);
});

test("zero-derivative injection: attempted but not injected (confident margin)", () => {
  setNONLIN("linear");
  const { M, W } = chainCircuit();
  // ŷ = 2, y = +1 -> y·ŷ = 2 >= 1 -> dLdy = 0: root scheduled but does not fire
  const r = runCircuit(W, M, N, 2, 0, 1, false);
  assert.equal(r.rootInjectionAttempted, true);
  assert.equal(r.rootInjected, false);
  assert.equal(r.rootInjectionTick, -1);
  assert.equal(r.rootInjectionValue, 0);
  assert.equal(r.cnt[2], 0);                       // root never fired at all
});

test("root-exhaustion: two prior firings block injection, attempted stays true", () => {
  setNONLIN("linear");
  const M = mask(), W = weights();
  // in1 -> root directly (fires t1), root -> root self-loop (fires t2), out driven late
  // via in1 -> 4 -> out so injection lands after the root is spent.
  M[2][0] = 1; W[2][0] = 1;      // root t1
  M[2][2] = 1; W[2][2] = 1;      // root t2 (self-loop)
  M[4][0] = 1; W[4][0] = 1;      // latent t1
  M[3][4] = 1; W[3][4] = 1;      // out t2 -> errT = 3
  const r = runCircuit(W, M, N, 2, 0, -1, false);
  assert.equal(r.cnt[2], 2);
  assert.equal(r.secondTick[2], 2);
  assert.equal(r.second[2], 2);                    // self-loop echoes the t1 value
  assert.equal(r.outputTick, 2);
  assert.equal(r.rootInjectionAttempted, true);    // errT=3 tick was reached
  assert.equal(r.rootInjected, false);             // but both firings were spent
  assert.equal(r.rootInjectionTick, -1);
});

test("second event: value/tick recorded, invariant second = (cnt==2 ? last : 0)", () => {
  setNONLIN("linear");
  const M = mask(), W = weights();
  M[3][0] = 1; W[3][0] = 1;      // out t1 = x1
  M[3][1] = 0;
  M[4][0] = 1; W[4][0] = 1;      // latent t1
  M[3][4] = 1; W[3][4] = 5;      // out t2 = 5·x1 (second firing)
  const r = runCircuit(W, M, N, 2, 0, 1, false);
  assert.equal(r.cnt[3], 2);
  assert.equal(r.first[3], 2);
  assert.equal(r.firstTick[3], 1);
  assert.equal(r.second[3], 10);
  assert.equal(r.secondTick[3], 2);
  assert.equal(r.last[3], 10);
  for (let i = 0; i < N; i++) {
    assert.equal(r.second[i], r.cnt[i] === 2 ? r.last[i] : 0, `invariant at neuron ${i}`);
  }
});

test("traced and untraced paths agree on all SampleTrace fields", () => {
  setNONLIN("relu");
  const M = mask(), W = weights();
  M[3][0] = 1; W[3][0] = 0.8; M[2][3] = -1; W[2][3] = 1.2;
  M[4][1] = 1; W[4][1] = 0.5; M[3][4] = 1; W[3][4] = 0.7;
  for (const [x1, x2, y] of [[2, 3, -1], [0.5, -1, 1], [-2, 1, -1]]) {
    const a = runCircuit(W, M, N, x1, x2, y, false);
    const b = runCircuit(W, M, N, x1, x2, y, true);
    for (const f of ["first", "last", "cnt", "second", "firstTick", "secondTick"]) {
      assert.deepEqual(Array.from(a[f]), Array.from(b[f]), f);
    }
    for (const f of ["yhat", "errTick", "outTick", "outputFired", "outputValue", "outputTick",
      "rootInjectionAttempted", "rootInjected", "rootInjectionValue", "rootInjectionTick"]) {
      assert.equal(a[f], b[f], f);
    }
  }
  setNONLIN("linear");
});
