/* Shared replay verification logic: rebuild a fixture case's inputs with any engine that
 * exposes the legacy API surface, run it, and compare bit-exactly against the stored row.
 * Used by legacyReplay.test.js (vm oracle + extracted src/core) and buildSmoke.test.js
 * (the inlined dist core). */
import assert from "node:assert/strict";

export function fnv1aBytes(bytes, h = 0x811c9dc5) {
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}
export function hashW(W, prev) {
  const N = W.length;
  const flat = new Float64Array(N * N);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) flat[i * N + j] = W[i][j];
  return fnv1aBytes(new Uint8Array(flat.buffer), prev ?? 0x811c9dc5);
}
export function hashMask(M, S) {
  const N = M.length;
  const flat = new Int8Array(N * N + (S ? N : 0));
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) flat[i * N + j] = M[i][j];
  if (S) for (let i = 0; i < N; i++) flat[N * N + i] = S[i];
  return fnv1aBytes(new Uint8Array(flat.buffer, flat.byteOffset, flat.byteLength));
}

/* Rebuild one fixture case's inputs (mask, S, task, streams) following the exact
 * live-path stream discipline. */
export function rebuildInputs(E, spec) {
  E.setNONLIN(spec.nl);
  E.setTASK_KIND(spec.task);
  const r = E.mkRng(spec.seed);
  const g = E.mkGauss(E.mkRng(spec.seed * 7919 + 13));
  const M = E.seedPop(spec.N, 1, spec.initD, spec.signed, r)[0];
  let S = null;
  if (spec.dale) { S = E.signsFor(spec.N, r); E.daleProject(M, S); }
  const task = E.mkTask(r);
  return { M, S, task, g };
}

/* Run one case's lifetime with an engine's train(), verifying against the fixture row. */
export function replayCase(E, row, label) {
  const { spec } = row;
  const { M, S, task, g } = rebuildInputs(E, spec);
  // structuredClone: engine objects may come from a vm realm whose Array.prototype
  // differs from the host's, which fails deepStrictEqual's prototype check.
  assert.deepEqual(structuredClone(M), row.M, `${label}: mask mismatch`);
  assert.deepEqual(structuredClone(S), row.S, `${label}: dale signs mismatch`);
  const res = E.train(M, spec.N, spec.steps, spec.eta, spec.gam, spec.clip, task, g);
  for (let i = 0; i < spec.N; i++) for (let j = 0; j < spec.N; j++) {
    if (res.W[i][j] !== row.W[i][j]) {
      assert.fail(`${label}: final W[${i}][${j}] ${res.W[i][j]} !== ${row.W[i][j]}`);
    }
  }
  const fit = E.fitness(res.W, M, spec.N, 48, task, g);
  assert.equal(fit, row.fitErr, `${label}: fitness mismatch`);
}

/* Replay one stored evolution-generation fixture case against an engine. */
export function replayGenerationCase(E, gc) {
  E.setNONLIN(gc.spec.nl);
  E.setTASK_KIND(gc.spec.task);
  const cfg = { N: gc.spec.N, pop: gc.cfg.pop, initD: gc.spec.initD, restarts: gc.cfg.restarts,
    steps: gc.cfg.steps, opRate: gc.cfg.opRate, eta: gc.cfg.eta, gam: gc.cfg.gam,
    clip: gc.cfg.clip, alpha: gc.spec.alpha, signed: gc.spec.signed,
    neurons: gc.spec.neurons, maxN: 14, dale: gc.spec.dale };
  const r = E.mkRng(gc.spec.seed), g = E.mkGauss(E.mkRng(gc.spec.seed * 7919 + 13));
  let mem = E.seedPop(cfg.N, cfg.pop, cfg.initD, cfg.signed, r).map(M => {
    const S = cfg.dale ? E.signsFor(M.length, r) : null;
    if (S) E.daleProject(M, S);
    return { M, A: E.agesFor(cfg.N), An: E.nAgesFor(cfg.N), S };
  });
  for (let gen = 0; gen < gc.gens.length; gen++) {
    const res = E.generationProt(mem, cfg, r, g);
    mem = res.next;
    assert.equal(res.rec.loss, gc.gens[gen].loss, `gen ${gen} champion loss`);
    assert.equal(res.rec.dens, gc.gens[gen].dens, `gen ${gen} density`);
    // Array.from: res.next may be a vm-realm array; .map would return a vm-realm array,
    // which fails deepStrictEqual's prototype check against the host fixture array.
    assert.deepEqual(Array.from(res.next, m => hashMask(m.M, m.S)), gc.gens[gen].maskHashes,
      `gen ${gen} population mask hashes`);
  }
}
