/* The bit-exact legacy replay gate (spec §11.2, invariant 5, integration 42.1).
 *
 * Fixture: tests/fixtures/legacy-traces.v1.json, generated from the pristine
 * `upstream-v3` tag by tools/gen-legacy-traces.mjs. Every case reproduces the live
 * page's stream discipline; per-sample FNV hash chains localize the first divergent
 * sample on any failure.
 *
 * Subtests:
 *  1. fixture self-check — re-derives cases live from the vm-loaded pristine core and
 *     deep-compares against the stored fixture (guards fixture rot / regeneration drift).
 *  2. replay gate — runs the extracted engine (src/core/legacy.js) over every fixture
 *     case with zero tolerance. Auto-skips until Phase 1 lands the extraction.
 *  3. generation replay — full generationProt evolution generations, champion losses and
 *     mask hashes bit-exact. Auto-skips like (2).
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { loadLegacy } from "./helpers/legacy.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const fixture = JSON.parse(readFileSync(join(HERE, "fixtures", "legacy-traces.v1.json"), "utf8"));

function fnv1aBytes(bytes, h = 0x811c9dc5) {
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}
function hashW(W, prev) {
  const N = W.length;
  const flat = new Float64Array(N * N);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) flat[i * N + j] = W[i][j];
  return fnv1aBytes(new Uint8Array(flat.buffer), prev ?? 0x811c9dc5);
}
function hashMask(M, S) {
  const N = M.length;
  const flat = new Int8Array(N * N + (S ? N : 0));
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) flat[i * N + j] = M[i][j];
  if (S) for (let i = 0; i < N; i++) flat[N * N + i] = S[i];
  return fnv1aBytes(new Uint8Array(flat.buffer, flat.byteOffset, flat.byteLength));
}

/* Rebuild one fixture case's inputs (mask, S, task, streams) with a given engine whose
 * API matches the legacy core, following the exact live-path stream discipline. */
function rebuildInputs(E, spec) {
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
function replayCase(E, row, label) {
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

/* Step one case sample-by-sample (trainStep), checking yhat + hash chain per sample.
 * Only used in the self-check: the extracted engine deliberately drops trainStep. */
function stepCase(E, row, label) {
  const { spec } = row;
  const { M, S, task, g } = rebuildInputs(E, spec);
  const W = E.initW(M, spec.N, g);
  assert.equal(hashW(W), row.w0Hash, `${label}: W0 hash`);
  let h = 0x811c9dc5;
  for (let s = 0; s < spec.steps; s++) {
    const x1 = g(), x2 = g(), y = E.labelOf(task, x1, x2);
    const st = E.trainStep(W, M, spec.N, spec.eta, spec.gam, spec.clip, x1, x2, y, false);
    assert.equal(st.yhat, row.yhats[s], `${label}: yhat at sample ${s}`);
    h = hashW(W, h);
    assert.equal(h, row.chain[s], `${label}: W hash chain diverges first at sample ${s}`);
  }
}

test("fixture self-check: pristine core re-derives stored cases bit-exactly", () => {
  assert.equal(fixture.version, 1);
  assert.equal(fixture.cases.length, fixture.caseCount);
  // Spread 20 cases across the corpus + all traced cases.
  const stride = Math.max(1, Math.floor(fixture.cases.length / 20));
  const picks = [];
  for (let i = 0; i < fixture.cases.length; i += stride) picks.push(fixture.cases[i]);
  for (const row of fixture.cases) if (row.traceRows && !picks.includes(row)) picks.push(row);
  for (const row of picks) {
    const E = loadLegacy();
    stepCase(E, row, `selfcheck ${JSON.stringify(row.spec)}`);
    const E2 = loadLegacy();
    replayCase(E2, row, `selfcheck-train ${JSON.stringify(row.spec)}`);
  }
});

test("traced cases: stored circuit traces match live pristine traces", () => {
  for (const row of fixture.cases) {
    if (!row.traceRows) continue;
    const E = loadLegacy();
    const { spec } = row;
    const { M, task, g } = rebuildInputs(E, spec);
    const W = E.initW(M, spec.N, g);
    for (let s = 0; s < spec.steps; s++) {
      const x1 = g(), x2 = g(), y = E.labelOf(task, x1, x2);
      const st = E.trainStep(W, M, spec.N, spec.eta, spec.gam, spec.clip, x1, x2, y, true);
      const t = row.traceRows[s];
      assert.equal(st.r.yhat, t.yhat);
      assert.deepEqual(Array.from(st.r.first), t.first);
      assert.deepEqual(Array.from(st.r.last), t.last);
      assert.deepEqual(Array.from(st.r.cnt), t.cnt);
      assert.equal(st.r.errTick, t.errTick);
      assert.equal(st.r.outTick, t.outTick);
    }
  }
});

/* ── the real gate: extracted engine vs fixtures (activates when src/core lands) ──
 * tests/helpers/extracted.js (Phase 1) assembles src/core/* modules into an object with
 * the same API surface as the vm oracle; makeEngine() returns it. */
let makeEngine = null;
try {
  ({ makeEngine } = await import("./helpers/extracted.js"));
} catch {
  /* Phase 1 not landed yet */
}

test("replay gate: extracted src/core reproduces all fixture lifetimes bit-exactly", (t) => {
  if (!makeEngine) return t.skip("src/core not extracted yet (Phase 1)");
  for (const row of fixture.cases) {
    replayCase(makeEngine(), row, `replay ${JSON.stringify(row.spec)}`);
  }
});

test("replay gate: full evolution generations bit-exact", (t) => {
  if (!makeEngine) return t.skip("src/core not extracted yet (Phase 1)");
  for (const gc of fixture.generationCases) {
    const E = makeEngine();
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
      assert.deepEqual(res.next.map(m => hashMask(m.M, m.S)), gc.gens[gen].maskHashes,
        `gen ${gen} population mask hashes`);
    }
  }
});
