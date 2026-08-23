import { test } from "node:test";
import assert from "node:assert/strict";
import {
  mkRng, mkGauss, fnv1a, splitmix32, pcgHash, deriveSeed64, counterStream,
  mkStreams, legacyRunStreams, legacyProbeStreams, legacyPairedStreams,
} from "../src/core/prng.js";
import { loadLegacy } from "./helpers/legacy.js";

test("legacy mkRng/mkGauss are bit-identical to the pristine page's generators", () => {
  const L = loadLegacy();
  for (const seed of [0, 1, 12345, 0xffffffff]) {
    const a = mkRng(seed), b = L.mkRng(seed);
    for (let i = 0; i < 1000; i++) assert.equal(a(), b());
    const ga = mkGauss(mkRng(seed * 7919 + 13)), gb = L.mkGauss(L.mkRng(seed * 7919 + 13));
    for (let i = 0; i < 1000; i++) assert.equal(ga(), gb());
  }
});

test("legacy stream bundles reproduce the page's derivations", () => {
  const seed = 4242;
  {
    const { r, g } = legacyRunStreams(seed);
    const r2 = mkRng(seed), g2 = mkGauss(mkRng(seed * 7919 + 13));
    for (let i = 0; i < 100; i++) { assert.equal(r(), r2()); assert.equal(g(), g2()); }
  }
  {
    const { r, g } = legacyProbeStreams(seed);
    const r2 = mkRng(seed), g2 = mkGauss(mkRng(seed * 31 + 7));
    for (let i = 0; i < 100; i++) { assert.equal(r(), r2()); assert.equal(g(), g2()); }
  }
  {
    const s = 7;
    const { r, g } = legacyPairedStreams(s);
    const r2 = mkRng(1000 + s * 77 + 1), g2 = mkGauss(mkRng(500 + s * 131 + 1));
    for (let i = 0; i < 100; i++) { assert.equal(r(), r2()); assert.equal(g(), g2()); }
  }
});

test("deriveSeed64 is deterministic and context-sensitive", () => {
  const a = deriveSeed64(1, "samples", [3, 0]);
  const b = deriveSeed64(1, "samples", [3, 0]);
  assert.deepEqual(a, b);
  assert.notDeepEqual(a, deriveSeed64(1, "samples", [3, 1]));
  assert.notDeepEqual(a, deriveSeed64(1, "heldout", [3, 0]));
  assert.notDeepEqual(a, deriveSeed64(2, "samples", [3, 0]));
});

test("counter streams: deterministic, independent of other streams' consumption", () => {
  const s1 = mkStreams(99), s2 = mkStreams(99);
  // consume a decoy stream heavily on s1 only
  const decoy = s1.uniform("mutation", 5);
  for (let i = 0; i < 1000; i++) decoy();
  const a = s1.uniform("samples", 2, 4), b = s2.uniform("samples", 2, 4);
  for (let i = 0; i < 500; i++) assert.equal(a(), b());
  const ga = s1.gauss("weights", 1), gb = s2.gauss("weights", 1);
  for (let i = 0; i < 500; i++) assert.equal(ga(), gb());
});

test("named streams differ from one another", () => {
  const S = mkStreams(5);
  const a = S.uniform("task", 0), b = S.uniform("mask", 0), c = S.uniform("task", 1);
  const seqA = [], seqB = [], seqC = [];
  for (let i = 0; i < 20; i++) { seqA.push(a()); seqB.push(b()); seqC.push(c()); }
  assert.notDeepEqual(seqA, seqB);
  assert.notDeepEqual(seqA, seqC);
});

test("draw counting", () => {
  const S = mkStreams(11);
  const u = S.uniform("rule", 1, 2);
  for (let i = 0; i < 7; i++) u();
  const g = S.gauss("weights", 0);
  g(); // burns >= 2 uniforms (Box-Muller rejects exact zeros)
  const c = S.counts();
  assert.equal(c["rule/1,2"], 7);
  assert.ok(c["weights/0"] >= 2);
});

test("restricted view throws on undeclared stream access", () => {
  const S = mkStreams(3);
  const view = S.restricted(["rule", "takeover"]);
  assert.doesNotThrow(() => view.uniform("rule", 0)());
  assert.throws(() => view.uniform("samples", 0), /undeclared stream access/);
  assert.throws(() => view.gauss("weights", 0), /undeclared stream access/);
});

test("statistical sanity: uniform mean/var, gaussian mean/var, bit balance", () => {
  const S = mkStreams(2026);
  const u = S.uniform("stat", 0);
  const n = 200000;
  let sum = 0, sq = 0;
  const bitCounts = new Array(32).fill(0);
  const raw = counterStream(deriveSeed64(2026, "stat-bits", []));
  for (let i = 0; i < n; i++) {
    const v = u();
    assert.ok(v >= 0 && v < 1);
    sum += v; sq += v * v;
    const w = Math.floor(raw() * 4294967296) >>> 0;
    for (let b = 0; b < 32; b++) if ((w >>> b) & 1) bitCounts[b]++;
  }
  const mean = sum / n, variance = sq / n - mean * mean;
  assert.ok(Math.abs(mean - 0.5) < 0.005, `uniform mean ${mean}`);
  assert.ok(Math.abs(variance - 1 / 12) < 0.005, `uniform var ${variance}`);
  for (let b = 0; b < 32; b++) {
    const frac = bitCounts[b] / n;
    assert.ok(Math.abs(frac - 0.5) < 0.01, `bit ${b} balance ${frac}`);
  }
  const g = S.gauss("stat-g", 0);
  let gs = 0, gsq = 0;
  for (let i = 0; i < n; i++) { const v = g(); gs += v; gsq += v * v; }
  const gm = gs / n, gv = gsq / n - gm * gm;
  assert.ok(Math.abs(gm) < 0.01, `gauss mean ${gm}`);
  assert.ok(Math.abs(gv - 1) < 0.02, `gauss var ${gv}`);
});

test("consecutive-context streams do not correlate (window-overlap regression)", () => {
  // Naive LCG sub-seeding makes stream(seed) and stream(seed+1) overlapping windows of
  // one orbit; counter-based hashing must not. Correlate first 10k draws of adjacent ctx.
  const S = mkStreams(77);
  const a = S.uniform("adj", 1000), b = S.uniform("adj", 1001);
  const n = 10000;
  let dot = 0, sa = 0, sb = 0, qa = 0, qb = 0;
  const av = [], bv = [];
  for (let i = 0; i < n; i++) { av.push(a()); bv.push(b()); }
  // also test lagged identity (window overlap would show as exact match at some lag)
  for (let lag = 0; lag < 50; lag++) {
    let matches = 0;
    for (let i = 0; i + lag < n; i++) if (av[i + lag] === bv[i]) matches++;
    assert.ok(matches < 3, `suspicious exact matches at lag ${lag}: ${matches}`);
  }
  for (let i = 0; i < n; i++) { dot += av[i] * bv[i]; sa += av[i]; sb += bv[i]; qa += av[i] ** 2; qb += bv[i] ** 2; }
  const cov = dot / n - (sa / n) * (sb / n);
  const corr = cov / Math.sqrt((qa / n - (sa / n) ** 2) * (qb / n - (sb / n) ** 2));
  assert.ok(Math.abs(corr) < 0.03, `adjacent-context correlation ${corr}`);
});
