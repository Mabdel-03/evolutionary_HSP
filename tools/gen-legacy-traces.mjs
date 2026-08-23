/* Generates tests/fixtures/legacy-traces.v1.json — the bit-exact replay corpus.
 *
 * Every case reproduces the live page's stream discipline exactly:
 *   r = mkRng(seed); g = mkGauss(mkRng(seed*7919+13));
 *   mask <- seedPop(..., r)[0]; [Dale: S=signsFor(N,r); daleProject(M,S)]
 *   task <- mkTask(r); then train: W=initW(M,N,g) and sample draws interleaved on g.
 *
 * Per-sample data comes from stepping the legacy trainStep (upstream stepcheck.js
 * holds train and trainStep to bit-for-bit equality); this generator re-asserts that
 * equality here: a full legacy train() run under an identical stream must end with a
 * W bit-identical to the stepped loop, or generation aborts.
 *
 * Stored per case: per-sample yhat, an FNV-1a hash chain over W's Float64 byte image
 * (localizes the first divergent sample on replay), full-precision final W, and the
 * held-out fitness computed by continuing the same g (covers the fitness path).
 * A traced subset stores per-sample first/last/cnt/errTick/outTick; a generations
 * subset stores three sequential generationProt outputs (champion loss + mask hashes).
 */
import { writeFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { loadLegacy, PRISTINE_TAG, PRISTINE_MD5 } from "../tests/helpers/legacy.js";

const REPO = join(dirname(fileURLToPath(import.meta.url)), "..");
const OUT = join(REPO, "tests", "fixtures", "legacy-traces.v1.json");

/* FNV-1a over arbitrary bytes, 32-bit */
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

function genCase(spec, traced) {
  const L = loadLegacy(); // fresh realm per case: independent globals + scratch
  L.setNONLIN(spec.nl);
  L.setTASK_KIND(spec.task);

  const { N, seed, steps, eta, gam, clip, signed, dale, initD } = spec;
  const r = L.mkRng(seed);
  const g = L.mkGauss(L.mkRng(seed * 7919 + 13));

  const M = L.seedPop(N, 1, initD, signed, r)[0];
  let S = null;
  if (dale) { S = L.signsFor(N, r); L.daleProject(M, S); }
  const task = L.mkTask(r);

  // Stepped pass: capture per-sample data with the exact train() stream discipline.
  const W = L.initW(M, N, g);
  const w0Hash = hashW(W);
  const yhats = [];
  const chain = [];
  const traceRows = traced ? [] : null;
  let h = 0x811c9dc5;
  for (let s = 0; s < steps; s++) {
    const x1 = g(), x2 = g(), y = L.labelOf(task, x1, x2);
    const st = L.trainStep(W, M, N, eta, gam, clip, x1, x2, y, !!traced);
    yhats.push(st.yhat);
    h = hashW(W, h);
    chain.push(h);
    if (traced) {
      traceRows.push({
        x1, x2, y, yhat: st.r.yhat,
        first: Array.from(st.r.first), last: Array.from(st.r.last),
        cnt: Array.from(st.r.cnt), errTick: st.r.errTick, outTick: st.r.outTick,
      });
    }
  }
  const fitErr = L.fitness(W, M, N, 48, task, g); // continues the same g, like the live path

  // Reference pass: real train() under an identical fresh stream. Must agree bit-exactly.
  {
    const L2 = loadLegacy();
    L2.setNONLIN(spec.nl);
    L2.setTASK_KIND(spec.task);
    const r2 = L2.mkRng(seed);
    const g2 = L2.mkGauss(L2.mkRng(seed * 7919 + 13));
    const M2 = L2.seedPop(N, 1, initD, signed, r2)[0];
    let S2 = null;
    if (dale) { S2 = L2.signsFor(N, r2); L2.daleProject(M2, S2); }
    const task2 = L2.mkTask(r2);
    const res = L2.train(M2, N, steps, eta, gam, clip, task2, g2);
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      if (res.W[i][j] !== W[i][j]) {
        throw new Error(`stepcheck FAILED at case ${JSON.stringify(spec)} W[${i}][${j}]: ` +
          `train=${res.W[i][j]} stepped=${W[i][j]}`);
      }
    }
    const fit2 = L2.fitness(res.W, M2, N, 48, task2, g2);
    if (fit2 !== fitErr) throw new Error(`fitness mismatch at ${JSON.stringify(spec)}`);
  }

  const row = { spec, M, S, task, w0Hash, yhats, chain, W, fitErr };
  if (traced) row.traceRows = traceRows;
  return row;
}

function genGenerationCase(spec) {
  const L = loadLegacy();
  L.setNONLIN(spec.nl);
  L.setTASK_KIND(spec.task);
  const cfg = { N: spec.N, pop: 12, initD: spec.initD, restarts: 3, steps: 25,
    opRate: 0.7, eta: 0.05, gam: 0.01, clip: 5, alpha: spec.alpha, signed: spec.signed,
    neurons: spec.neurons, maxN: 14, dale: spec.dale };
  const r = L.mkRng(spec.seed), g = L.mkGauss(L.mkRng(spec.seed * 7919 + 13));
  let mem = L.seedPop(cfg.N, cfg.pop, cfg.initD, cfg.signed, r).map(M => {
    const S = cfg.dale ? L.signsFor(M.length, r) : null;
    if (S) L.daleProject(M, S);
    return { M, A: L.agesFor(cfg.N), An: L.nAgesFor(cfg.N), S };
  });
  const gens = [];
  for (let gen = 0; gen < 3; gen++) {
    const res = L.generationProt(mem, cfg, r, g);
    mem = res.next;
    gens.push({
      loss: res.rec.loss, dens: res.rec.dens, align: res.rec.align,
      maskHashes: res.next.map(m => hashMask(m.M, m.S)),
    });
  }
  return { spec, cfg: { pop: cfg.pop, restarts: cfg.restarts, steps: cfg.steps, opRate: cfg.opRate,
    eta: cfg.eta, gam: cfg.gam, clip: cfg.clip }, gens };
}

// ---- The grid ----
const cases = [];
const armVariants = [
  { signed: false, dale: false },
  { signed: true, dale: false },
  { signed: true, dale: true },
];
let tracedBudget = 10;
for (const N of [4, 8, 16])
  for (const arm of armVariants)
    for (const nl of ["linear", "relu"])
      for (const task of ["wedge", "nwedge", "teacher"])
        for (const steps of [5, 50])
          for (const hp of [{ eta: 0.05, gam: 0.01, clip: 5 }, { eta: 0.2, gam: 0.05, clip: 1 }])
            for (let k = 0; k < 5; k++) {
              const seed = cases.length * 1009 + k * 101 + 7;
              const initD = [0.3, 0.5, 0.8][cases.length % 3];
              // trace the first few N=4/N=8 default-hp cases
              const traced = tracedBudget > 0 && N <= 8 && steps === 50 &&
                hp.clip === 5 && nl === "relu" && task === "wedge" && (tracedBudget--, true);
              cases.push(genCase({ N, seed, steps, ...hp, ...arm, nl, task, initD }, traced));
            }

const genCases = [];
let gseed = 424241;
for (const spec of [
  { N: 8, signed: true, dale: false, nl: "relu", task: "wedge", initD: 0.5, alpha: 0, neurons: false },
  { N: 8, signed: false, dale: false, nl: "linear", task: "half", initD: 0.3, alpha: 1, neurons: false },
  { N: 8, signed: true, dale: true, nl: "relu", task: "nwedge", initD: 0.5, alpha: 2, neurons: false },
  { N: 6, signed: true, dale: false, nl: "relu", task: "teacher", initD: 0.5, alpha: 0, neurons: true },
]) genCases.push(genGenerationCase({ ...spec, seed: (gseed += 77) }));

const fixture = {
  version: 1,
  pristine: { tag: PRISTINE_TAG, md5: PRISTINE_MD5 },
  generatedBy: "tools/gen-legacy-traces.mjs",
  node: process.version,
  caseCount: cases.length,
  tracedCount: cases.filter(c => c.traceRows).length,
  cases,
  generationCases: genCases,
};

mkdirSync(join(REPO, "tests", "fixtures"), { recursive: true });
writeFileSync(OUT, JSON.stringify(fixture));
console.log(`wrote ${OUT}`);
console.log(`cases: ${cases.length} (traced: ${fixture.tracedCount}), generation cases: ${genCases.length}`);
