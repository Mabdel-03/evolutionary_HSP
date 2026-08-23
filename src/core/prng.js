/* Random-number machinery for the simulator and the sweep.
 *
 * Two regimes, deliberately kept apart:
 *
 * 1. LEGACY: mkRng / mkGauss are verbatim copies of the page's generators. They are
 *    bit-compatibility-critical: the C6 exact-legacy arm and the deployed page's default
 *    path must consume randomness exactly as the pristine simulator does (one uniform
 *    stream r for tasks/mutation/selection, one gaussian stream g feeding initW and the
 *    training samples interleaved).
 *
 * 2. NAMED STREAMS (spec §28): every other rule/module/runner consumer draws from a
 *    counter-based stream addressed by (runSeed, streamName, ...contextInts). The stream
 *    identity is a 64-bit pair derived by independent FNV/splitmix chains, and each draw
 *    hashes (identity, counter) — so equal contexts give bit-identical sequences across
 *    arms (pairing by construction), sequences never depend on what any other stream
 *    consumed (resume by construction), and two distinct streams cannot overlap as
 *    windows on one 32-bit orbit (the failure mode of naive LCG sub-seeding).
 */

/* ── legacy generators (verbatim from index.html L780-782) ─────────────────── */
function mkRng(s){ let x=(s>>>0)||1; return function(){ x=(x*1664525+1013904223)>>>0; return x/4294967296; }; }
function mkGauss(r){ return function(){ let u=0,v=0; while(u===0)u=r(); while(v===0)v=r();
  return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v); }; }

/* ── derivation primitives ─────────────────────────────────────────────────── */
function fnv1a(str, h = 0x811c9dc5) {
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

function splitmix32(x) {
  x = (x + 0x9E3779B9) >>> 0;
  x ^= x >>> 16; x = Math.imul(x, 0x21f0aaad) >>> 0;
  x ^= x >>> 15; x = Math.imul(x, 0x735a2d97) >>> 0;
  x ^= x >>> 15;
  return x >>> 0;
}

/* pcg_hash: strong 32->32 avalanche (PCG-RXS-M-XS output permutation). */
function pcgHash(x) {
  x = (Math.imul(x, 747796405) + 2891336453) >>> 0;
  const w = Math.imul((x >>> ((x >>> 28) + 4)) ^ x, 277803737) >>> 0;
  return ((w >>> 22) ^ w) >>> 0;
}

/* 64-bit stream identity from (runSeed, name, ...contextInts): two independent chains. */
function deriveSeed64(runSeed, name, ctx = []) {
  let lo = splitmix32((runSeed >>> 0) ^ fnv1a(name));
  let hi = splitmix32((runSeed >>> 0) ^ fnv1a(name, 0x9747b28c));
  for (const c of ctx) {
    lo = splitmix32(lo ^ (c >>> 0));
    hi = splitmix32(hi ^ pcgHash(c >>> 0));
  }
  return { hi: hi >>> 0, lo: lo >>> 0 };
}

/* Counter-based uniform stream over a 64-bit identity: draw n hashes (hi, lo, n). */
function counterStream({ hi, lo }) {
  let n = 0;
  return function () {
    n = (n + 1) >>> 0;
    let x = pcgHash(n ^ lo);
    x = pcgHash(x ^ hi);
    // map to [0,1); n is never reused for a given (hi,lo), draws are independent hashes
    return x / 4294967296;
  };
}

/* ── named-stream bundle ───────────────────────────────────────────────────── */
/**
 * mkStreams(runSeed) -> named-stream accessor.
 *
 *   const S = mkStreams(seed);
 *   const u = S.uniform("samples", taskIdx, seedIdx);  // cached per (name, ...ctx)
 *   const g = S.gauss("weights", maskIdx, seedIdx);    // Box-Muller over the same stream
 *   S.counts()                    -> { "samples/3,0": 12, ... } draw counts (forensics)
 *   S.restricted(["rule"])        -> view whose accessors throw on undeclared names
 *
 * A stream is instantiated lazily on first access; an unused stream costs nothing and
 * cannot advance. Gaussians burn two uniforms of the same underlying stream (Box-Muller,
 * same structure as the legacy mkGauss, but on the counter-based source).
 */
function mkStreams(runSeed) {
  const cache = new Map(); // key -> {u: fn, draws: number}
  function entry(name, ctx) {
    const key = name + "/" + ctx.join(",");
    let e = cache.get(key);
    if (!e) {
      const raw = counterStream(deriveSeed64(runSeed, name, ctx));
      e = { draws: 0, raw };
      e.u = function () { e.draws++; return e.raw(); };
      cache.set(key, e);
    }
    return e;
  }
  function uniform(name, ...ctx) { return entry(name, ctx).u; }
  function gauss(name, ...ctx) {
    const u = entry(name, ctx).u;
    return function () {
      let a = 0, b = 0;
      while (a === 0) a = u();
      while (b === 0) b = u();
      return Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * b);
    };
  }
  function counts() {
    const out = {};
    for (const [k, e] of cache) out[k] = e.draws;
    return out;
  }
  function restricted(allowed) {
    const ok = new Set(allowed);
    const guard = (name) => {
      if (!ok.has(name)) {
        throw new Error(`undeclared stream access: "${name}" (declared: ${[...ok].join(", ") || "none"})`);
      }
    };
    return {
      uniform(name, ...ctx) { guard(name); return uniform(name, ...ctx); },
      gauss(name, ...ctx) { guard(name); return gauss(name, ...ctx); },
    };
  }
  return { seed: runSeed >>> 0, uniform, gauss, counts, restricted };
}

/* ── legacy stream bundles (bit-compatible with the page) ──────────────────── */
/** The page's per-run derivation (makeRun, index.html L2187-2196). */
function legacyRunStreams(seed) {
  return { r: mkRng(seed), g: mkGauss(mkRng(seed * 7919 + 13)) };
}
/** The page's fixed-mask probe derivation (probeMask L2707 / knockout L1511). */
function legacyProbeStreams(seed) {
  return { r: mkRng(seed), g: mkGauss(mkRng(seed * 31 + 7)) };
}
/** The page's paired-sweep derivation (runPairedSweep L2755-2757), s = seed index. */
function legacyPairedStreams(s) {
  return { r: mkRng(1000 + s * 77 + 1), g: mkGauss(mkRng(500 + s * 131 + 1)) };
}

export { mkRng, mkGauss, fnv1a, splitmix32, pcgHash, deriveSeed64, counterStream, mkStreams, legacyRunStreams, legacyProbeStreams, legacyPairedStreams };
