/* Dale's law for the sweep harness (spec §59).
 *
 * Dale's law says a neuron is excitatory or inhibitory and EVERY synapse it sends carries
 * that type. The sender is the COLUMN index here (circuit.js sums eM[k]*W[i][j]*h[j] with
 * j presynaptic), so structural Dale is "every column of M is sign-uniform". The other
 * half of the law is plastic: no live synapse's effective coefficient M_ij*W_ij may change
 * sign within a lifetime, which the pipeline's W>=0 floor already guarantees and the
 * verbatim legacy train() deliberately does not.
 *
 * Nothing here edits src/core. That directory is verbatim line-range code motion from
 * index.html (tools/extract-core.mjs) and the replay gate certifies it by diff, so the
 * certified signsFor/daleProject/daleSignsFrom are CONSUMED, never modified.
 */

/* Effective Dale config for one arm, or null when Dale is off.
 *
 * The flag lives on the ARM, defaulting to the simulation block, because
 * analysis/aggregate.mjs pairs Mode II runs at (evo_seed, family) WITHIN one summary and
 * has no cross-run pairing at all. A per-arm flag is therefore what lets the four cells of
 * the genome-Dale x signed-W factorial sit in one manifest and be paired natively. It also
 * buys a provenance check: an arm object written byte-identical to the published
 * manifest's hashes to the same configHash (jobs.mjs hashes {arm, simulation, evo,
 * generations}), so its rows must come back bit-identical to the published run's. */
export function daleCfgFor(arm, sim) {
  const a = arm && arm.dale;
  const on = a ? a.enabled !== false : !!(sim && sim.dales_law);
  if (!on) return null;
  return {
    excFrac: a?.excitatory_fraction ?? sim?.dale_excitatory_fraction ?? 0.5,
    init: a?.init ?? sim?.dale_init ?? "random",
  };
}

/* Per-neuron types with a tunable excitatory fraction.
 *
 * At excFrac = 0.5 this reproduces src/core/evolution.js signsFor DRAW FOR DRAW — same
 * count, same comparison, same polarity (signsFor is `r() < 0.5 ? -1 : 1`) — so the
 * default arm runs replay-certified behavior without signsFor being touched. The
 * equivalence is pinned by tests/dale.test.js. */
export function daleSignVector(N, r, excFrac = 0.5) {
  const pInh = 1 - excFrac, S = new Array(N);
  for (let i = 0; i < N; i++) S[i] = r() < pInh ? -1 : 1;
  return S;
}

/* Structural-Dale check. Returns the per-column sign actually observed (0 for a column
 * with no live edge) and the number of live cells that disagree with their column. */
export function columnsUniform(M) {
  const N = M.length, signs = new Array(N).fill(0);
  let violations = 0;
  for (let j = 0; j < N; j++) {
    let s = 0;
    for (let i = 0; i < N; i++) {
      const v = M[i][j];
      if (v === 0) continue;
      const sv = v > 0 ? 1 : -1;
      if (s === 0) s = sv; else if (sv !== s) violations++;
    }
    signs[j] = s;
  }
  return { ok: violations === 0, signs, violations };
}

/* Throw on the first live cell that disagrees with its sender's recorded type. O(N^2), so
 * roughly 1280 comparisons per Mode II generation against ~3M circuit evaluations — under
 * 1%. A throw becomes a `failed` ledger entry, one retry, then `abandoned`: loud, never
 * a silently free-sign arm wearing a Dale label. */
export function assertDale(M, S, where) {
  const N = M.length;
  if (!S || S.length !== N) throw new Error(`dale[${where}]: missing type vector`);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    if (M[i][j] !== 0 && M[i][j] !== S[j]) {
      throw new Error(`dale[${where}]: M[${i}][${j}]=${M[i][j]} contradicts S[${j}]=${S[j]}`);
    }
  }
}

/* Fraction of LIVE synapses whose sender is excitatory — the observable E/I balance of a
 * genome, defined on edges rather than neurons so it is comparable across densities. */
export function excitatoryFraction(M) {
  let live = 0, exc = 0;
  for (const row of M) for (const v of row) { if (v === 0) continue; live++; if (v > 0) exc++; }
  return live ? exc / live : null;
}
