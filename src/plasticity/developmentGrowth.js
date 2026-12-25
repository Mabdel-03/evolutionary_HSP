/* Developmental growth/schedule modules D6 and D7 (spec §22, §23).
 *
 * D6 exuberant_growth: initial overconnectivity before weight init (§22.1-22.2) and
 * optional activity-biased ongoing growth during the growth window (§22.3-22.4).
 * The candidate-score EMAs (dev.growthScoreCo/growthScoreLate) are maintained by
 * devState.observeShared — this module only consumes them.
 *
 * D7 critical_period: not a delta producer; exposes scheduleFor(p, cfg) implementing the
 * piecewise primary schedule (§23.3 table). The caller computes lifetime progress
 * p = sampleIndex / max(1, steps-1) (§23.1) and threads the result through ctx.schedule.
 *
 * Determinism (§28): all randomness comes from ctx.streams.growth / growthGauss; every
 * scan runs in ascending (i,j) order and CDF ties resolve to the lowest index.
 */
import { growEdge } from "../core/topology.js";

/* Sign per §22.2 policy. A binary sim (ctx.signedMask falsy) forces +1 regardless.
 * `match_presynaptic_dale` (spec §22.2, required under Dale's law, §59.5): a grown
 * synapse inherits its SENDER's type, so growth can never break column uniformity. It
 * draws no randomness, unlike signed_uniform. */
function drawSign(ctx, cfg, j) {
  if (!ctx.signedMask || cfg.signPolicy === "excitatory_only") return 1;
  if (cfg.signPolicy === "signed_uniform") return ctx.streams.growth() < 0.5 ? 1 : -1;
  if (cfg.signPolicy === "match_presynaptic_dale") {
    if (!ctx.daleSigns) {
      throw new Error("exuberant_growth: match_presynaptic_dale requires dales_law");
    }
    return ctx.daleSigns[j];
  }
  throw new Error(`exuberant_growth: unsupported signPolicy "${cfg.signPolicy}"`);
}

/* Half-normal birth magnitude (§22.5 birth_weight_distribution, type half_normal). */
const birthWeight = (ctx, cfg) => cfg.birthWeightScale * Math.abs(ctx.streams.growthGauss());

/* ── D6: exuberant connectivity and activity-biased growth (spec §22). ── */
const D6 = {
  id: "exuberant_growth",
  defaults: { initialExtraProbability: 0.3, ongoingGrowth: false, growthEventsPerCheck: 1,
    coactivityWeight: 1.0, lateSupportWeight: 1.0, explorationFloor: 0.01,
    samplingTemperature: 0.5, signPolicy: "signed_uniform", birthWeightScale: 0.1,
    candidateEmaRate: 0.05 },
  needs: ["growthScoreCo", "growthScoreLate"],
  streams: ["growth"],

  /* §22.1 initial exuberance — runs BEFORE weight init. Exactly one accept draw per
   * absent candidate in ascending (i,j); accepted edges then draw sign and magnitude
   * (origin 2 = exuberant, birth step 0). */
  initStructure(ctx, dev, cfg) {
    const { topo, W, N } = ctx, events = [];
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      if (i === j || topo.MLife[i][j] !== 0) continue;
      const u = ctx.streams.growth();
      if (u >= cfg.initialExtraProbability) continue;
      const sign = drawSign(ctx, cfg, j);
      events.push(growEdge(topo, i, j, sign, birthWeight(ctx, cfg), W, ctx.resetEdge,
        { origin: 2, step: 0 }));
    }
    return events;
  },

  /* §22.3-22.4 ongoing growth (structural phase 5): candidate score
   * g_ij = b_c·EMA(|x_j y_i|) + b_h·EMA(|m_i x_j|) + b_0, sampled ∝ exp(g/T_g) with one
   * growth draw per proposal over the CDF built in ascending (i,j). Only absent cells
   * enter the CDF, so an active edge is never overwritten; growEdge flips MLife at once,
   * so a proposal in the same pass cannot re-pick a just-grown edge. */
  grow(ctx, dev, cfg) {
    if (!cfg.ongoingGrowth || !ctx.schedule.growthAllowed) return [];
    const { topo, W, N } = ctx, events = [];
    for (let t = 0; t < cfg.growthEventsPerCheck; t++) {
      /* two passes: find max g first, then exponentiate MAX-SHIFTED (exp((g-max)/T)) —
       * raw exp(g/T) overflows to Infinity at g/T ≳ 709 (coactivity EMAs can reach
       * RCEIL² = 2500), which silently degenerated the draw to "always the last
       * candidate" (and NaN on a zero draw). Softmax is shift-invariant. */
      const keys = [], scores = [];
      let gMax = -Infinity;
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        if (i === j || topo.MLife[i][j] !== 0) continue;
        const key = i * N + j;
        const g = cfg.coactivityWeight * dev.growthScoreCo[key]
          + cfg.lateSupportWeight * dev.growthScoreLate[key]
          + cfg.explorationFloor;                          // §22.3
        keys.push(key); scores.push(g);
        if (g > gMax) gMax = g;
      }
      if (keys.length === 0) break;                        // no absent candidate left
      const cum = [];
      let total = 0;
      for (let q = 0; q < keys.length; q++) {
        total += Math.exp((scores[q] - gMax) / cfg.samplingTemperature);  // §22.4
        cum.push(total);
      }
      if (!(total > 0)) break;
      const u = ctx.streams.growth() * total;
      let idx = 0;
      while (idx < keys.length - 1 && u >= cum[idx]) idx++;
      const key = keys[idx], i = (key / N) | 0, j = key % N;
      const sign = drawSign(ctx, cfg, j);
      events.push(growEdge(topo, i, j, sign, birthWeight(ctx, cfg), W, ctx.resetEdge,
        { origin: 3, step: ctx.sampleIndex, score: scores[idx] }));
    }
    return events;
  },
};

/* ── D7: critical-period schedule (spec §23). ── */
const D7 = {
  id: "critical_period",
  defaults: { schedule: "piecewise", growthEndFraction: 0.25, structuralCloseFraction: 0.75,
    earlyCompetitionMultiplier: 0.1, matureCompetitionMultiplier: 1.0,
    earlyPruningEnabled: false, etaFloorFraction: 1.0 },
  needs: [],
  streams: [],

  /* §23.3 piecewise primary schedule; p is computed by the caller (§23.1). */
  scheduleFor(p, cfg) {
    if (p < cfg.growthEndFraction) {                       // growth window
      return { etaMult: 1, competitionMult: cfg.earlyCompetitionMultiplier,
        growthAllowed: true, pruningAllowed: cfg.earlyPruningEnabled, structuralOpen: true };
    }
    if (p < cfg.structuralCloseFraction) {                 // pruning/maturation window
      return { etaMult: 1, competitionMult: cfg.matureCompetitionMultiplier,
        growthAllowed: false, pruningAllowed: true, structuralOpen: true };
    }
    /* §23.2 closure: no growth, no pruning, no hard top-K deletions; takeover moot. */
    return { etaMult: cfg.etaFloorFraction, competitionMult: cfg.matureCompetitionMultiplier,
      growthAllowed: false, pruningAllowed: false, structuralOpen: false };
  },
};

export { D6, D7 };
