/* Additive/projective developmental modules D1-D3 (spec §17, §18, §19).
 *
 * All three follow the DevModule interface consumed by the development orchestrator:
 * computeAdditiveDelta ADDS magnitude-space terms into a shared Float64Array(E.n)
 * (spec §27.3 sums components before the Frobenius clip); D3 additionally projects.
 * The shared EMAs (activityEma, efficacyEma) are maintained by devState.observeShared —
 * these modules only consume them.
 */
import { computeRelShares } from "./devState.js";

/* Per-sender outgoing burden Q_j = Σ_i W[i][j] over active edges (spec §19.1). */
function outgoingBurden(ctx, Q) {
  const { n, eI, eJ } = ctx.topo.edges, W = ctx.W;
  Q.fill(0);
  for (let k = 0; k < n; k++) Q[eJ[k]] += W[eI[k]][eJ[k]];
  return Q;
}

/* ── D1: postsynaptic homeostatic scaling (spec §17). ──
 * ΔW_ij = η_s (a* − ā_i) W_ij for every active incoming edge of receiver i (§17.3);
 * ā_i is updated once per sample by observeShared (§17.1-17.2). */
const D1 = {
  id: "homeostatic_scaling",
  defaults: { eta: 0.001, emaRate: 0.01, targetActivity: 1.0, activitySample: "abs_first" },
  needs: ["activityEma"],
  streams: [],
  computeAdditiveDelta(ctx, tr, dev, cfg, out) {
    const { n, eI, eJ } = ctx.topo.edges, W = ctx.W, ema = dev.activityEma;
    for (let k = 0; k < n; k++) {
      const i = eI[k];
      out[k] += cfg.eta * (cfg.targetActivity - ema[i]) * W[i][eJ[k]];
    }
  },
};

/* ── D2: relative-efficacy competition within each target (spec §18). ──
 * r_ij from the efficacy EMA (§18.3, via computeRelShares); then
 *   uniform_share (§18.4): ΔW_ij = β_eff W_ij (r_ij − 1/d_i)
 *   weight_mass  (§18.5): ΔW_ij = β_eff W_ij (r_ij − r̄_i^W),
 *     r̄_i^W = Σ_k W_ik r_ik / (Σ_k W_ik + ε)
 * with β_eff = β · schedule.competitionMult (§23.3) and zero when d_i ≤ 1 (§18.3). */
const D2 = {
  id: "relative_target_competition",
  defaults: { beta: 0.005, emaRate: 0.05, contributionWeight: 1, lateSupportWeight: 1,
    centering: "uniform_share", epsilon: 1e-8 },
  needs: ["efficacyEma", "relShare"],
  streams: [],
  computeAdditiveDelta(ctx, tr, dev, cfg, out) {
    computeRelShares(ctx, dev, cfg.epsilon);
    const { topo, W, N } = ctx;
    const { n, eI, eJ } = topo.edges, r = dev.relShare;
    const betaEff = cfg.beta * ctx.schedule.competitionMult;
    let center;                                    // per-receiver centering term
    if (cfg.centering === "weight_mass") {
      const wSum = new Float64Array(N), wrSum = new Float64Array(N);
      for (let k = 0; k < n; k++) {
        const w = W[eI[k]][eJ[k]];
        wSum[eI[k]] += w; wrSum[eI[k]] += w * r[k];
      }
      center = new Float64Array(N);
      for (let i = 0; i < N; i++) center[i] = wrSum[i] / (wSum[i] + cfg.epsilon);
    } else {
      center = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        const d = topo.inList[i].length;
        if (d >= 2) center[i] = 1 / d;
      }
    }
    for (let k = 0; k < n; k++) {
      const i = eI[k];
      if (topo.inList[i].length <= 1) continue;    // §18.3: no competition alone
      out[k] += betaEff * W[i][eJ[k]] * (r[k] - center[i]);
    }
  },
};

/* ── D3: axon-wide resource budget (spec §19). ── */

/* Hard projection (§19.3): W[.][j] ← W[.][j] · min(1, B_j/(Q_j+ε)); B_j = 0 wipes any
 * overspent column (Q_j > 0 maximally over budget). Returns per-sender scale factors. */
function projectColumns(ctx, dev, cfg) {
  const { topo, W, N } = ctx, B = dev.budget;
  const Q = outgoingBurden(ctx, new Float64Array(N));
  const scale = new Float64Array(N).fill(1);
  for (let j = 0; j < N; j++) {
    const c = Math.min(1, B[j] / (Q[j] + cfg.epsilon));
    if (c < 1) {
      scale[j] = c;
      const outI = topo.outList[j];
      for (let t = 0; t < outI.length; t++) W[outI[t]][j] *= c;
    }
  }
  return scale;
}

const D3 = {
  id: "axon_resource_budget",
  defaults: { mode: "soft", kappa: 0.005, budgetMode: "initial_multiple",
    budgetMultiplier: 1.0, b0: 1.0, b1: 1.0, epsilon: 1e-8 },
  needs: ["budget"],
  streams: [],
  /* §19.4 budget initialization — AFTER exuberance + weight init (initState phase). */
  initState(ctx, dev, cfg) {
    const { topo, N } = ctx, B = dev.budget;
    if (cfg.budgetMode === "absolute") {
      B.fill(cfg.budgetMultiplier);
    } else if (cfg.budgetMode === "fanout_scaled") {
      for (let j = 0; j < N; j++) B[j] = cfg.b0 + cfg.b1 * Math.sqrt(topo.outList[j].length);
    } else {                                       // initial_multiple (primary)
      const Q = outgoingBurden(ctx, new Float64Array(N));
      for (let j = 0; j < N; j++) B[j] = cfg.budgetMultiplier * Q[j];
    }
  },
  /* Soft penalty (§19.2): ΔW_ij = −κ W_ij max(0, Q_j/(B_j+ε) − 1). The ε guard keeps
   * B_j = 0 finite here; the wipe-out of a zero-budget sender is the hard projection's
   * job only (§19.3). */
  computeAdditiveDelta(ctx, tr, dev, cfg, out) {
    if (cfg.mode !== "soft" && cfg.mode !== "soft_and_hard") return;
    const { n, eI, eJ } = ctx.topo.edges, W = ctx.W, B = dev.budget;
    const Q = outgoingBurden(ctx, new Float64Array(ctx.N));
    for (let k = 0; k < n; k++) {
      const j = eJ[k];
      const over = Math.max(0, Q[j] / (B[j] + cfg.epsilon) - 1);
      if (over > 0) out[k] += -cfg.kappa * W[eI[k]][j] * over;
    }
  },
  /* Per-sample hard projection after the clipped additive update (§19.3). */
  projectWeights(ctx, dev, cfg) {
    if (cfg.mode !== "hard" && cfg.mode !== "soft_and_hard") return;
    projectColumns(ctx, dev, cfg);
  },
  /* Phase-7 re-projection after takeover (§21.5, §27.4 step 7). Back-fills
   * event.removedByBudget = Σ added − Σ surviving over each takeover event's recipient
   * list ({pre, added}; the added mass scales with the rest of the column). */
  hardProject(ctx, dev, cfg, events) {
    if (cfg.mode !== "hard" && cfg.mode !== "soft_and_hard") return;
    const scale = projectColumns(ctx, dev, cfg);
    for (const ev of events) {
      if (ev.type !== "takeover" || !ev.recipients) continue;
      let removed = 0;
      for (const r of ev.recipients) {
        const j = r.pre ?? r.j, added = r.added ?? r.amount ?? 0;
        removed += added * (1 - scale[j]);
      }
      if (removed > 0) ev.removedByBudget = removed;
    }
  },
};

export { D1, D2, D3 };
