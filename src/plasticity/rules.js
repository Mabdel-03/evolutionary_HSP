/* The fast credit-assignment rule registry (spec Part I, C0-C10, plus controls).
 *
 * One module rather than one file per rule (sanctioned by spec §27: "the same separation
 * can be emulated with sections in one file") — every rule is a small object with the
 * same shape, and the deployed page inlines this file whole.
 *
 * Rule interface (consumed by pipeline.js):
 *   id            registry key (spec §4 stable IDs)
 *   label         short UI label
 *   needsTrace    run every training sample with wantTrace (only the oracle needs it)
 *   needsOracleGrad  pipeline computes dLoss/dW from the trace into ctx.oracleGrad
 *   needsRng      pipeline guarantees ctx.rng (uniform stream) before credit()
 *   circuitOpts   extra runCircuit options for this arm (reserved-injection control)
 *   defaults      spec-default params; UI eta/gamma/clip override eta/gamma
 *   initState(ctx, cfg) -> state          per-lifetime; fresh allocation = reset
 *   observeTrace(ctx, tr, state, cfg)     optional: EMAs, thresholds, eligibility
 *   credit(ctx, tr, state, cfg, credit, decay)   fills Float64Array(E.n) edge buffers
 *   afterUpdate(ctx, tr, state, cfg)      optional: theta update, trace consumption
 *
 * All rules write MAGNITUDE-space deltas; the pipeline projects W to [0, WCLIP].
 * The sign lives in the mask: ctx.E.eM[k] is M[i][j] for edge k (spec §1.1).
 * Trace fields: tr.first/last/second (values), tr.firstTick/secondTick, tr.cnt
 * (spikeCount), tr.rootInjected/rootInjectionTick — see spec §2.1 and circuit.js.
 */

const decayAlways = (cfg, W, i, j) => -cfg.gamma * W[i][j];

/* decay policy helper for C7/C8/C10: "always" | "when_late"/"when_gated" | "never" */
function decayFor(policy, gated, cfg, W, i, j) {
  if (policy === "never") return 0;
  if (policy === "always" || gated) return -cfg.gamma * W[i][j];
  return 0;
}

const RULES = {};

/* ── C0: frozen weights (spec §5). No credit, no decay — W must not move. ── */
RULES.frozen = {
  id: "frozen", label: "frozen", defaults: { eta: 0, gamma: 0 },
  credit() {},
};

/* ── C1: true-gradient oracle (spec §6). ΔW = −η·dLoss/dW − γW. ──
 * gradFromTrace already returns dLoss/dW with the mask folded in (g += d·m·prev), so no
 * chain-rule conversion is needed. When the output never fires the gradient is all zero;
 * the pipeline logs oracleGradientDefined=false for the sample (spec §6.3). */
RULES.oracle_gradient = {
  id: "oracle_gradient", label: "oracle", needsTrace: true, needsOracleGrad: true,
  defaults: { eta: 0.01, gamma: 0 },
  credit(ctx, tr, state, cfg, credit, decay) {
    const { eI, eJ, n } = ctx.E, g = ctx.oracleGrad, W = ctx.W;
    for (let k = 0; k < n; k++) {
      credit[k] = -cfg.eta * g[eI[k]][eJ[k]];
      decay[k] = -cfg.gamma * W[eI[k]][eJ[k]];
    }
  },
};

/* ── C2: pure Hebbian (spec §7). ΔW = η·y_i·x_j − γW on first events only. ── */
RULES.hebbian = {
  id: "hebbian", label: "hebb", defaults: { eta: 0.01, gamma: 0.001 },
  credit(ctx, tr, state, cfg, credit, decay) {
    const { eI, eJ, n } = ctx.E, W = ctx.W, f = tr.first;
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k];
      credit[k] = cfg.eta * f[i] * f[j];
      decay[k] = -cfg.gamma * W[i][j];
    }
  },
};

/* ── C3: Oja-normalized Hebbian (spec §8). ──
 * effective (primary): ΔW = η·m·y·x − η·y²·W − γW   (canonical Oja on A = m·W)
 * magnitude (ablation): ΔW = η·y·(x − y·W) − γW */
RULES.oja = {
  id: "oja", label: "oja",
  defaults: { eta: 0.01, gamma: 0, weightSpace: "effective" },
  credit(ctx, tr, state, cfg, credit, decay) {
    const { eI, eJ, eM, n } = ctx.E, W = ctx.W, f = tr.first;
    const eff = cfg.weightSpace === "effective";
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k], x = f[j], y = f[i], w = W[i][j];
      credit[k] = eff
        ? cfg.eta * eM[k] * y * x - cfg.eta * y * y * w
        : cfg.eta * y * (x - y * w);
      decay[k] = -cfg.gamma * w;
    }
  },
};

/* ── C4: BCM / metaplastic (spec §9). ΔW = η·[m]·x·y·(r − θ_i) − γW, with the sliding
 * threshold θ updated from the PREVIOUS sample's value (afterUpdate). θ lives in
 * transmitted-value space (post-φ, post-ceiling first values). */
RULES.bcm = {
  id: "bcm", label: "bcm",
  defaults: { eta: 0.01, gamma: 0.001, thetaRate: 0.01, thetaInit: 1.0,
    activityMode: "abs", weightSpace: "effective" },
  initState(ctx, cfg) {
    return { theta: new Float64Array(ctx.N).fill(cfg.thetaInit) };
  },
  credit(ctx, tr, state, cfg, credit, decay) {
    const { eI, eJ, eM, n } = ctx.E, W = ctx.W, f = tr.first, th = state.theta;
    const eff = cfg.weightSpace === "effective";
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k], x = f[j], y = f[i];
      const r = cfg.activityMode === "abs" ? Math.abs(y)
        : cfg.activityMode === "relu" ? Math.max(0, y) : y;
      credit[k] = cfg.eta * (eff ? eM[k] : 1) * x * y * (r - th[i]);
      decay[k] = -cfg.gamma * W[i][j];
    }
  },
  afterUpdate(ctx, tr, state, cfg) {
    const f = tr.first, th = state.theta;
    for (let i = 0; i < ctx.N; i++) {
      const y = f[i];
      const r = cfg.activityMode === "abs" ? Math.abs(y)
        : cfg.activityMode === "relu" ? Math.max(0, y) : y;
      th[i] = (1 - cfg.thetaRate) * th[i] + cfg.thetaRate * r * r;
    }
  },
};

/* ── C5: pair-based timing rule (spec §10) on first-event ticks. ── */
RULES.stdp_pair = {
  id: "stdp_pair", label: "stdp",
  defaults: { eta: 0.01, gamma: 0.001, aPlus: 1, aMinus: 1, tauPlus: 1, tauMinus: 1,
    zeroLag: 0, amplitudeMode: "signed_product" },
  credit(ctx, tr, state, cfg, credit, decay) {
    const { eI, eJ, n } = ctx.E, W = ctx.W, f = tr.first, ft = tr.firstTick;
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k];
      decay[k] = -cfg.gamma * W[i][j];
      if (ft[i] < 0 || ft[j] < 0) continue;          // missing event: decay only
      const dt = ft[i] - ft[j];
      const K = dt > 0 ? cfg.aPlus * Math.exp(-dt / cfg.tauPlus)
        : dt < 0 ? -cfg.aMinus * Math.exp(dt / cfg.tauMinus)
        : cfg.zeroLag;
      const q = cfg.amplitudeMode === "signed_product" ? f[j] * f[i]
        : cfg.amplitudeMode === "absolute_product" ? Math.abs(f[j] * f[i]) : 1;
      credit[k] = cfg.eta * q * K;
    }
  },
};

/* ── C6 in the spec pipeline: first-last HSP + W>=0 projection + named streams.
 * The exact-legacy arm (`hsp_first_last`) and the legacy-wired projected arm
 * (`hsp_first_last_legacy_projected`) live in src/core/legacy*.js and are selected by
 * trainDispatch, not by this registry. This is the default comparison baseline. */
RULES.hsp_first_last_projected = {
  id: "hsp_first_last_projected", label: "legacy⁺",
  defaults: { eta: 0.05, gamma: 0.01, weightSpace: "magnitude" },
  credit(ctx, tr, state, cfg, credit, decay) {
    const { eI, eJ, eM, n } = ctx.E, W = ctx.W, f = tr.first, l = tr.last;
    const eff = cfg.weightSpace === "effective";
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k];
      /* Branch rather than multiply by a 1 factor: the magnitude arm must stay the
       * arithmetic the published runs and the §39 unit traces recorded. */
      credit[k] = eff ? cfg.eta * eM[k] * l[i] * f[j] : cfg.eta * l[i] * f[j];
      decay[k] = -cfg.gamma * W[i][j];
    }
  },
};

/* ── spec §29 control: C6 formula with the reserved-injection circuit (see circuit.js).
 * Tests whether root-firing exhaustion (spec §49) is suppressing the teaching signal. */
RULES.hsp_first_last_reserved_injection = {
  id: "hsp_first_last_reserved_injection", label: "reserved",
  circuitOpts: { reservedRoot: true },
  defaults: { eta: 0.05, gamma: 0.01, weightSpace: "magnitude" },
  credit(ctx, tr, state, cfg, credit, decay) {
    RULES.hsp_first_last_projected.credit(ctx, tr, state, cfg, credit, decay);
  },
};

/* ── C7: late-only HSP (spec §12). Credit only when the receiver has a second event. ── */
RULES.hsp_late_only = {
  id: "hsp_late_only", label: "late",
  defaults: { eta: 0.05, gamma: 0.01, decayPolicy: "always", weightSpace: "magnitude" },
  credit(ctx, tr, state, cfg, credit, decay) {
    const { eI, eJ, eM, n } = ctx.E, W = ctx.W, f = tr.first, z = tr.second, c = tr.cnt;
    const eff = cfg.weightSpace === "effective";
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k], hasLate = c[i] >= 2;
      credit[k] = hasLate ? (eff ? cfg.eta * eM[k] * z[i] * f[j] : cfg.eta * z[i] * f[j]) : 0;
      decay[k] = decayFor(cfg.decayPolicy, hasLate, cfg, W, i, j);
    }
  },
};

/* ── C8: late-minus-early HSP (spec §13). Credit ∝ (z_i − y_i)·x_j. ── */
RULES.hsp_late_minus_early = {
  id: "hsp_late_minus_early", label: "late−early",
  defaults: { eta: 0.05, gamma: 0.01, decayPolicy: "always", weightSpace: "magnitude" },
  credit(ctx, tr, state, cfg, credit, decay) {
    const { eI, eJ, eM, n } = ctx.E, W = ctx.W, f = tr.first, z = tr.second, c = tr.cnt;
    const eff = cfg.weightSpace === "effective";
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k], hasLate = c[i] >= 2;
      credit[k] = hasLate
        ? (eff ? cfg.eta * eM[k] * (z[i] - f[i]) * f[j] : cfg.eta * (z[i] - f[i]) * f[j]) : 0;
      decay[k] = decayFor(cfg.decayPolicy, hasLate, cfg, W, i, j);
    }
  },
};

/* ── C9: three-factor eligibility (spec §14).
 * observeTrace updates e from the CURRENT sample's first events (spec 14.6 order),
 * credit modulates it with the late signal, afterUpdate optionally consumes. */
RULES.eligibility_three_factor = {
  id: "eligibility_three_factor", label: "elig",
  perEdgeState: ["e"],   // remapped by (i,j) across structural rebuilds (dev modules)
  defaults: { eta: 0.01, gamma: 0.001, lambda: 0.9, basis: "pre_post",
    modulator: "second", persistence: "lifetime", consumeFraction: 0 },
  initState(ctx) {
    return { e: new Float64Array(ctx.E.n) };
  },
  observeTrace(ctx, tr, state, cfg) {
    const { eI, eJ, n } = ctx.E, f = tr.first, e = state.e;
    const pre = cfg.basis === "pre_only";
    for (let k = 0; k < n; k++) {
      const xi = pre ? f[eJ[k]] : f[eJ[k]] * f[eI[k]];
      e[k] = (cfg.persistence === "per_sample" ? 0 : cfg.lambda * e[k]) + xi;
    }
  },
  modulatorOf(i, tr, cfg) {
    if (tr.cnt[i] < 2) return 0;
    if (cfg.modulator === "late_minus_early") return tr.second[i] - tr.first[i];
    if (cfg.modulator === "after_root") {
      return (tr.rootInjectionTick >= 0 && tr.secondTick[i] >= tr.rootInjectionTick)
        ? tr.second[i] : 0;
    }
    return tr.second[i];                              // "second"
  },
  credit(ctx, tr, state, cfg, credit, decay) {
    const { eI, eJ, n } = ctx.E, W = ctx.W, e = state.e;
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k];
      credit[k] = cfg.eta * this.modulatorOf(i, tr, cfg) * e[k];
      decay[k] = -cfg.gamma * W[i][j];
    }
  },
  afterUpdate(ctx, tr, state, cfg) {
    if (!(cfg.consumeFraction > 0)) return;
    const { eI, n } = ctx.E, e = state.e;
    for (let k = 0; k < n; k++) {
      if (this.modulatorOf(eI[k], tr, cfg) !== 0) e[k] *= 1 - cfg.consumeFraction;
    }
  },
};

/* ── C10: error-gated HSP (spec §15). ΔW = η·g_i·s_i·x_j + D. ── */
RULES.hsp_error_gated = {
  id: "hsp_error_gated", label: "gated",
  defaults: { eta: 0.05, gamma: 0.01, gate: "local_after_root", signal: "second",
    decayPolicy: "when_gated", weightSpace: "magnitude" },
  credit(ctx, tr, state, cfg, credit, decay) {
    const { eI, eJ, eM, n } = ctx.E, W = ctx.W, f = tr.first;
    const eff = cfg.weightSpace === "effective";
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k];
      let g;
      if (cfg.gate === "global_root") g = tr.rootInjected ? 1 : 0;
      else if (cfg.gate === "any_late") g = tr.cnt[i] >= 2 ? 1 : 0;
      else g = (tr.cnt[i] >= 2 && tr.rootInjected && tr.secondTick[i] >= tr.rootInjectionTick)
        ? 1 : 0;                                      // "local_after_root"
      /* Documented deviation from the literal spec §15.3: for a one-firing receiver,
       * "late_minus_early" and "second" are zeroed rather than evaluating to -y_i / 0
       * via the z_i=0 convention. Matches C9 §14.3's explicit indicator; only the
       * global_root gate (no n_i=2 factor of its own) can observe the difference. */
      const s = cfg.signal === "last" ? tr.last[i]
        : cfg.signal === "late_minus_early" ? (tr.cnt[i] >= 2 ? tr.second[i] - tr.first[i] : 0)
        : (tr.cnt[i] >= 2 ? tr.second[i] : 0);        // "second"
      credit[k] = eff ? cfg.eta * eM[k] * g * s * f[j] : cfg.eta * g * s * f[j];
      decay[k] = decayFor(cfg.decayPolicy, g !== 0, cfg, W, i, j);
    }
  },
};

/* ═══════════════ Dale's law rule family (spec §59) ═══════════════
 * Under Dale every column of M is sign-uniform, so eM[k] is the SENDER's type rather
 * than a per-synapse choice, and the W>=0 projection means no rule can flip an effective
 * sign within a lifetime. These arms exist to ask what a Dale-legal rule can still do.
 *
 * The magnitude/effective distinction is the crux. Magnitude-space credit is Hebbian on
 * |A| and therefore anti-Hebbian in effect on an inhibitory column; effective-space
 * credit (x eM) is Hebbian on A = M*W for every synapse. Spec §8.3 warns that folding M
 * into the Hebbian term "would define a different signed-weight rule" — which is exactly
 * what these labeled variants are, and why they are separate registry ids rather than a
 * default change. */

/* A nonnegative, saturating RATE read off the trace, for the homeostatic branch.
 * Transmitted values are post-φ and post-ceiling, so latents are already >= 0, but the
 * four role neurons are LINEAR and signed and the root saturates at RCEIL = 50. Measured
 * on Dale-projected circuits, latents sit at mean |first| ~0.3 while root/out reach
 * p99 ~40-50 — so without a cap a single ceiling-pinned root swamps the homeostatic term
 * at every one of its targets. rateCap sits above every class's p90 and below that tail. */
function rateOf(mode, y, cap) {
  const r = mode === "abs" ? Math.abs(y) : mode === "relu" ? Math.max(0, y) : y;
  return r > cap ? cap : r;
}

/* ── C6e: the baseline formula in effective-weight space (spec §59.3). ──
 * Delegates to C6p in the reserved-injection idiom; the only difference is the default. */
RULES.hsp_first_last_effective = {
  id: "hsp_first_last_effective", label: "legacy⁺ᴱ",
  defaults: { eta: 0.05, gamma: 0.01, weightSpace: "effective" },
  credit(ctx, tr, state, cfg, credit, decay) {
    RULES.hsp_first_last_projected.credit(ctx, tr, state, cfg, credit, decay);
  },
};

/* ── C10e: the Mode II W>=0 winner in effective-weight space (spec §59.3). ── */
RULES.hsp_error_gated_effective = {
  id: "hsp_error_gated_effective", label: "gatedᴱ",
  defaults: { eta: 0.05, gamma: 0.01, gate: "local_after_root", signal: "second",
    decayPolicy: "when_gated", weightSpace: "effective" },
  credit(ctx, tr, state, cfg, credit, decay) {
    RULES.hsp_error_gated.credit(ctx, tr, state, cfg, credit, decay);
  },
};

/* ── C11: type-conditioned HSP (spec §59.3). Separate rates for excitatory and
 * inhibitory senders, because E and I synapses do not share a plasticity rule.
 * At etaInhMult = gammaInhMult = 1 and magnitude space this is bit-identical to C6p,
 * which is what its unit test asserts; etaInhMult = 0 freezes inhibitory synapses. */
RULES.hsp_dale_typed = {
  id: "hsp_dale_typed", label: "typed",
  defaults: { eta: 0.05, gamma: 0.01, etaInhMult: 1, gammaInhMult: 1,
    weightSpace: "magnitude" },
  credit(ctx, tr, state, cfg, credit, decay) {
    const { eI, eJ, eM, n } = ctx.E, W = ctx.W, f = tr.first, l = tr.last;
    const eff = cfg.weightSpace === "effective";
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k], inh = eM[k] < 0;
      const et = inh ? cfg.eta * cfg.etaInhMult : cfg.eta;
      const gm = inh ? cfg.gamma * cfg.gammaInhMult : cfg.gamma;
      credit[k] = eff ? et * eM[k] * l[i] * f[j] : et * l[i] * f[j];
      decay[k] = -gm * W[i][j];
    }
  },
};

/* ── C12: inhibitory homeostatic plasticity (spec §59.3), after Vogels et al. 2011.
 * Excitatory senders run the C6p credit; inhibitory senders instead drive the receiver
 * toward a target activity rho0. Raising W on an inhibitory synapse makes the receiver
 * LESS active, so a receiver above target strengthens its inhibition: credit is
 * +eta_I * x_j * (r_i - rho0). This is the canonical learning rule for a Dale network
 * and is the only arm here whose stabilizer is inhibition rather than weight decay. */
RULES.inhibitory_homeostatic = {
  id: "inhibitory_homeostatic", label: "isp",
  defaults: { eta: 0.05, gamma: 0.01, etaInh: 0.05, rho0: 0.5, rateCap: 5,
    activityMode: "abs" },
  credit(ctx, tr, state, cfg, credit, decay) {
    const { eI, eJ, eM, n } = ctx.E, W = ctx.W, f = tr.first, l = tr.last;
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k];
      /* The inhibitory branch is UNGATED on purpose: homeostatic plasticity is not
       * instructive and must keep running on the ~35% of samples where the root injection
       * never fires. Its fixed point is exactly r_i = rho0. */
      credit[k] = eM[k] < 0
        ? cfg.etaInh * rateOf(cfg.activityMode, f[j], cfg.rateCap)
            * (rateOf(cfg.activityMode, f[i], cfg.rateCap) - cfg.rho0)
        : cfg.eta * l[i] * f[j];
      decay[k] = -cfg.gamma * W[i][j];
    }
  },
};

/* ── spec §29 control: norm-matched random update. The direction is random gaussian;
 * the Frobenius norm matches what the C6 formula would have applied this sample. If
 * this performs as well as C6, the baseline's credit CONTENT carries no information —
 * only its energy does. */
RULES.random_norm_matched = {
  id: "random_norm_matched", label: "random", needsRng: true,
  defaults: { eta: 0.05, gamma: 0.01 },
  credit(ctx, tr, state, cfg, credit, decay) {
    const { eI, eJ, n } = ctx.E, W = ctx.W, f = tr.first, l = tr.last, u = ctx.rng;
    let target = 0;
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k];
      const d = cfg.eta * l[i] * f[j] - cfg.gamma * W[i][j];
      target += d * d;
    }
    target = Math.sqrt(target);
    if (target === 0) return;
    let znorm = 0;
    for (let k = 0; k < n; k++) {                     // Box-Muller pairs of uniforms
      let a = 0, b = 0;
      while (a === 0) a = u();
      while (b === 0) b = u();
      const z = Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * b);
      credit[k] = z; znorm += z * z;
    }
    znorm = Math.sqrt(znorm);
    if (znorm === 0) return;
    for (let k = 0; k < n; k++) credit[k] *= target / znorm;
  },
};

export { RULES };
