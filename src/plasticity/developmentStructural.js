/* Structural development: D4 pruning-with-patience (spec §20), D5 synaptic takeover
 * (§21), D8 target-winner cap (§24), and the fixed-order structural orchestrator
 * runStructuralStep (§27.4). DEV_MODULES assembles the full §16 registry together with
 * D1-D3 (developmentAdditive.js) and D6-D7 (developmentGrowth.js).
 *
 * Deliberate choices, documented per §27.4 ("document any intentional deviation"):
 *  - ALL of D4 (scores, snapshots, streaks, prunes) is gated on
 *    ctx.schedule.pruningAllowed (§23.2). Patience therefore accumulates only inside
 *    the pruning window: opening the window never triggers an instant purge of a
 *    backlog built while pruning was disallowed.
 *  - D5 redistributes only for type:"prune" events. §27.4 runs enforceCap (phase 6)
 *    AFTER takeover (phase 4), so D8 cap_prunes never receive takeover; the explicit
 *    type filter makes that a documented invariant rather than an accident of order.
 *  - D5 recipient shares use PRE-PRUNE stability scores: prunePass mutates MLife but
 *    the edge list / edgeIndex / dev buffers are only rebuilt before the next sample,
 *    so dev.stabilityScore is exactly the "state at deletion time" ranking §21.3
 *    wants. The survivor SET, by contrast, is read from the live MLife row.
 *  - D8 enforceCap runs after growth (§27.4 phase 6): edges grown this same step are
 *    absent from the stale edge list and rank with stabilityScore 0 (ties broken by
 *    ascending sender index). If D4 is disabled entirely, stabilityScore stays 0 and
 *    D8 degenerates to deterministic index-order ranking — allowed but degenerate.
 *  - §20.6 guards (all default-off): "output reachability" keeps a directed
 *    input→output path, "root reachability" keeps a directed root→output path (the
 *    teaching wave can still reach the output pathway); both BFS over MLife with the
 *    candidate edge tentatively removed, so earlier prunes in the same pass are seen.
 *
 * Determinism: no Math.random; every loop runs in ascending edge index / ascending
 * (i,j) order; ties break by ascending index. §27.4 phase 8 (invariant validation and
 * the topology rebuild) belongs to the pipeline, which rebuilds before the next sample.
 */
import { IN1, IN2, OUT, ROOT } from "../core/constants.js";
import { pruneEdge } from "../core/topology.js";
import { computeRelShares } from "./devState.js";
import { D1, D2, D3 } from "./developmentAdditive.js";
import { D6, D7 } from "./developmentGrowth.js";

const EPS = 1e-8;
const RING_DEPTH = 10;        // §20.8: keep the final ten structural-check snapshots

/* BFS over MLife following j->i (M[i][j]!=0); returns Uint8Array reached flags. */
function reachable(MLife, N, sources) {
  const seen = new Uint8Array(N), stack = [];
  for (const s of sources) if (!seen[s]) { seen[s] = 1; stack.push(s); }
  while (stack.length) {
    const j = stack.pop();
    for (let i = 0; i < N; i++) {
      if (MLife[i][j] !== 0 && !seen[i]) { seen[i] = 1; stack.push(i); }
    }
  }
  return seen;
}

/* §20.6 reachability guards, checked with edge (i,j) tentatively removed. */
function guardsPass(topo, i, j, cfg) {
  const { MLife, N } = topo;
  const save = MLife[i][j];
  MLife[i][j] = 0;
  let ok = true;
  if (cfg.preserveOutputReachability) ok = reachable(MLife, N, [IN1, IN2])[OUT] === 1;
  if (ok && cfg.preserveRootReachability) ok = reachable(MLife, N, [ROOT])[OUT] === 1;
  MLife[i][j] = save;
  return ok;
}

/* Below-threshold flags per edge index for the §20.3 threshold modes. */
function belowThreshold(ctx, dev, cfg) {
  const { topo, N } = ctx;
  const { n } = topo.edges;
  const below = new Uint8Array(n);
  const s = dev.stabilityScore;
  if (cfg.thresholdMode === "absolute") {
    const theta = cfg.theta ?? 0;                    // theta only meaningful in this mode
    for (let k = 0; k < n; k++) if (s[k] < theta) below[k] = 1;
  } else if (cfg.thresholdMode === "within_network_quantile") {
    const order = Array.from({ length: n }, (_, k) => k);
    order.sort((a, b) => s[a] - s[b] || a - b);      // ascending score, ties by edge index
    const cut = Math.ceil(cfg.bottomQuantile * n);
    for (let r = 0; r < cut && r < n; r++) below[order[r]] = 1;
  } else {                                           // within_target_quantile (primary)
    for (let i = 0; i < N; i++) {
      const senders = topo.inList[i], d = senders.length;
      if (d === 0) continue;
      const ks = [];
      for (let t = 0; t < d; t++) ks.push(topo.edgeIndex[i * N + senders[t]]);
      ks.sort((a, b) => s[a] - s[b] || a - b);       // per-receiver k asc == sender asc
      const cut = Math.ceil(cfg.bottomQuantile * d); // rank < ceil(q*d_i) is "below"
      for (let r = 0; r < cut; r++) below[ks[r]] = 1;
    }
  }
  return below;
}

/* ── D4: branch-specific pruning with patience (§20) ── */
const D4 = {
  id: "pruning_with_patience",
  defaults: {
    structuralInterval: 5, thresholdMode: "within_target_quantile",
    bottomQuantile: 0.25, patienceChecks: 3, heteroScale: 1.0, burdenClipMax: 2.0,
    emaRate: 0.05, relativeEfficacyWeight: 0.5, heteroSupportWeight: 0.3,
    correlationWeight: 0.2, burdenWeight: 0.2,
    preserveOutputReachability: false, preserveRootReachability: false,
    minimumInDegree: 0, minimumOutDegree: 0,
  },
  needs: ["efficacyEma", "relShare", "heteroSupportEma", "correlationEma",
    "stabilityScore", "lowScoreStreak", "snapshotRing"],
  streams: [],

  /* §20.1-20.2: s = ar·r + ah·hN + ac·cN − ab·bN, plus the §20.8 snapshot ring. */
  updateScores(ctx, dev, cfg) {
    if (!ctx.schedule.pruningAllowed) return;
    const { topo, W, N } = ctx;
    const { n, eI, eJ } = topo.edges;
    computeRelShares(ctx, dev, EPS);                 // §18.3 -> dev.relShare
    const Q = new Float64Array(N);                   // §19.1 sender burden Q_j
    for (let k = 0; k < n; k++) Q[eJ[k]] += W[eI[k]][eJ[k]];
    const bmax = cfg.burdenClipMax;
    const bN = new Float64Array(N);                  // stays 0 when D3 off (§20.1.4)
    if (dev.budget) {
      for (let j = 0; j < N; j++) {
        let q = Q[j] / (dev.budget[j] + EPS);
        if (q < 0) q = 0; else if (q > bmax) q = bmax;
        bN[j] = q / bmax;
      }
    }
    const best = new Float64Array(N), second = new Float64Array(N);
    for (let k = 0; k < n; k++) {                    // §20.8 winner margin inputs
      const i = eI[k], r = dev.relShare[k];
      if (r > best[i]) { second[i] = best[i]; best[i] = r; }
      else if (r > second[i]) second[i] = r;
    }
    const ar = cfg.relativeEfficacyWeight, ah = cfg.heteroSupportWeight,
      ac = cfg.correlationWeight, ab = cfg.burdenWeight, sh = cfg.heteroScale;
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k];
      const h = dev.heteroSupportEma[k];
      const hN = h / (h + sh + EPS);                 // §20.1.2
      let cb = dev.correlationEma[k];
      if (cb > 1) cb = 1; else if (cb < -1) cb = -1;
      const cN = (cb + 1) / 2;                       // §20.1.3
      const s = ar * dev.relShare[k] + ah * hN + ac * cN - ab * bN[j];  // §20.2
      dev.stabilityScore[k] = s;
      if (dev.snapshotRing) {                        // §20.8 causal-history ring
        const cell = i * N + j;
        let ring = dev.snapshotRing.get(cell);
        if (!ring) { ring = []; dev.snapshotRing.set(cell, ring); }
        ring.push({ step: ctx.sampleIndex, w: W[i][j], r: dev.relShare[k], s, hN,
          bN: bN[j], margin: best[i] - second[i] });
        if (ring.length > RING_DEPTH) ring.shift();
      }
    }
  },

  /* §20.3-20.4: streak++ when below threshold OR carrying a D8 cap mark, else reset;
   * cap marks are consumed (cleared) here. When pruning is closed, marks are still
   * CLEARED (not converted) — otherwise a mark set inside the growth window would leak
   * into the first post-window check as a spurious streak increment. */
  updateStreaks(ctx, dev, cfg) {
    if (!ctx.schedule.pruningAllowed) {
      if (dev.capCandidate) dev.capCandidate.fill(0);
      return;
    }
    const { topo, N } = ctx;
    const { n, eI, eJ } = topo.edges;
    const below = belowThreshold(ctx, dev, cfg);
    for (let k = 0; k < n; k++) {
      const cell = eI[k] * N + eJ[k];
      const capMark = dev.capCandidate ? dev.capCandidate[cell] === 1 : false;
      if (below[k] || capMark) dev.lowScoreStreak[cell] += 1;
      else dev.lowScoreStreak[cell] = 0;
      if (dev.capCandidate) dev.capCandidate[cell] = 0;   // §24.1.3 mark consumed
    }
  },

  /* §20.4-20.6: prune streak>=patience edges in ascending (i,j) order, subject to the
   * optional guards; history/score are captured BEFORE resetEdge wipes them. */
  prunePass(ctx, dev, cfg) {
    if (!ctx.schedule.pruningAllowed) return [];
    const { topo, W, N } = ctx;
    const { n, eI, eJ } = topo.edges;
    const events = [];
    const needDeg = cfg.minimumInDegree > 0 || cfg.minimumOutDegree > 0;
    let inDeg = null, outDeg = null;                 // live degrees across this pass
    if (needDeg) {
      inDeg = new Int32Array(N); outDeg = new Int32Array(N);
      for (let k = 0; k < n; k++) { inDeg[eI[k]]++; outDeg[eJ[k]]++; }
    }
    for (let k = 0; k < n; k++) {                    // edge index asc == (i,j) asc
      const i = eI[k], j = eJ[k], cell = i * N + j;
      if (dev.lowScoreStreak[cell] < cfg.patienceChecks) continue;
      if (topo.MLife[i][j] === 0) continue;          // defensive: gone this pass
      if (needDeg && (inDeg[i] - 1 < cfg.minimumInDegree
        || outDeg[j] - 1 < cfg.minimumOutDegree)) continue;
      if ((cfg.preserveOutputReachability || cfg.preserveRootReachability)
        && !guardsPass(topo, i, j, cfg)) continue;
      const score = dev.stabilityScore[k];
      const ring = dev.snapshotRing ? dev.snapshotRing.get(cell) : null;
      const history = ring ? ring.slice() : [];      // copy before resetEdge deletes it
      events.push(pruneEdge(topo, i, j, W, ctx.resetEdge,
        { step: ctx.sampleIndex, cause: "patience", score, history }));
      if (needDeg) { inDeg[i]--; outDeg[j]--; }
    }
    return events;
  },
};

/* ── D5: synaptic takeover (§21) ── */
const D5 = {
  id: "synaptic_takeover",
  defaults: { redistributionFraction: 0.5, temperature: 0.25, signPolicy: "all_survivors" },
  needs: ["stabilityScore"],
  streams: ["takeover"],                             // reserved for stochastic variants

  /* §21: R = rho·lost, split by softmax(s/T) over the receiver's survivors. */
  takeover(ctx, dev, cfg, pruneEvents) {
    const { topo, W, N } = ctx;
    const events = [];
    const T = cfg.temperature, rho = cfg.redistributionFraction;
    for (const ev of pruneEvents) {
      if (ev.type !== "prune") continue;             // cap_prunes get no takeover (§27.4)
      const R = rho * ev.magnitude;
      if (R === 0) continue;                         // §21.7: rho=0 must be a no-op
      const i = ev.post;
      const surv = [];                               // ascending sender index
      for (let j = 0; j < N; j++) {
        const m = topo.MLife[i][j];                  // live row: post-prune survivors
        if (m === 0) continue;
        if (cfg.signPolicy === "same_mask_sign"
          && Math.sign(m) !== Math.sign(ev.sign)) continue;  // §21.4
        surv.push(j);
      }
      if (surv.length === 0) {                       // §21.3: capacity discarded
        events.push({ step: ctx.sampleIndex, type: "takeover", pre: ev.pre, post: i,
          R, unallocated: true });
        continue;
      }
      const sc = new Float64Array(surv.length);      // pre-prune scores (stale index)
      let smax = -Infinity;
      for (let t = 0; t < surv.length; t++) {
        const k = topo.edgeIndex[i * N + surv[t]];
        sc[t] = k >= 0 ? dev.stabilityScore[k] : 0;
        if (sc[t] > smax) smax = sc[t];
      }
      let zsum = 0;                                  // §21.3 softmax, max-shifted
      for (let t = 0; t < surv.length; t++) {
        sc[t] = Math.exp((sc[t] - smax) / T); zsum += sc[t];
      }
      const recipients = [];
      for (let t = 0; t < surv.length; t++) {
        const amount = R * (sc[t] / zsum);
        W[i][surv[t]] += amount;                     // hard D3/WCLIP projection follows
        recipients.push({ pre: surv[t], amount });
      }
      events.push({ step: ctx.sampleIndex, type: "takeover", pre: ev.pre, post: i,
        R, recipients });
    }
    return events;
  },
};

/* §24.3/§23.1-23.2 activity gate shared by both D8 hooks. */
function d8Active(ctx, cfg) {
  if (cfg.k === null || cfg.k === undefined) return false;  // §24.4: k null == no-op
  if (cfg.mode !== "hard_top_k") return false;       // soft mode modulates D2, not here
  if (!ctx.schedule.structuralOpen) return false;    // §23.2: closed => no top-K deletes
  const p = ctx.sampleIndex / Math.max(1, ctx.steps - 1);   // §23.1
  return p >= cfg.activeAfterFraction;
}

/* §24.1: sender indices ranked by stabilityScore desc, ties by ascending sender.
 * Senders absent from the (possibly stale) edge index — grown this step — score 0. */
function rankByScore(dev, topo, i, senders, N) {
  const score = (j) => {
    const k = topo.edgeIndex[i * N + j];
    return k >= 0 ? dev.stabilityScore[k] : 0;
  };
  const order = Array.from(senders);
  order.sort((a, b) => score(b) - score(a) || a - b);
  return order;
}

/* ── D8: hard target-winner cap (§24) ── */
const D8 = {
  id: "target_winner_cap",
  defaults: { mode: "hard_top_k", k: null, usePruningPatience: true,
    activeAfterFraction: 0.25, temperature: 0.25 },
  needs: ["stabilityScore", "capCandidate"],
  streams: [],

  /* §24.1 patience mode (primary): mark below-top-K in-edges; D4.updateStreaks turns
   * marks into streaks, so deletion still waits out the full patience (§24.4). Needs
   * D4 enabled to consume the marks — without D4 the marks are set but inert. */
  markCandidates(ctx, dev, cfg) {
    if (!cfg.usePruningPatience || !d8Active(ctx, cfg)) return;
    const { topo, N } = ctx;
    const K = cfg.k;
    for (let i = 0; i < N; i++) {
      const senders = topo.inList[i];                // phase 1: edge list is current
      if (senders.length <= K) continue;
      const order = rankByScore(dev, topo, i, senders, N);
      for (let t = K; t < order.length; t++) dev.capCandidate[i * N + order[t]] = 1;
    }
  },

  /* §24.1 immediate mode: prune below-top-K now, cause "cap" => type cap_prune.
   * Runs at §27.4 phase 6, AFTER takeover — cap prunes deliberately get no takeover.
   * In-edges come from the live MLife rows (topo.edges is stale after prune/grow). */
  enforceCap(ctx, dev, cfg) {
    if (cfg.usePruningPatience || !d8Active(ctx, cfg)) return [];
    const { topo, W, N } = ctx;
    const K = cfg.k, events = [];
    for (let i = 0; i < N; i++) {
      const senders = [];
      for (let j = 0; j < N; j++) if (topo.MLife[i][j] !== 0) senders.push(j);
      if (senders.length <= K) continue;
      const losers = rankByScore(dev, topo, i, senders, N).slice(K)
        .sort((a, b) => a - b);                      // prune in ascending j
      for (const j of losers) {
        const k = topo.edgeIndex[i * N + j];
        events.push(pruneEdge(topo, i, j, W, ctx.resetEdge,
          { step: ctx.sampleIndex, cause: "cap",
            score: k >= 0 ? dev.stabilityScore[k] : 0 }));
      }
    }
    return events;
  },
};

/* ── The structural orchestrator: the FIXED §27.4 order ──
 * Called by the pipeline at each structural check (cadence = structuralInterval, owned
 * by the caller). cfgs = {moduleId: resolved cfg or undefined}; undefined == disabled.
 * Phase 8 (invariant validation + rebuild) is the pipeline's, not ours. */
function runStructuralStep(ctx, dev, cfgs) {
  const events = [];
  const c3 = cfgs.axon_resource_budget, c4 = cfgs.pruning_with_patience,
    c5 = cfgs.synaptic_takeover, c6 = cfgs.exuberant_growth,
    c8 = cfgs.target_winner_cap;
  /* 1. scores, cap marks (patience mode), streaks */
  if (c4) D4.updateScores(ctx, dev, c4);
  if (c8) D8.markCandidates(ctx, dev, c8);
  if (c4) D4.updateStreaks(ctx, dev, c4);
  /* 2-3. identify candidates and prune */
  let pruneEvents = [];
  if (c4) { pruneEvents = D4.prunePass(ctx, dev, c4); events.push(...pruneEvents); }
  /* 4. takeover */
  if (c5) events.push(...D5.takeover(ctx, dev, c5, pruneEvents));
  /* 5. grow */
  if (c6 && D6.grow) events.push(...D6.grow(ctx, dev, c6));
  /* 6. enforce top-K (immediate mode) — after takeover, so no takeover for cap prunes */
  if (c8) events.push(...D8.enforceCap(ctx, dev, c8));
  /* 7. reapply hard resource budgets (§21.5): only when the D3 mode includes "hard" */
  if (c3 && D3.hardProject && String(c3.mode).includes("hard")) {
    D3.hardProject(ctx, dev, c3, events);
  }
  return events;
}

/* §16 registry, spec §27.2 module objects. */
const DEV_MODULES = {
  homeostatic_scaling: D1,
  relative_target_competition: D2,
  axon_resource_budget: D3,
  pruning_with_patience: D4,
  synaptic_takeover: D5,
  exuberant_growth: D6,
  critical_period: D7,
  target_winner_cap: D8,
};

export { D4, D5, D8, DEV_MODULES, runStructuralStep };
