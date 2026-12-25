/* The common update pipeline (spec §3) and the rule dispatcher.
 *
 * trainWithRule mirrors the legacy train() signature so the page and headless runner can
 * swap it in wherever train() was called:
 *
 *   trainWithRule(M, N, steps, eta, gam, clip, task, g, opts) -> {W, curve, align, hebb,
 *     hetero, signAgree, diag}
 *
 * opts: { ruleId (required), ruleParams?, ruleRng?, W?, curve?, measure?, gInit? }
 *   - g draws the training samples; gInit (default g) draws W0 — the browser passes one
 *     interleaved stream (legacy discipline), the runner passes separate named streams.
 *   - positional eta/gam override the rule's default eta/gamma (the UI sliders); clip is
 *     the combined-update Frobenius clip, same convention as legacy (<=0 disables).
 *
 * Per-sample order (spec §3.1, structural steps arrive with the development modules):
 *   run circuit -> observeTrace -> credit+decay into edge buffers -> ONE combined clip
 *   (identical arithmetic to legacy: scale=0 on non-finite norm) -> apply with
 *   W <- clamp(W + scale·Δ, 0, WCLIP), NaN→0 -> afterUpdate.
 *
 * Alignment (measure mode) follows the legacy cadence and definition exactly, but uses
 * THE RULE'S OWN pre-clip credit buffer as its plasticity term (what plastTerm hard-codes
 * for the legacy rule), plus a sign-agreement fraction vs the negative gradient.
 */
import { buildEdges, runCircuit } from "../core/circuit.js";
import { WCLIP } from "../core/constants.js";
import { gradFromTrace } from "../core/gradient.js";
import { getWINIT, initW, train } from "../core/legacy.js";
import { trainLegacyProjected } from "../core/legacyProjected.js";
import { lossf, predOf } from "../core/loss.js";
import { mkGauss, mkRng, splitmix32 } from "../core/prng.js";
import { labelOf } from "../core/tasks.js";
import { makeTopology, rebuild, topoStats, remapEdgeBuffer } from "../core/topology.js";
import { RULES } from "./rules.js";
import { allocDevState, resetEdgeState, remapDevState, observeShared } from "./devState.js";
import { DEV_MODULES, runStructuralStep } from "./developmentStructural.js";

/* Side-effect-free held-out evaluation (spec §30.2 checkpoints). Draws `count` fresh
 * points from its OWN gaussian stream `gh`, runs the circuit, and touches nothing else:
 * W is read-only here, no rule state exists in this scope, and the only shared mutation
 * is the circuit scratch buffers — which every consumer refills before reading (the
 * checkpoint-purity invariant test pins this end to end). Returns error rate and mean
 * continuous loss (pre-threshold), both on the same points. */
function evalHeldout(W, M, N, count, task, gh, edges) {
  const E = edges || buildEdges(M, N);
  let wrong = 0, loss = 0;
  for (let s = 0; s < count; s++) {
    const x1 = gh(), x2 = gh(), y = labelOf(task, x1, x2);
    const r = runCircuit(W, M, N, x1, x2, y, false, E);
    if (predOf(r.yhat) !== y) wrong++;
    loss += lossf(r.yhat, y);
  }
  return { err: wrong / count, loss: loss / count };
}

/* Fallback rng for needsRng rules when the caller supplies none (interactive page use):
 * deterministic within a session, distinct across lifetimes. Scientific runs must pass
 * opts.ruleRng from a named stream instead. */
let _fallbackSeed = 0x9E3779B9;
function fallbackRng() {
  _fallbackSeed = splitmix32(_fallbackSeed);
  return mkRng(_fallbackSeed);
}

/* Spec config blocks use snake_case; the registry uses camelCase. Manifests may use
 * either — unknown keys are an error, never silently ignored (spec §44 spirit). */
const PARAM_KEY_MAP = {
  decay_policy: "decayPolicy", weight_space: "weightSpace", theta_rate: "thetaRate",
  theta_init: "thetaInit", activity_mode: "activityMode", a_plus: "aPlus",
  a_minus: "aMinus", tau_plus: "tauPlus", tau_minus: "tauMinus",
  zero_lag_value: "zeroLag", amplitude_mode: "amplitudeMode",
  eligibility_basis: "basis", consume_fraction: "consumeFraction",
  eta: "eta", gamma: "gamma", lambda: "lambda", modulator: "modulator",
  persistence: "persistence", gate: "gate", signal: "signal",
  eta_inh: "etaInh", eta_inh_mult: "etaInhMult", gamma_inh_mult: "gammaInhMult",
  rho0: "rho0", rate_cap: "rateCap",
};
function normalizeRuleParams(rule, params) {
  if (!params) return null;
  const out = {};
  for (const [k, v] of Object.entries(params)) {
    const key = PARAM_KEY_MAP[k] || k;
    if (!(key in rule.defaults) && key !== "eta" && key !== "gamma") {
      throw new Error(`rule ${rule.id}: unknown parameter "${k}"`);
    }
    out[key] = v;
  }
  return out;
}

/* Normalize a manifest's development block: snake_case keys to camelCase against each
 * module's defaults; unknown modules or parameters are errors. Returns null when nothing
 * is enabled, so the rules-only hot path stays untouched. */
function snakeToCamel(k) { return k.replace(/_([a-z])/g, (_, c) => c.toUpperCase()); }
function normalizeDevCfgs(devCfgs) {
  if (!devCfgs) return null;
  const out = {};
  for (const [modId, raw] of Object.entries(devCfgs)) {
    const mod = DEV_MODULES[modId];
    if (!mod) throw new Error(`unknown development module: ${modId}`);
    if (raw && raw.enabled === false) continue;
    const cfg = { ...mod.defaults };
    for (const [k, v] of Object.entries(raw || {})) {
      if (k === "enabled") continue;
      const key = k in mod.defaults ? k : snakeToCamel(k);
      if (!(key in mod.defaults)) throw new Error(`module ${modId}: unknown parameter "${k}"`);
      cfg[key] = v;
    }
    out[modId] = cfg;
  }
  return Object.keys(out).length ? out : null;
}

const OPEN_SCHEDULE = Object.freeze({ etaMult: 1, competitionMult: 1, growthAllowed: true,
  pruningAllowed: true, structuralOpen: true });

/* Lifetime init with development (spec §1.5 + §22.1 order): mutable topology from the
 * genome; D6 exuberance BEFORE weight init (exuberant weights from the growth stream);
 * inherited W0 drawn by iterating the GENOME mask row-major — the same draw sequence as
 * initW, so enabling exuberance can never desync inherited weights across paired arms;
 * dev state allocated on the post-exuberance edge list; D3 budgets after weight init. */
function setupDev(cfgs, MGenome, N, gInit, streams, ruleState, rule, signedMask, daleSigns) {
  const topo = makeTopology(MGenome, N);
  const W = [];
  for (let i = 0; i < N; i++) W.push(new Array(N).fill(0));
  const dev = { state: null };
  const ctxDev = { N, topo, W, schedule: OPEN_SCHEDULE, sampleIndex: 0, steps: 0,
    streams,
    signedMask,
    daleSigns,
    resetEdge(i, j) {
      if (dev.state) resetEdgeState(dev.state, topo, i, j);
      const k = topo.edgeIndex[i * N + j];
      if (k >= 0) for (const nm of rule.perEdgeState ?? []) if (ruleState[nm]) ruleState[nm][k] = 0;
    } };
  const events = [];
  if (cfgs.exuberant_growth && DEV_MODULES.exuberant_growth.initStructure) {
    events.push(...(DEV_MODULES.exuberant_growth.initStructure(ctxDev, dev.state, cfgs.exuberant_growth) ?? []));
  }
  if (topo.dirty) rebuild(topo);
  const needs = new Set();
  for (const id of Object.keys(cfgs)) for (const f of DEV_MODULES[id].needs ?? []) needs.add(f);
  dev.state = allocDevState(topo, [...needs]);
  const WINIT = getWINIT();
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    if (MGenome[i][j] !== 0) W[i][j] = WINIT * Math.abs(gInit());
  }
  for (const [id, cfg] of Object.entries(cfgs)) {
    if (id !== "exuberant_growth" && DEV_MODULES[id].initState) DEV_MODULES[id].initState(ctxDev, dev.state, cfg);
  }
  const additive = ["homeostatic_scaling", "relative_target_competition", "axon_resource_budget"]
    .filter((id) => cfgs[id] && DEV_MODULES[id].computeAdditiveDelta)
    .map((id) => ({ id, mod: DEV_MODULES[id], cfg: cfgs[id] }));
  const projector = cfgs.axon_resource_budget &&
    ["hard", "soft_and_hard"].includes(cfgs.axon_resource_budget.mode)
    ? { mod: DEV_MODULES.axon_resource_budget, cfg: cfgs.axon_resource_budget } : null;
  const interval = cfgs.pruning_with_patience?.structuralInterval
    ?? cfgs.exuberant_growth?.structuralInterval ?? 5;
  const d7 = cfgs.critical_period ? { mod: DEV_MODULES.critical_period, cfg: cfgs.critical_period } : null;
  return { topo, W, cfgs, ctxDev, devState: dev.state, events, additive, projector, interval, d7 };
}

function trainWithRule(M, N, steps, eta, gam, clip, task, g, opts) {
  opts = opts || {};
  const rule = RULES[opts.ruleId];
  if (!rule) throw new Error(`unknown rule id: ${opts.ruleId}`);
  if (rule.needsOracleGrad && !rule.needsTrace) {
    throw new Error(`rule ${rule.id}: needsOracleGrad requires needsTrace`);
  }
  /* Precedence: explicit ruleParams (the sweep's per-rule tuned values) beat the
   * positional eta/gam (the UI sliders), which beat the rule defaults. The browser
   * never passes ruleParams, so its sliders always apply; a manifest that sets
   * rule.eta is never silently overridden. */
  const cfg = { ...rule.defaults, eta, gamma: gam, ...normalizeRuleParams(rule, opts.ruleParams) };

  const devCfgs = normalizeDevCfgs(opts.devCfgs);
  const state = {};   // rule state allocated below (setupDev needs the reference early)
  let devc = null, W, Mask = M;
  if (devCfgs) {
    const streams = opts.devStreams || {
      growth: fallbackRng(), growthGauss: mkGauss(fallbackRng()), takeover: fallbackRng(),
    };
    devc = setupDev(devCfgs, M, N, opts.gInit || g, streams, state, rule,
      opts.signedMask !== false, opts.daleSigns ?? null);
    W = devc.W;
    Mask = devc.topo.MLife;
  } else {
    W = opts.W || initW(M, N, opts.gInit || g);
  }
  const curve = opts.curve ? [] : null;
  let aS = 0, aN = 0, sgS = 0, sgN = 0, hb = 0, he = 0, mN = 0, lAcc = 0, lN = 0;
  const from = opts.measure ? Math.floor(steps * 0.05) : steps + 1;
  const every = opts.measure ? Math.max(1, Math.floor((steps - from) / 400)) : 1;

  let E = devc ? devc.topo.edges : buildEdges(M, N);
  let eI = E.eI, eJ = E.eJ, eM = E.eM, eN = E.n;
  let credit = new Float64Array(eN), decay = new Float64Array(eN);
  let devOut = devc ? new Float64Array(eN) : null;
  const ctx = { N, M: Mask, W, E, steps, sampleIndex: 0,
    rng: opts.ruleRng || (rule.needsRng ? fallbackRng() : null),
    oracleGrad: null };
  Object.assign(state, rule.initState ? rule.initState(ctx, cfg) : {});
  if (devc) { devc.ctxDev.steps = steps; }
  const circuitOpts = rule.circuitOpts || null;

  /* Rebind edge-indexed machinery after a structural change (prune/grow). Per-sample
   * buffers are zeroed each sample, so reallocation is free of information; persistent
   * per-edge state (dev EMAs, C9 eligibility) is carried by (i,j) remap. */
  const refreshEdges = () => {
    const oldEdges = E;
    rebuild(devc.topo);
    E = devc.topo.edges; eI = E.eI; eJ = E.eJ; eM = E.eM; eN = E.n;
    remapDevState(devc.devState, oldEdges, E, N);
    for (const nm of rule.perEdgeState ?? []) {
      if (state[nm]) state[nm] = remapEdgeBuffer(state[nm], oldEdges, E, N);
    }
    credit = new Float64Array(eN); decay = new Float64Array(eN); devOut = new Float64Array(eN);
    ctx.E = E;
  };

  /* Aggregate counters only; the per-sample DeltaResult records of spec §3.4/§35 are
   * emitted by the headless runner's hooks, not here — the interactive page has no use
   * for them and the hot path should not pay for their allocation. Denominators:
   * clippedSamples/rootAttempts/rootInjections/secondEventFractionSum are per sample
   * (out of `steps`); creditNonzeroSum is per MEASURED sample (out of
   * `measuredSamples`); edgeWrites/projectedToZero are per edge-write. */
  /* Spec §59.4 floor modes. The default (floorMode "clamp", wFloor 0) reduces the test
   * below to the original `w < 0 -> w = 0`, so every published arm is untouched; the
   * combined Frobenius clip above still runs BEFORE the floor either way. "soft_floor"
   * raises the absorbing barrier off zero so a synapse can recover; "reflect" bounces the
   * overshoot back up. All three keep W >= 0 and therefore respect plastic Dale. */
  const floorMode = opts.floorMode ?? "clamp";
  if (!["clamp", "soft_floor"].includes(floorMode)) {
    throw new Error(`unknown floorMode: ${floorMode}`);
  }
  const wFloor = opts.wFloor ?? 0;
  if (!(wFloor >= 0)) throw new Error(`wFloor must be >= 0, got ${wFloor}`);

  const diag = { clippedSamples: 0, projectedToZero: 0, edgeWrites: 0,
    projectedToZeroExc: 0, projectedToZeroInh: 0, projectedMass: 0,
    wMassExcSum: 0, wMassInhSum: 0,
    rootAttempts: 0, rootInjections: 0, secondEventFractionSum: 0,
    creditNonzeroSum: 0, oracleUndefined: 0, measuredSamples: 0 };

  for (let s = 0; s < steps; s++) {
    const x1 = g(), x2 = g(), y = labelOf(task, x1, x2);
    const measuring = s >= from && (s - from) % every === 0;
    const wantTrace = measuring || !!rule.needsTrace;
    const r = runCircuit(W, Mask, N, x1, x2, y, wantTrace, E, circuitOpts);
    lAcc += (predOf(r.yhat) === y) ? 1 : 0; lN++;
    if (curve && (s % Math.max(1, Math.floor(steps / 120)) === 0)) {
      curve.push({ s, l: lAcc / lN }); lAcc = 0; lN = 0;
    }

    let schedule = OPEN_SCHEDULE;
    if (devc) {
      if (devc.d7) {
        schedule = devc.d7.mod.scheduleFor(s / Math.max(1, steps - 1), devc.d7.cfg);
      }
      devc.ctxDev.schedule = schedule;
      devc.ctxDev.sampleIndex = s;
    }

    if (rule.needsOracleGrad) {
      ctx.oracleGrad = gradFromTrace(r, W, Mask, N, y);
      if (r.outTick < 1) diag.oracleUndefined++;
    }
    if (rule.observeTrace) rule.observeTrace(ctx, r, state, cfg);
    if (devc) observeShared(devc.ctxDev, r, devc.devState, devc.cfgs);
    credit.fill(0); decay.fill(0);
    rule.credit(ctx, r, state, cfg, credit, decay);
    if (devc) {
      if (schedule.etaMult !== 1) for (let k = 0; k < eN; k++) credit[k] *= schedule.etaMult;
      devOut.fill(0);
      for (const { mod, cfg: mcfg } of devc.additive) {
        mod.computeAdditiveDelta(devc.ctxDev, r, devc.devState, mcfg, devOut);
      }
    }

    diag.rootAttempts += r.rootInjectionAttempted ? 1 : 0;
    diag.rootInjections += r.rootInjected ? 1 : 0;
    { let fired = 0, twice = 0;
      for (let i = 0; i < N; i++) { if (r.cnt[i] > 0) { fired++; if (r.cnt[i] >= 2) twice++; } }
      diag.secondEventFractionSum += fired ? twice / fired : 0; }

    if (measuring) {
      const gr = ctx.oracleGrad || gradFromTrace(r, W, Mask, N, y);
      let d = 0, na = 0, nb = 0, agree = 0, both = 0, nz = 0;
      for (let k = 0; k < eN; k++) {
        const c = credit[k], gv = -gr[eI[k]][eJ[k]];
        d += c * gv; na += c * c; nb += gv * gv;
        if (c !== 0) nz++;
        if (c !== 0 && gv !== 0) { both++; if ((c > 0) === (gv > 0)) agree++; }
      }
      if (na >= 1e-18 && nb >= 1e-18) { aS += d / Math.sqrt(na * nb); aN++; }
      if (both > 0) { sgS += agree / both; sgN++; }
      diag.creditNonzeroSum += eN ? nz / eN : 0;
      let b = 0, e2 = 0;
      for (let i = 0; i < N; i++) { if (r.cnt[i] === 0) continue;
        if (r.last[i] === r.first[i]) b++; else e2++; }
      hb += b / N; he += e2 / N; mN++; diag.measuredSamples++;
    }

    /* ONE combined Frobenius clip over credit+decay(+developmental deltas), legacy
     * conventions exactly (spec §3.2: the clip covers the summed update, per component
     * norms are never clipped separately) */
    let nrm = 0;
    if (devOut) for (let k = 0; k < eN; k++) { const d2 = credit[k] + decay[k] + devOut[k]; nrm += d2 * d2; }
    else for (let k = 0; k < eN; k++) { const d2 = credit[k] + decay[k]; nrm += d2 * d2; }
    let scale = 1;
    if (!isFinite(nrm)) scale = 0;
    else if (clip > 0 && nrm > clip * clip) { scale = clip / Math.sqrt(nrm); diag.clippedSamples++; }
    for (let k = 0; k < eN; k++) {
      const i = eI[k], j = eJ[k], Wi = W[i];
        let w = Wi[j] + scale * (credit[k] + decay[k] + (devOut ? devOut[k] : 0));
      if (!isFinite(w)) w = 0;
      if (w < wFloor) {
        diag.projectedMass += wFloor - w;
        if (eM[k] < 0) diag.projectedToZeroInh++; else diag.projectedToZeroExc++;
        w = wFloor;
        diag.projectedToZero++;
      } else if (w > WCLIP) w = WCLIP;
      if (eM[k] < 0) diag.wMassInhSum += w; else diag.wMassExcSum += w;
      Wi[j] = w;
      diag.edgeWrites++;
    }
    if (rule.afterUpdate) rule.afterUpdate(ctx, r, state, cfg);
    if (devc) {
      if (devc.projector) devc.projector.mod.projectWeights(devc.ctxDev, devc.devState, devc.projector.cfg);
      if (schedule.structuralOpen && (s + 1) % devc.interval === 0) {
        const evs = runStructuralStep(devc.ctxDev, devc.devState, devc.cfgs) ?? [];
        for (const ev of evs) { if (ev.step === undefined) ev.step = s; devc.events.push(ev); }
        if (devc.topo.dirty) refreshEdges();
      }
    }
    ctx.sampleIndex++;
    /* opts.onCheckpoint(nSeen, W, topo|null): the runner's held-out evaluation hook,
     * fired after the update for sample counts listed in opts.checkpointAt (sorted).
     * topo carries the LIVE MLife/edges for developmental arms. The callback must be
     * side-effect-free w.r.t. W, rule state, topology, and the training streams. */
    if (opts.onCheckpoint && opts.checkpointAt && opts.checkpointAt.includes(s + 1)) {
      opts.onCheckpoint(s + 1, W, devc ? devc.topo : null);
    }
  }
  const out = { W, curve,
    align: aN ? aS / aN : null,
    signAgree: sgN ? sgS / sgN : null,
    hebb: mN ? hb / mN : 0, hetero: mN ? he / mN : 0,
    diag: { ...diag, steps } };
  if (devc) {
    out.topo = devc.topo;                 // adult structure: evaluate on topo.MLife
    out.events = devc.events;
    out.structure = topoStats(devc.topo);
  }
  return out;
}

/* The single dispatch point for the page and the runner.
 *   hsp_first_last                  -> the verbatim legacy train (signed W, ±WCLIP)
 *   hsp_first_last_legacy_projected -> legacy train + W>=0 floor (isolates projection)
 *   anything else                   -> the spec pipeline with that registry rule
 * Combining the exact-legacy arm with dev modules is rejected by the manifest validator
 * and never offered by the UI; this function stays a pure rule switch. */
function trainDispatch(ruleId, ruleParams, devCfgs) {
  if (!ruleId || ruleId === "hsp_first_last") return train;
  if (ruleId === "hsp_first_last_legacy_projected") return trainLegacyProjected;
  if (!RULES[ruleId]) throw new Error(`unknown rule id: ${ruleId}`);
  return (M, N, steps, eta, gam, clip, task, g, opts) =>
    trainWithRule(M, N, steps, eta, gam, clip, task, g,
      { ...(opts || {}), ruleId,
        ruleParams: ruleParams !== undefined ? ruleParams : opts && opts.ruleParams,
        devCfgs: devCfgs !== undefined ? devCfgs : opts && opts.devCfgs });
}

export { trainWithRule, trainDispatch, evalHeldout };
