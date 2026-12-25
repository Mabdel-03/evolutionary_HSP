/* E1/E2: rule x task-geometry co-evolution with a measured champion.
 *
 * The evolutionary loop is the Mode II loop of sweep/modes.mjs with the task family
 * replaced by a task SPEC (family, half-width, noise; sweep/e1/tasks.mjs) and the task
 * index standing where the family index stood in every stream context:
 *
 *   mask     (evoSeedIdx, taskIdx)                    initial population
 *   task     (evoSeedIdx, taskIdx, gen, k)            generation task k (k=99: held-out)
 *   weights  (evoSeedIdx, taskIdx, gen, member, k)    W0 per lifetime
 *   samples  (evoSeedIdx, taskIdx, gen, member, k)    training draws per lifetime
 *   heldout  (evoSeedIdx, taskIdx, gen, member, k)    fitness evaluation points
 *   rule     (evoSeedIdx, taskIdx, gen, member, k)    rule-private randomness
 *   mutation (evoSeedIdx, taskIdx, gen, childIdx)     parent pick + mutation ops
 *
 * With the published run seed and evo block, a spec that is the default of its family at
 * task index i replays stage1_mode2's family i bit-exactly (asserted by tests/e1.test.js
 * and by the aggregator). The extra measurements below draw from an independent stream
 * instance and cannot perturb that.
 *
 * Every per-generation context carries `gen`, and no stream is consumed across
 * generations, so the stream bundles are instantiated afresh each generation: mkStreams
 * caches every stream it ever hands out, and a 10,000-generation job would otherwise
 * exhaust the worker's heap near generation 3,000. The draws are bit-identical either way
 * (the E1 replay tests and the aggregator's reproduction check pin this).
 *
 * Measured on the champion every measured generation, on a fresh held-out task:
 *   hebb, hetero   the simulator's per-neuron readout: fired neurons whose update used a
 *                  single firing (last === first) vs a returning second signal, / N,
 *                  averaged over the measured samples
 *   n_one, n_two   the same split by event count (cnt == 1 vs cnt >= 2), / N
 *   align          cosine of the rule's pre-clip credit with the negative gradient
 *   sign_agree     share of edges where credit and negative gradient share a sign
 *   mass_zero/one/two  pre-clip |credit| summed over edges by the RECEIVER's event count,
 *                  over the measured samples; mass_share is the mean per-sample share of
 *                  two-event receivers, mass_n the samples with any mass
 *
 * E2 adds an input-excluded, tick-partitioned readout (tickPartition below). The two
 * inputs are loaded as their own first firing and count as Hebbian in every sample of the
 * readout above unless a synapse drives them again, and the root's injection reaches
 * other neurons only one tick later; so a neuron is classified by WHERE it sits and WHEN
 * it last fired: input, root, receiver whose last firing came strictly after the root's
 * injection (error-carrying), or any other firing receiver (coactivity). Credit mass is
 * split the same way by the receiving neuron of each edge.
 *
 * The per-neuron numbers come from the public train/trainWithRule entry points in
 * one-step calls: the rules E1 admits carry no cross-sample state, so a lifetime IS a
 * sequence of one-step lifetimes over the same W. The mass split re-runs each measured
 * sample's circuit from the same W and asks the rule for its credit. A full reference
 * lifetime, consumed from the main streams exactly as Mode II does, must agree with the
 * one-step lifetime's final W bit-exactly, and every measured generation asserts that. */
import { IN1, IN2, OUT, ROOT, WCLIP } from "../../src/core/constants.js";
import { setNONLIN } from "../../src/core/nonlin.js";
import { mkStreams } from "../../src/core/prng.js";
import { labelOf } from "../../src/core/tasks.js";
import { seedPop, agesFor, nAgesFor, ageAfter, mutateProt, cloneM } from "../../src/core/evolution.js";
import { density } from "../../src/core/probe.js";
import { buildEdges, runCircuit } from "../../src/core/circuit.js";
import { gradFromTrace, cosim } from "../../src/core/gradient.js";
import { initW } from "../../src/core/legacy.js";
import { predOf } from "../../src/core/loss.js";
import { trainWithRule, trainDispatch, evalHeldout } from "../../src/plasticity/pipeline.js";
import { RULES } from "../../src/plasticity/rules.js";
import { mkTaskSpec, normalizeSpec } from "./tasks.mjs";

export const LEGACY_IDS = ["hsp_first_last", "hsp_first_last_legacy_projected"];

/* ── rules local to this runner ────────────────────────────────────────────── */
/* C7s: the verbatim legacy update (signed W, +/-WCLIP clamp, Frobenius clip, interleaved
 * stream consumption) with the credit gated on cnt_i >= 2. By the circuit invariant
 * second == (cnt == 2 ? last : 0) this is exactly C7's credit in signed weight space, so
 * C6 - C7s isolates the one-firing (Hebbian) branch inside the family that learns. It is
 * implemented here, not in src/, so the pristine core and the shared pipeline stay as
 * they are. */
export const E1_LOCAL_RULES = {
  hsp_late_only_signed: { gate: "late_only", floor: false },
};
/* the checkpoint ablation family: own gate/floor per arm; no_one = late_only, no_two = early_only */
export const CHECKPOINT_ABLATION = {
  hsp_first_last: { gate: "none", floor: false },
  hsp_first_last_projected: { gate: "none", floor: true },
  hsp_late_only_signed: { gate: "late_only", floor: false },
};
function gateAllow(gate) {
  if (gate === "none") return null;
  if (gate === "late_only") return (cnt) => cnt >= 2;
  if (gate === "early_only") return (cnt) => cnt < 2;
  throw new Error(`trainLegacyGated: unknown gate ${gate}`);
}

/* A DELIBERATE near-duplicate of src/core/legacy.js train() (as legacyProjected.js is):
 * identical arithmetic, identical interleaved-g consumption, identical clipping. The two
 * changes are a credit gate on the receiver's firing count and an optional W >= 0 floor.
 * With gate "none" and floor false it must equal legacy train bit for bit, with gate
 * "none" and floor true it must equal trainLegacyProjected (tests/e2.test.js). */
export function trainLegacyGated(M, N, steps, eta, gam, clip, task, g, opts) {
  opts = opts || {};
  const allow = gateAllow(opts.gate || "none"), floor = !!opts.floor;
  const W = opts.W || initW(M, N, g);
  let aS = 0, aN = 0, hb = 0, he = 0, mN = 0;
  const from = opts.measure ? Math.floor(steps * 0.05) : steps + 1;
  const every = opts.measure ? Math.max(1, Math.floor((steps - from) / 400)) : 1;
  const E = buildEdges(M, N), eI = E.eI, eJ = E.eJ, eN = E.n;
  const cr = new Float64Array(N);   // the receiver factor: last_i, or 0 when the gate closes
  for (let s = 0; s < steps; s++) {
    const x1 = g(), x2 = g(), y = labelOf(task, x1, x2);
    const measuring = s >= from && (s - from) % every === 0;
    const r = runCircuit(W, M, N, x1, x2, y, measuring, E);
    for (let i = 0; i < N; i++) cr[i] = (allow === null || allow(r.cnt[i])) ? r.last[i] : 0;
    if (measuring) {
      const D = [];
      for (let i = 0; i < N; i++) {
        D.push(new Array(N).fill(0));
        for (let j = 0; j < N; j++) { if (M[i][j] === 0) continue; D[i][j] = cr[i] * r.first[j]; }
      }
      const a = cosim(D, gradFromTrace(r, W, M, N, y).map((q) => q.map((v) => -v)), N);
      if (a !== null) { aS += a; aN++; }
      let b = 0, e = 0;
      for (let i = 0; i < N; i++) { if (r.cnt[i] === 0) continue; if (r.last[i] === r.first[i]) b++; else e++; }
      hb += b / N; he += e / N; mN++;
    }
    let nrm = 0;
    for (let k = 0; k < eN; k++) { const i = eI[k], j = eJ[k]; const d = eta * (cr[i] * r.first[j]) - gam * W[i][j]; nrm += d * d; }
    let scale = 1;
    if (!isFinite(nrm)) scale = 0;
    else if (clip > 0 && nrm > clip * clip) scale = clip / Math.sqrt(nrm);
    for (let k = 0; k < eN; k++) {
      const i = eI[k], j = eJ[k], Wi = W[i];
      Wi[j] += scale * (eta * (cr[i] * r.first[j]) - gam * Wi[j]);
      if (!isFinite(Wi[j])) Wi[j] = 0;
      if (Wi[j] > WCLIP) Wi[j] = WCLIP;
      else if (floor) { if (Wi[j] < 0) Wi[j] = 0; }
      else if (Wi[j] < -WCLIP) Wi[j] = -WCLIP;
    }
  }
  return { W, curve: null, align: aN ? aS / aN : null, hebb: mN ? hb / mN : 0, hetero: mN ? he / mN : 0 };
}
const hasLocal = (rid) => Object.prototype.hasOwnProperty.call(E1_LOCAL_RULES, rid);
export const isLegacyLike = (rid) => LEGACY_IDS.includes(rid) || hasLocal(rid);
/** the legacy-family trainer for an arm id: verbatim legacy dispatch, or the gated copy */
export function legacyTrainFor(rid) {
  if (!hasLocal(rid)) return trainDispatch(rid);
  const L = E1_LOCAL_RULES[rid];
  return (M, N, steps, eta, gam, clip, task, g, opts) =>
    trainLegacyGated(M, N, steps, eta, gam, clip, task, g, { ...(opts || {}), gate: L.gate, floor: L.floor });
}
/** per-edge pre-clip credit of a legacy-family rule, for the mass split */
export function legacyCreditK(rid) {
  if (!hasLocal(rid)) return (eta, r, i, j) => eta * r.last[i] * r.first[j];
  const allow = gateAllow(E1_LOCAL_RULES[rid].gate);
  return (eta, r, i, j) => (allow === null || allow(r.cnt[i]) ? eta * r.last[i] * r.first[j] : 0);
}

/* the pipeline's snake_case -> camelCase parameter map (pipeline.js PARAM_KEY_MAP) */
const PARAM_KEYS = {
  decay_policy: "decayPolicy", weight_space: "weightSpace", theta_rate: "thetaRate",
  theta_init: "thetaInit", activity_mode: "activityMode", a_plus: "aPlus", a_minus: "aMinus",
  tau_plus: "tauPlus", tau_minus: "tauMinus", zero_lag_value: "zeroLag",
  amplitude_mode: "amplitudeMode", eligibility_basis: "basis", consume_fraction: "consumeFraction",
  eta_inh: "etaInh", eta_inh_mult: "etaInhMult", gamma_inh_mult: "gammaInhMult",
};

/* The rule's resolved config, with the pipeline's precedence: explicit params beat the
 * positional eta/gamma, which beat the rule defaults. */
export function ruleCfg(rule, eta, gam, params) {
  const cfg = { ...rule.defaults, eta, gamma: gam };
  for (const [k, v] of Object.entries(params || {})) {
    const key = PARAM_KEYS[k] || k;
    if (!(key in rule.defaults) && key !== "eta" && key !== "gamma") {
      throw new Error(`rule ${rule.id}: unknown parameter "${k}"`);
    }
    cfg[key] = v;
  }
  return cfg;
}

function nnz(M) {
  let c = 0;
  for (const row of M) for (const v of row) if (v !== 0) c++;
  return c;
}

/* first `n` draws from a, then b: the legacy arms' pairing adapter (sweep/modes.mjs) */
export function compositeGauss(n, a, b) {
  let left = n;
  return () => (left-- > 0 ? a() : b());
}

/* replays exactly the two draws of one training sample and refuses a third */
function replay2(x1, x2) {
  let k = 0;
  return () => {
    k++;
    if (k === 1) return x1;
    if (k === 2) return x2;
    throw new Error("E1: a one-step lifetime drew more than one sample");
  };
}

/* E1 admits the verbatim legacy arms, the local gated legacy rules, and registry rules
 * without cross-sample state or private randomness. BCM (theta), the eligibility rule
 * (traces) and the norm-matched random control (rng) are refused: a one-step lifetime is
 * not exact for them. */
export function assertE1Rule(rid) {
  if (isLegacyLike(rid)) return null;
  const rule = RULES[rid];
  if (!rule) throw new Error(`unknown rule id: ${rid}`);
  if (rule.initState || rule.observeTrace || rule.afterUpdate || rule.perEdgeState || rule.needsRng) {
    throw new Error(`E1: rule ${rid} carries cross-sample state or private randomness`);
  }
  return rule;
}

/* |credit| split by the receiver's event count. */
export function splitMass(credit, cnt, E) {
  let zero = 0, one = 0, two = 0;
  for (let k = 0; k < E.n; k++) {
    const c = Math.abs(credit[k]), n = cnt[E.eI[k]];
    if (n === 0) zero += c; else if (n === 1) one += c; else two += c;
  }
  return { zero, one, two };
}

/* Class of every neuron in one traced sample, written into cls:
 *   0 silent, 1 input, 2 root, 3 receiver whose last firing came STRICTLY after the root's
 *   injection tick (an injection at tick t reaches other neurons at t + 1, and most
 *   receiver firings in injected samples fall exactly on the injection tick), 4 any other
 *   firing receiver (coactivity, including twice-firing receivers with no injection).
 * Also counts the receivers' last === first split and the one-firing receivers whose only
 * firing came after the injection (label-bearing firings the legacy readout calls Hebbian). */
export function tickPartition(r, N, cls) {
  const inj = r.rootInjected, tInj = r.rootInjectionTick;
  let nIn = 0, nRoot = 0, nErr = 0, nCoact = 0, hebbX = 0, hetX = 0, rootFirst = 0;
  for (let i = 0; i < N; i++) {
    if (r.cnt[i] === 0) { cls[i] = 0; continue; }
    if (i === IN1 || i === IN2) { cls[i] = 1; nIn++; continue; }
    if (i === ROOT) { cls[i] = 2; nRoot++; continue; }
    const lastTick = r.cnt[i] >= 2 ? r.secondTick[i] : r.firstTick[i];
    if (inj && lastTick > tInj) { cls[i] = 3; nErr++; } else { cls[i] = 4; nCoact++; }
    if (r.last[i] === r.first[i]) hebbX++; else hetX++;
    if (r.cnt[i] === 1 && inj && r.firstTick[i] > tInj) rootFirst++;
  }
  return { nIn, nRoot, nErr, nCoact, hebbX, hetX, rootFirst };
}
/* |credit| split by the class of the RECEIVING neuron of each edge */
export function splitMassByClass(credit, cls, E) {
  const m = { in: 0, root: 0, err: 0, coact: 0, zero: 0 };
  for (let k = 0; k < E.n; k++) {
    const c = Math.abs(credit[k]);
    switch (cls[E.eI[k]]) {
      case 1: m.in += c; break;
      case 2: m.root += c; break;
      case 3: m.err += c; break;
      case 4: m.coact += c; break;
      default: m.zero += c;
    }
  }
  return m;
}
export function rootOutDeg(M, N) {
  let c = 0;
  for (let i = 0; i < N; i++) if (M[i][ROOT] !== 0) c++;
  return c;
}
export function hamming(A, B) {
  let d = 0;
  for (let i = 0; i < A.length; i++) for (let j = 0; j < A[i].length; j++) if (A[i][j] !== B[i][j]) d++;
  return d;
}

function ruleParamsOf(arm) {
  return Object.fromEntries(Object.entries(arm.rule).filter(([k, v]) => k !== "id" && v !== undefined));
}

/* One unmeasured lifetime, arithmetic and stream consumption identical to
 * sweep/modes.mjs runArmLifetime for an arm without developmental modules. */
export function plainLifetime(arm, sim, M, N, task, S, ctx) {
  const eta = arm.rule.eta ?? 0.05, gam = arm.rule.gamma ?? 0.01, clip = sim.update_clip ?? 5;
  const rid = arm.rule.id;
  const gW = S.gauss("weights", ...ctx), gS = S.gauss("samples", ...ctx);
  if (isLegacyLike(rid)) {
    return legacyTrainFor(rid)(M, N, sim.inner_steps, eta, gam, clip, task, compositeGauss(nnz(M), gW, gS)).W;
  }
  return trainWithRule(M, N, sim.inner_steps, eta, gam, clip, task, gS,
    { ruleId: rid, ruleParams: ruleParamsOf(arm), gInit: gW, ruleRng: S.uniform("rule", ...ctx),
      signedMask: !!sim.signed_mask }).W;
}

/* The champion's measured lifetime (see the header). S is the main stream instance,
 * consumed exactly as Mode II's champion re-measure consumes it; S2 an independent
 * instance at the same contexts for the one-step replica. */
export function measuredLifetime(arm, sim, M, N, task, S, S2, ctx) {
  const eta = arm.rule.eta ?? 0.05, gam = arm.rule.gamma ?? 0.01, clip = sim.update_clip ?? 5;
  const steps = sim.inner_steps, rid = arm.rule.id;
  const legacy = isLegacyLike(rid);
  const rule = assertE1Rule(rid);
  const ruleParams = ruleParamsOf(arm);
  const signedMask = !!sim.signed_mask;
  const E = buildEdges(M, N);

  const Wref = plainLifetime(arm, sim, M, N, task, S, ctx);

  const gW2 = S2.gauss("weights", ...ctx), gS2 = S2.gauss("samples", ...ctx), rr2 = S2.uniform("rule", ...ctx);
  const W = initW(M, N, gW2);
  const from = Math.floor(steps * 0.05), every = Math.max(1, Math.floor((steps - from) / 400));
  const trainFn = legacy ? legacyTrainFor(rid) : null;
  const creditK = legacy ? legacyCreditK(rid) : null;
  const cfg = rule ? ruleCfg(rule, eta, gam, ruleParams) : null;
  const rctx = rule ? { N, M, W, E, steps, sampleIndex: 0, rng: null, oracleGrad: null } : null;
  const circuitOpts = rule ? (rule.circuitOpts || null) : null;
  const credit = new Float64Array(E.n), decay = new Float64Array(E.n), cls = new Uint8Array(N);
  let hb = 0, he = 0, mN = 0, aS = 0, aN = 0, sgS = 0, sgN = 0, one = 0, two = 0;
  let mass0 = 0, mass1 = 0, mass2 = 0, shareS = 0, shareN = 0;
  let nIn = 0, nRoot = 0, nErr = 0, nCoact = 0, nHebbX = 0, nHetX = 0, nRootFirst = 0, injN = 0;
  let mIn = 0, mRoot = 0, mErr = 0, mCoact = 0, mZero = 0;
  for (let s = 0; s < steps; s++) {
    const x1 = gS2(), x2 = gS2(), y = labelOf(task, x1, x2);
    const measuring = s >= from && (s - from) % every === 0;
    if (measuring) {
      const r = runCircuit(W, M, N, x1, x2, y, true, E, circuitOpts);
      credit.fill(0); decay.fill(0);
      if (legacy) {
        for (let k = 0; k < E.n; k++) credit[k] = creditK(eta, r, E.eI[k], E.eJ[k]);
      } else {
        rctx.sampleIndex = s;
        if (rule.needsOracleGrad) rctx.oracleGrad = gradFromTrace(r, W, M, N, y);
        rule.credit(rctx, r, {}, cfg, credit, decay);
      }
      const m = splitMass(credit, r.cnt, E);
      mass0 += m.zero; mass1 += m.one; mass2 += m.two;
      if (m.one + m.two > 0) { shareS += m.two / (m.one + m.two); shareN++; }
      let c1 = 0, c2 = 0;
      for (let i = 0; i < N; i++) { if (r.cnt[i] === 1) c1++; else if (r.cnt[i] >= 2) c2++; }
      one += c1 / N; two += c2 / N;
      /* E2: the input-excluded, tick-partitioned readout */
      const p = tickPartition(r, N, cls);
      nIn += p.nIn / N; nRoot += p.nRoot / N; nErr += p.nErr / N; nCoact += p.nCoact / N;
      nHebbX += p.hebbX / N; nHetX += p.hetX / N; nRootFirst += p.rootFirst / N;
      if (r.rootInjected) injN++;
      const mc = splitMassByClass(credit, cls, E);
      mIn += mc.in; mRoot += mc.root; mErr += mc.err; mCoact += mc.coact; mZero += mc.zero;
    }
    const g1 = replay2(x1, x2);
    const res = legacy
      ? trainFn(M, N, 1, eta, gam, clip, task, g1, { W, measure: measuring })
      : trainWithRule(M, N, 1, eta, gam, clip, task, g1,
        { ruleId: rid, ruleParams, W, ruleRng: rr2, signedMask, measure: measuring });
    if (res.W !== W) throw new Error("E1: the one-step lifetime did not update W in place");
    if (measuring) {
      hb += res.hebb; he += res.hetero; mN++;
      if (res.align !== null && res.align !== undefined) { aS += res.align; aN++; }
      if (res.signAgree !== null && res.signAgree !== undefined) { sgS += res.signAgree; sgN++; }
    }
  }
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    if (W[i][j] !== Wref[i][j]) {
      throw new Error(`E1: one-step lifetime diverged from the full lifetime at W[${i}][${j}] (${rid})`);
    }
  }
  return { W,
    hebb: mN ? hb / mN : 0, hetero: mN ? he / mN : 0,
    n_one: mN ? one / mN : 0, n_two: mN ? two / mN : 0,
    align: aN ? aS / aN : null, sign_agree: sgN ? sgS / sgN : null,
    mass_zero: mass0, mass_one: mass1, mass_two: mass2,
    mass_share: shareN ? shareS / shareN : null, mass_n: shareN, measured: mN,
    n_in_fired: mN ? nIn / mN : 0, n_root_fired: mN ? nRoot / mN : 0,
    n_recv_err: mN ? nErr / mN : 0, n_recv_coact: mN ? nCoact / mN : 0,
    n_recv_hebb_excl: mN ? nHebbX / mN : 0, n_recv_het_excl: mN ? nHetX / mN : 0,
    n_recv_rootfirst: mN ? nRootFirst / mN : 0,
    root_inj_share: mN ? injN / mN : 0,
    mass_in: mIn, mass_root: mRoot, mass_recv_err: mErr, mass_recv_coact: mCoact, mass_recv_zero: mZero };
}

/* Checkpoint re-measurement of a champion mask: `draws` fresh lifetimes (fresh task, W0,
 * samples, 256 held-out points) from streams seeded rlSeed and addressed WITHOUT the arm,
 * so every rule is re-measured on identical draws. Contexts and draw order are those of
 * the replay tool (remeasure-worker.mjs); a fresh stream instance per draw is bit-identical
 * to one instance per job because every context carries the draw index. The 256-point
 * evaluation is evalHeldout's loop written out so that it can also record whether the
 * output ever fired, on the same rlheld draws.
 *
 * opts.ablate = {gate, floor}: retrain the same draws in the gated legacy family three
 * ways, own (the arm's own gate), no_one (late_only: one-firing credit zeroed) and no_two
 * (early_only: two-firing credit zeroed), each on its own fresh stream instance at the
 * same contexts (same task, W0, samples and held-out points as the own measurement). */
const HELD = 256;
const meanSd = (a) => {
  const mean = a.reduce((s, v) => s + v, 0) / a.length;
  const sd = Math.sqrt(a.reduce((s, v) => s + (v - mean) * (v - mean), 0) / (a.length - 1));
  return { mean, sd };
};
export function remeasureChampion(arm, sim, M, N, spec, rlSeed, ctx, draws, opts = {}) {
  spec = normalizeSpec(spec);
  const E = buildEdges(M, N);
  const evalW = (W, task, gh) => {
    let wrong = 0, fired = 0;
    for (let q = 0; q < HELD; q++) {
      const x1 = gh(), x2 = gh(), y = labelOf(task, x1, x2);
      const r = runCircuit(W, M, N, x1, x2, y, false, E);
      if (predOf(r.yhat) !== y) wrong++;
      if (r.outputFired) fired++;
    }
    return { acc: 1 - wrong / HELD, fired };
  };
  const accs = [], firedCounts = [];
  for (let k = 0; k < draws; k++) {
    const c = [...ctx, k];
    const SR = mkStreams(rlSeed);
    const task = mkTaskSpec(SR.uniform("rltask", ...c), spec);
    const W = plainLifetime(arm, sim, M, N, task, SR, c);
    const { acc, fired } = evalW(W, task, SR.gauss("rlheld", ...c));
    accs.push(acc); firedCounts.push(fired);
  }
  const all = meanSd(accs);
  const out = { k: accs.length, acc: all.mean, sd: all.sd, accs, fired_counts: firedCounts,
    fired_share: firedCounts.reduce((s, v) => s + v, 0) / (draws * HELD),
    silent_draws: firedCounts.filter((v) => v === 0).length };
  if (draws >= 16) { const m16 = meanSd(accs.slice(0, 16)); out.acc16 = m16.mean; out.sd16 = m16.sd; }
  if (opts.ablate) {
    const eta = arm.rule.eta ?? 0.05, gam = arm.rule.gamma ?? 0.01, clip = sim.update_clip ?? 5;
    const variants = { own: opts.ablate.gate, no_one: "late_only", no_two: "early_only" };
    out.ablation = { floor: !!opts.ablate.floor, own_gate: opts.ablate.gate };
    for (const [name, gate] of Object.entries(variants)) {
      const va = [], vf = [];
      for (let k = 0; k < draws; k++) {
        const c = [...ctx, k];
        const SV = mkStreams(rlSeed);
        const task = mkTaskSpec(SV.uniform("rltask", ...c), spec);
        const gW = SV.gauss("weights", ...c), gS = SV.gauss("samples", ...c);
        const W = trainLegacyGated(M, N, sim.inner_steps, eta, gam, clip, task,
          compositeGauss(nnz(M), gW, gS), { gate, floor: opts.ablate.floor }).W;
        const { acc, fired } = evalW(W, task, SV.gauss("rlheld", ...c));
        va.push(acc); vf.push(fired);
      }
      const ms = meanSd(va);
      out.ablation[name] = { acc: ms.mean, sd: ms.sd, accs: va,
        fired_share: vf.reduce((s, v) => s + v, 0) / (draws * HELD) };
    }
  }
  return out;
}

/* Population diagnostics at a checkpoint: how many distinct masks the population holds and
 * what share of members has an output that fires at all (one lifetime each on a shared
 * task, 64 held-out points), on streams that no other consumer addresses. */
function populationDiagnostics(pop, arm, sim, N, spec, rlSeed, ctx) {
  const SP = mkStreams(rlSeed);
  const task = mkTaskSpec(SP.uniform("popsil", ...ctx), spec);
  const seen = new Set();
  let firing = 0;
  for (let m = 0; m < pop.length; m++) {
    const M = pop[m].M;
    seen.add(M.map((row) => row.join("")).join("|"));
    const c = [...ctx, 1000 + m];
    const W = plainLifetime(arm, sim, M, N, task, SP, c);
    const E = buildEdges(M, N), gh = SP.gauss("popheld", ...c);
    for (let q = 0; q < 64; q++) {
      const x1 = gh(), x2 = gh();
      if (runCircuit(W, M, N, x1, x2, labelOf(task, x1, x2), false, E).outputFired) { firing++; break; }
    }
  }
  return { pop_distinct: seen.size, pop_fire_share: firing / pop.length };
}

export function runEvolutionE1({ runSeed, sim, evo, arm, evoSeedIdx, taskIdx, spec, generations,
  onGeneration, onChampion, measureAt, startGen = 0, population = null }) {
  setNONLIN(sim.nonlin ?? "relu");
  spec = normalizeSpec(spec);
  assertE1Rule(arm.rule.id);
  if (arm.development || arm.dale || arm.pipeline) {
    throw new Error(`E1: arm ${arm.arm_id} carries development/dale/pipeline options; E1 admits plain rules only`);
  }
  const N = sim.neurons, heldN = sim.heldout_examples;
  const cfg = { N, pop: evo.pop, initD: sim.initial_density, restarts: evo.restarts,
    steps: sim.inner_steps, opRate: evo.op_rate, alpha: evo.alpha ?? 0,
    signed: !!sim.signed_mask, neurons: false, maxN: N, dale: false };

  /* Continuation from a population snapshot (state/<jobId>.population.json) is exact: the
   * population is the whole loop-carried state and every stream is addressed by
   * generation, so a run resumed at startGen equals the straight run (tests/e2.test.js). */
  let mem = population
    ? population.map(({ M, A, An }) => ({ M: cloneM(M), A: A.map((row) => row.slice()), An: An.slice() }))
    : seedPop(N, cfg.pop, cfg.initD, cfg.signed, mkStreams(runSeed).uniform("mask", evoSeedIdx, taskIdx))
      .map((M) => ({ M, A: agesFor(N), An: nAgesFor(N) }));
  if (population && population.length !== cfg.pop) throw new Error(`E1: snapshot holds ${population.length} members, evo.pop is ${cfg.pop}`);

  let champRec = null;
  for (let gen = startGen; gen < generations; gen++) {
    const S = mkStreams(runSeed), S2 = mkStreams(runSeed);   // per generation: see the header
    const tasks = [];
    for (let k = 0; k < cfg.restarts; k++) {
      tasks.push(mkTaskSpec(S.uniform("task", evoSeedIdx, taskIdx, gen, k), spec));
    }
    const sc = [];
    for (let m = 0; m < mem.length; m++) {
      const rec = mem[m];
      let f = 0;
      for (let k = 0; k < cfg.restarts; k++) {
        const W = plainLifetime(arm, sim, rec.M, N, tasks[k], S, [evoSeedIdx, taskIdx, gen, m, k]);
        f += evalHeldout(W, rec.M, N, heldN, tasks[k],
          S.gauss("heldout", evoSeedIdx, taskIdx, gen, m, k)).err;
      }
      sc.push({ rec, fit: f / cfg.restarts });
    }
    sc.sort((a, b) => a.fit - b.fit);
    const champ = sc[0].rec;

    const base = { gen, champ_fit: sc[0].fit,
      mean_fit: sc.reduce((s, x) => s + x.fit, 0) / sc.length,
      dens: density(champ.M, N), fb: champ.M[OUT][ROOT], root_outdeg: rootOutDeg(champ.M, N) };
    if (!measureAt || measureAt(gen)) {
      const heldTask = mkTaskSpec(S.uniform("task", evoSeedIdx, taskIdx, gen, 99), spec);
      const meas = measuredLifetime(arm, sim, champ.M, N, heldTask, S, S2, [evoSeedIdx, taskIdx, gen, 99, 0]);
      const champErr = evalHeldout(meas.W, champ.M, N, 256, heldTask,
        S.gauss("heldout", evoSeedIdx, taskIdx, gen, 99, 0)).err;
      const { W: _W, measured: _m, ...fields } = meas;
      champRec = { ...base, champ_err: champErr, ...fields };
    } else {
      champRec = { ...base, measured: false };
    }
    if (onGeneration) onGeneration(champRec);
    /* Read-only hook on the generation's champion mask and the evaluated population, for
     * checkpoint re-measurement (sweep/e1/remeasure-worker.mjs, executeE1Job). It must
     * not mutate them and must not draw from S or S2: every stream it needs comes from
     * its own independent instances. */
    if (onChampion) onChampion(gen, champ.M, mem);

    const next = [{ M: cloneM(champ.M), A: ageAfter(champ.M, champ.M, champ.A),
      An: champ.An.map((v) => v + 1) }];
    let childIdx = 0;
    while (next.length < cfg.pop) {
      const mut = S.uniform("mutation", evoSeedIdx, taskIdx, gen, childIdx++);
      const p = sc[Math.floor(mut() * Math.min(3, sc.length))].rec;
      const M = cloneM(p.M), A = p.A.map((row) => row.slice()), An = p.An.slice();
      mutateProt(M, A, cfg, mut, An, null);
      next.push({ M, A: ageAfter(p.M, M, A), An: An.map((v) => (v < 0 ? 0 : v + 1)) });
    }
    mem = next;
  }
  return { championMask: mem[0].M, last: champRec,
    population: mem.map(({ M, A, An }) => ({ M, A, An })) };
}

/** The logging schedule of a manifest: dense below generation_log_dense_until, then every
 * generation_log_stride, plus the last generation. Without the E2 keys this is E1's rule. */
export function logSchedule(sw) {
  const G = sw.generations, dense = sw.generation_log_dense_until ?? 0, stride = sw.generation_log_stride ?? 1;
  return (g) => g < dense || g % stride === 0 || g === G - 1;
}

/** Execute one E1/E2 job (arm x task spec x evo seed), streaming generation rows.
 * out: { writeRow, writeChampion, writeRelearn?, writeState? } */
export function executeE1Job(job, manifest, out) {
  const sim = manifest.simulation, sw = manifest.sweep, N = sim.neurons;
  const G = sw.generations, logged = logSchedule(sw);
  const spec = normalizeSpec(job.spec);
  const head = { config_hash: job.configHash, arm_id: job.armId, rule_id: job.arm.rule.id,
    evo_seed: job.evoSeedIdx, task: spec.label, family: spec.family, task_idx: job.taskIdx };
  const rl = sw.relearn ? { checkpoints: sw.relearn.checkpoints.filter((g) => g < G),
    draws: sw.relearn.draws, seed_offset: sw.relearn.seed_offset } : null;
  const ck = new Set(rl ? rl.checkpoints : []);
  for (const g of ck) if (!logged(g)) throw new Error(`E2: checkpoint ${g} is not a logged generation`);
  if (rl && !ck.has(G - 1)) throw new Error(`E2: the last generation ${G - 1} must be a checkpoint`);
  const rlSeed = rl ? (manifest.experiment.seed + rl.seed_offset) >>> 0 : 0;
  const ablate = CHECKPOINT_ABLATION[job.arm.rule.id] || null;
  const points = [];
  let prevCk = null, ref199 = null;
  const { championMask, last, population } = runEvolutionE1({
    runSeed: manifest.experiment.seed, sim, evo: sw.evo, arm: job.arm,
    evoSeedIdx: job.evoSeedIdx, taskIdx: job.taskIdx, spec, generations: G,
    measureAt: logged,
    onGeneration: (rec) => {
      if (!logged(rec.gen)) return;
      if (!Number.isFinite(rec.champ_err) || !Number.isFinite(rec.hebb)) {
        throw new Error(`E2: logged generation ${rec.gen} was not measured`);
      }
      out.writeRow({ ...head, ...rec });
    },
    onChampion: (gen, M, pop) => {
      if (gen === 199) ref199 = cloneM(M);
      if (!ck.has(gen)) return;
      const ctx = [job.evoSeedIdx, job.taskIdx, gen];
      const m = remeasureChampion(job.arm, sim, M, N, spec, rlSeed, ctx, rl.draws, { ablate });
      const diag = populationDiagnostics(pop, job.arm, sim, N, spec, rlSeed, ctx);
      const rec = { gen, acc: m.acc, sd: m.sd, k: m.k, fired_share: m.fired_share, silent_draws: m.silent_draws,
        hamming_prev: prevCk ? hamming(M, prevCk) : null,
        hamming_200: ref199 && gen > 199 ? hamming(M, ref199) : null,
        ...diag };
      if (m.acc16 !== undefined) { rec.acc16 = m.acc16; rec.sd16 = m.sd16; }
      if (m.ablation) rec.ablation = Object.fromEntries(Object.entries(m.ablation)
        .map(([k, v]) => [k, v && typeof v === "object" ? { acc: v.acc, sd: v.sd, fired_share: v.fired_share } : v]));
      points.push(rec);
      prevCk = cloneM(M);
    },
  });
  out.writeChampion({ ...head, spec, final_champ_err: last.champ_err, final_gen: last.gen,
    M: championMask, fb: last.fb });
  if (rl && out.writeRelearn) {
    out.writeRelearn({ job_id: job.jobId, arm_id: job.armId, task: spec.label, task_idx: job.taskIdx,
      evo_seed: job.evoSeedIdx, config_hash: job.configHash, draws: rl.draws,
      seed_offset: rl.seed_offset, inline: true, checkpoints: points });
  }
  if (out.writeState) out.writeState({ job_id: job.jobId, generations: G, population });
  return G;
}
