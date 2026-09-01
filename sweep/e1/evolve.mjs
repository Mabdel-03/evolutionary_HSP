/* E1: rule x task-geometry co-evolution with a measured champion.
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
 * Measured on the champion every generation, on a fresh held-out task:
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
 * The per-neuron numbers come from the public train/trainWithRule entry points in
 * one-step calls: the rules E1 admits carry no cross-sample state, so a lifetime IS a
 * sequence of one-step lifetimes over the same W. The mass split re-runs each measured
 * sample's circuit from the same W and asks the rule for its credit. A full reference
 * lifetime, consumed from the main streams exactly as Mode II does, must agree with the
 * one-step lifetime's final W bit-exactly, and every generation asserts that it does. */
import { OUT, ROOT } from "../../src/core/constants.js";
import { setNONLIN } from "../../src/core/nonlin.js";
import { mkStreams } from "../../src/core/prng.js";
import { labelOf } from "../../src/core/tasks.js";
import { seedPop, agesFor, nAgesFor, ageAfter, mutateProt, cloneM } from "../../src/core/evolution.js";
import { density } from "../../src/core/probe.js";
import { buildEdges, runCircuit } from "../../src/core/circuit.js";
import { gradFromTrace } from "../../src/core/gradient.js";
import { initW } from "../../src/core/legacy.js";
import { trainWithRule, trainDispatch, evalHeldout } from "../../src/plasticity/pipeline.js";
import { RULES } from "../../src/plasticity/rules.js";
import { mkTaskSpec, normalizeSpec } from "./tasks.mjs";

export const LEGACY_IDS = ["hsp_first_last", "hsp_first_last_legacy_projected"];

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

/* E1 admits the verbatim legacy arms and registry rules without cross-sample state or
 * private randomness. BCM (theta), the eligibility rule (traces) and the norm-matched
 * random control (rng) are refused: a one-step lifetime is not exact for them. */
export function assertE1Rule(rid) {
  if (LEGACY_IDS.includes(rid)) return null;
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

function ruleParamsOf(arm) {
  return Object.fromEntries(Object.entries(arm.rule).filter(([k, v]) => k !== "id" && v !== undefined));
}

/* One unmeasured lifetime, arithmetic and stream consumption identical to
 * sweep/modes.mjs runArmLifetime for an arm without developmental modules. */
export function plainLifetime(arm, sim, M, N, task, S, ctx) {
  const eta = arm.rule.eta ?? 0.05, gam = arm.rule.gamma ?? 0.01, clip = sim.update_clip ?? 5;
  const rid = arm.rule.id;
  const gW = S.gauss("weights", ...ctx), gS = S.gauss("samples", ...ctx);
  if (LEGACY_IDS.includes(rid)) {
    return trainDispatch(rid)(M, N, sim.inner_steps, eta, gam, clip, task, compositeGauss(nnz(M), gW, gS)).W;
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
  const legacy = LEGACY_IDS.includes(rid);
  const rule = assertE1Rule(rid);
  const ruleParams = ruleParamsOf(arm);
  const signedMask = !!sim.signed_mask;
  const E = buildEdges(M, N);

  const Wref = plainLifetime(arm, sim, M, N, task, S, ctx);

  const gW2 = S2.gauss("weights", ...ctx), gS2 = S2.gauss("samples", ...ctx), rr2 = S2.uniform("rule", ...ctx);
  const W = initW(M, N, gW2);
  const from = Math.floor(steps * 0.05), every = Math.max(1, Math.floor((steps - from) / 400));
  const trainFn = legacy ? trainDispatch(rid) : null;
  const cfg = rule ? ruleCfg(rule, eta, gam, ruleParams) : null;
  const rctx = rule ? { N, M, W, E, steps, sampleIndex: 0, rng: null, oracleGrad: null } : null;
  const circuitOpts = rule ? (rule.circuitOpts || null) : null;
  const credit = new Float64Array(E.n), decay = new Float64Array(E.n);
  let hb = 0, he = 0, mN = 0, aS = 0, aN = 0, sgS = 0, sgN = 0, one = 0, two = 0;
  let mass0 = 0, mass1 = 0, mass2 = 0, shareS = 0, shareN = 0;
  for (let s = 0; s < steps; s++) {
    const x1 = gS2(), x2 = gS2(), y = labelOf(task, x1, x2);
    const measuring = s >= from && (s - from) % every === 0;
    if (measuring) {
      const r = runCircuit(W, M, N, x1, x2, y, true, E, circuitOpts);
      credit.fill(0); decay.fill(0);
      if (legacy) {
        for (let k = 0; k < E.n; k++) credit[k] = eta * r.last[E.eI[k]] * r.first[E.eJ[k]];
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
    mass_share: shareN ? shareS / shareN : null, mass_n: shareN, measured: mN };
}

export function runEvolutionE1({ runSeed, sim, evo, arm, evoSeedIdx, taskIdx, spec, generations,
  onGeneration, onChampion }) {
  setNONLIN(sim.nonlin ?? "relu");
  spec = normalizeSpec(spec);
  assertE1Rule(arm.rule.id);
  if (arm.development || arm.dale || arm.pipeline) {
    throw new Error(`E1: arm ${arm.arm_id} carries development/dale/pipeline options; E1 admits plain rules only`);
  }
  const N = sim.neurons, heldN = sim.heldout_examples;
  const S = mkStreams(runSeed), S2 = mkStreams(runSeed);
  const cfg = { N, pop: evo.pop, initD: sim.initial_density, restarts: evo.restarts,
    steps: sim.inner_steps, opRate: evo.op_rate, alpha: evo.alpha ?? 0,
    signed: !!sim.signed_mask, neurons: false, maxN: N, dale: false };

  let mem = seedPop(N, cfg.pop, cfg.initD, cfg.signed, S.uniform("mask", evoSeedIdx, taskIdx))
    .map((M) => ({ M, A: agesFor(N), An: nAgesFor(N) }));

  let champRec = null;
  for (let gen = 0; gen < generations; gen++) {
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

    const heldTask = mkTaskSpec(S.uniform("task", evoSeedIdx, taskIdx, gen, 99), spec);
    const meas = measuredLifetime(arm, sim, champ.M, N, heldTask, S, S2, [evoSeedIdx, taskIdx, gen, 99, 0]);
    const champErr = evalHeldout(meas.W, champ.M, N, 256, heldTask,
      S.gauss("heldout", evoSeedIdx, taskIdx, gen, 99, 0)).err;
    champRec = { gen, champ_fit: sc[0].fit, champ_err: champErr,
      mean_fit: sc.reduce((s, x) => s + x.fit, 0) / sc.length,
      dens: density(champ.M, N), fb: champ.M[OUT][ROOT],
      hebb: meas.hebb, hetero: meas.hetero, n_one: meas.n_one, n_two: meas.n_two,
      align: meas.align, sign_agree: meas.sign_agree,
      mass_zero: meas.mass_zero, mass_one: meas.mass_one, mass_two: meas.mass_two,
      mass_share: meas.mass_share, mass_n: meas.mass_n };
    if (onGeneration) onGeneration(champRec);
    /* Read-only hook on the generation's champion mask, for replay-based re-measurement
     * (sweep/e1/remeasure.mjs). It must not mutate M and must not draw from S or S2:
     * every stream it needs comes from its own independent instances. */
    if (onChampion) onChampion(gen, champ.M);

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
  return { championMask: mem[0].M, last: champRec, streamCounts: S.counts() };
}

/** Execute one E1 job (arm x task spec x evo seed), streaming generation rows. */
export function executeE1Job(job, manifest, writeRow, writeChampion) {
  const sim = manifest.simulation, sw = manifest.sweep;
  const stride = sw.generation_log_stride ?? 1;
  const spec = normalizeSpec(job.spec);
  const head = { config_hash: job.configHash, arm_id: job.armId, rule_id: job.arm.rule.id,
    evo_seed: job.evoSeedIdx, task: spec.label, family: spec.family, task_idx: job.taskIdx };
  const { championMask, last } = runEvolutionE1({
    runSeed: manifest.experiment.seed, sim, evo: sw.evo, arm: job.arm,
    evoSeedIdx: job.evoSeedIdx, taskIdx: job.taskIdx, spec, generations: sw.generations,
    onGeneration: (rec) => {
      if (rec.gen % stride === 0 || rec.gen === sw.generations - 1) writeRow({ ...head, ...rec });
    },
  });
  writeChampion({ ...head, spec, final_champ_err: last.champ_err, final_gen: last.gen,
    M: championMask, fb: last.fb });
  return sw.generations;
}
