/* Mode I driver: fixed-mask learner comparison (spec §45).
 *
 * Paired randomness (spec §28): every lifetime is addressed by (maskIdx, seedIdx,
 * taskIdx) and draws from named counter-based streams whose sequences depend only on
 * that address — so every arm sees bit-identical masks, tasks, W0 draws, training
 * samples, and held-out points. Stream contexts:
 *
 *   mask     (maskIdx)                        seedPop uniform draws
 *   task     (taskIdx, familyIdx)             mkTask uniform draws
 *   weights  (maskIdx, seedIdx)               W0 gaussians (nnz(M) draws)
 *   samples  (taskIdx, seedIdx)               training-sample gaussians
 *   heldout  (taskIdx, seedIdx, ckptIdx)      held-out gaussians per checkpoint
 *   rule     (maskIdx, seedIdx, taskIdx)      rule-private randomness (random control)
 *   dale     (maskIdx)                        per-neuron E/I types, Dale arms only
 *
 * The exact-legacy arms run the verbatim legacy train() arithmetic, fed the SAME named
 * streams through a composite gaussian (first nnz(M) draws = weights stream, then the
 * samples stream) — this preserves pairing with the pipeline arms while keeping the
 * legacy code path untouched. Their held-out checkpoints come from chunked train()
 * calls (weights carry across chunks; the rule is stateless); alignment comes from a
 * measured full replicate over identical streams, whose final W must (and is asserted
 * to) equal the chunked run's bit-exactly.
 */
import { OUT, ROOT } from "../src/core/constants.js";
import { setNONLIN } from "../src/core/nonlin.js";
import { mkStreams } from "../src/core/prng.js";
import { mkTask, labelOf } from "../src/core/tasks.js";
import { seedPop, agesFor, nAgesFor, ageAfter, mutateProt, cloneM, daleProject,
  daleSignsFrom } from "../src/core/evolution.js";
import { daleCfgFor, daleSignVector, assertDale, columnsUniform, excitatoryFraction }
  from "./dale.mjs";
import { density } from "../src/core/probe.js";
import { buildEdges, runCircuit } from "../src/core/circuit.js";
import { trainDispatch, trainWithRule, evalHeldout } from "../src/plasticity/pipeline.js";

const LEGACY_IDS = ["hsp_first_last", "hsp_first_last_legacy_projected"];

function nnz(M) {
  let c = 0;
  for (const row of M) for (const v of row) if (v !== 0) c++;
  return c;
}

/* first `n` draws from a, then b — the legacy-arm pairing adapter */
function compositeGauss(n, a, b) {
  let left = n;
  return () => (left-- > 0 ? a() : b());
}

/* Dale-project a genome in place and return its type vector, or null when Dale is off.
 * daleProject only rewrites the SIGNS of already-live cells, so nnz(M) is unchanged and
 * every downstream draw (W0 gaussians, the legacy compositeGauss adapter) stays paired
 * with the corresponding non-Dale run — Dale and free-sign arms in the SAME manifest share
 * mask support bit-exactly and differ only in the sign pattern.
 *
 * `random` draws independent per-neuron types (signsFor semantics, the page's own Dale
 * mode); `project_majority` instead takes the closest Dale-legal genome to this exact
 * free-sign mask and consumes no randomness. They answer different counterfactuals. */
function applyDale(dale, M, N, r) {
  if (!dale) return null;
  const S = dale.init === "project_majority"
    ? daleSignsFrom(M, N)
    : daleSignVector(N, r, dale.excFrac);
  daleProject(M, S);
  return S;
}

/* Per-synapse credit classification on a trained circuit (spec §35).
 *
 * The legacy-family credit for edge (i,j) is eta * last_i * first_j, so what the update
 * IS depends entirely on what the receiver did on that sample:
 *   silent   cnt=0, first=last=0, the update is identically zero
 *   hebbian  cnt=1, last==first, credit = eta * y_i * x_j, pure coactivity, no error term
 *   hetero   cnt=2, credit carries the receiver's SECOND firing
 * Two firings is necessary for an error-carrying update but not sufficient: the second
 * firing also has to arrive after the root injected the error, which `afterRoot` counts.
 * That distinction is the whole question the HSP family is about, so it is reported
 * separately rather than folded into the heterosynaptic share.
 *
 * Side-effect-free: W and the topology are read only, the samples come from a dedicated
 * stream, and runCircuit's untraced scratch buffers are refilled by every later consumer.
 * Cost is `count` circuit runs against the ~pop*restarts*steps of a generation, so under a
 * few percent. */
function creditClasses(W, M, N, task, gp, count, edges) {
  const E = edges || buildEdges(M, N);
  let live = 0, silent = 0, hebb = 0, hetero = 0, afterRoot = 0, nz = 0, nzHebb = 0;
  for (let s = 0; s < count; s++) {
    const x1 = gp(), x2 = gp(), y = labelOf(task, x1, x2);
    const r = runCircuit(W, M, N, x1, x2, y, false, E);
    for (let k = 0; k < E.n; k++) {
      const i = E.eI[k], j = E.eJ[k];
      live++;
      const moving = r.first[j] !== 0 && r.last[i] !== 0;
      if (moving) nz++;
      if (r.cnt[i] === 0) { silent++; continue; }
      if (r.cnt[i] === 1) { hebb++; if (moving) nzHebb++; continue; }
      hetero++;
      if (r.rootInjected && r.secondTick[i] >= r.rootInjectionTick) afterRoot++;
    }
  }
  if (!live) return null;
  return {
    cc_silent: silent / live, cc_hebb: hebb / live, cc_hetero: hetero / live,
    /* of the updates that actually move a weight, the Hebbian share */
    cc_hebb_moving: nz ? nzHebb / nz : null,
    /* of the heterosynaptic updates, the share that could carry error at all */
    cc_after_root: hetero ? afterRoot / hetero : null,
  };
}

/* Per-arm pipeline options (spec §59.4 floor modes). Absent on every published arm, and
 * the defaults reproduce the current apply loop exactly. */
function pipelineOpts(arm) {
  const p = arm.pipeline;
  if (!p) return null;
  return { floorMode: p.floor_mode ?? p.floorMode, wFloor: p.w_floor ?? p.wFloor };
}

export function runLifetimeModeI({ runSeed, sim, arm, maskIdx, seedIdx, taskIdx, family,
  familyIdx, checkpoints, logEvents }) {
  setNONLIN(sim.nonlin ?? "relu");
  const N = sim.neurons, steps = sim.inner_steps, heldN = sim.heldout_examples;
  const eta = arm.rule.eta ?? 0.05, gam = arm.rule.gamma ?? 0.01, clip = sim.update_clip ?? 5;
  const rid = arm.rule.id;

  const S = mkStreams(runSeed);
  const M = seedPop(N, 1, sim.initial_density, !!sim.signed_mask,
    S.uniform("mask", maskIdx))[0];
  /* Types are addressed by maskIdx alone, matching how the mask itself is addressed, so
   * every seed on a mask shares its neuron types. */
  const dale = daleCfgFor(arm, sim);
  const daleSigns = applyDale(dale, M, N, S.uniform("dale", maskIdx));
  if (dale) assertDale(M, daleSigns, `modeI mask ${maskIdx}`);
  const task = mkTask(S.uniform("task", taskIdx, familyIdx), family);
  const E = buildEdges(M, N);
  const edges = nnz(M);

  const ckRecords = [];
  const heldoutFor = (ckptIdx) => S.gauss("heldout", taskIdx, seedIdx, ckptIdx);
  const t0 = process.hrtime.bigint();
  let align = null, signAgree = null, hebb = 0, hetero = 0, diag = null, W = null;
  let structuralSummary = null;

  if (LEGACY_IDS.includes(rid)) {
    const trainFn = trainDispatch(rid);
    // chunked run for checkpoints
    const g1 = compositeGauss(edges,
      S.gauss("weights", maskIdx, seedIdx), S.gauss("samples", taskIdx, seedIdx));
    let done = 0;
    let res = null;
    for (let c = 0; c < checkpoints.length; c++) {
      const target = checkpoints[c];
      res = trainFn(M, N, target - done, eta, gam, clip, task, g1,
        res ? { W: res.W } : {});
      done = target;
      const { err, loss } = evalHeldout(res.W, M, N, heldN, task, heldoutFor(c), E);
      ckRecords.push({ n: target, err, loss });
    }
    W = res.W;
    // measured full replicate on identical fresh streams, for alignment stats
    const S2 = mkStreams(runSeed);
    const g2 = compositeGauss(edges,
      S2.gauss("weights", maskIdx, seedIdx), S2.gauss("samples", taskIdx, seedIdx));
    const rep = trainFn(M, N, steps, eta, gam, clip, task, g2, { measure: true });
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      if (rep.W[i][j] !== W[i][j]) {
        throw new Error(`legacy chunked/full divergence at W[${i}][${j}] (${rid})`);
      }
    }
    align = rep.align; hebb = rep.hebb; hetero = rep.hetero;
  } else {
    const ruleParams = Object.fromEntries(Object.entries(arm.rule)
      .filter(([k, v]) => k !== "id" && v !== undefined));
    const res = trainWithRule(M, N, steps, eta, gam, clip, task,
      S.gauss("samples", taskIdx, seedIdx), {
        ruleId: rid,
        ruleParams,                    // explicit manifest values win over positional
        gInit: S.gauss("weights", maskIdx, seedIdx),
        ruleRng: S.uniform("rule", maskIdx, seedIdx, taskIdx),
        devCfgs: arm.development,
        devStreams: {
          growth: S.uniform("growth", maskIdx, seedIdx, taskIdx),
          growthGauss: S.gauss("growth", maskIdx, seedIdx, taskIdx, 1),
          takeover: S.uniform("takeover", maskIdx, seedIdx, taskIdx),
        },
        signedMask: !!sim.signed_mask,
        daleSigns,
        ...(pipelineOpts(arm) ?? {}),
        measure: true,
        checkpointAt: checkpoints.slice(0, -1),
        onCheckpoint: (n, Wnow, topoNow) => {
          const c = checkpoints.indexOf(n);
          const Mnow = topoNow ? topoNow.MLife : M;
          const Enow = topoNow ? topoNow.edges : E;
          const { err, loss } = evalHeldout(Wnow, Mnow, N, heldN, task, heldoutFor(c), Enow);
          ckRecords.push({ n, err, loss });
        },
      });
    W = res.W;
    const Madult = res.topo ? res.topo.MLife : M;
    const Eadult = res.topo ? res.topo.edges : E;
    const c = checkpoints.length - 1;
    const { err, loss } = evalHeldout(W, Madult, N, heldN, task, heldoutFor(c), Eadult);
    ckRecords.push({ n: steps, err, loss });
    align = res.align; signAgree = res.signAgree; hebb = res.hebb; hetero = res.hetero;
    diag = res.diag;
    if (res.events) {
      structuralSummary = { events: res.events.length,
        byType: res.events.reduce((m, e) => (m[e.type] = (m[e.type] ?? 0) + 1, m), {}),
        adult: res.structure };
      /* full event records (incl. §20.8 causal snapshot histories) and the adult edge
       * set, for the §36 developmental diagnostics — opt-in per manifest, dev arms only */
      if (logEvents) {
        structuralSummary.eventLog = res.events;
        const adult = [];
        for (let i = 0; i < N; i++) for (let j = 0; j < N; j++)
          if (res.topo.MLife[i][j] !== 0) adult.push([i, j]);
        structuralSummary.adultEdges = adult;
      }
    }
  }

  let minW = Infinity, maxW = -Infinity, sumW = 0;
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) if (M[i][j] !== 0) {
    const w = W[i][j];
    if (w < minW) minW = w;
    if (w > maxW) maxW = w;
    sumW += Math.abs(w);
  }

  return {
    arm_id: arm.arm_id, rule_id: rid,
    mask_idx: maskIdx, seed_idx: seedIdx, task_idx: taskIdx, family,
    edges, checkpoints: ckRecords,
    final_err: ckRecords[ckRecords.length - 1].err,
    final_loss: ckRecords[ckRecords.length - 1].loss,
    align, sign_agree: signAgree, hebb, hetero, diag,
    /* cols_uniform is computed for Dale AND free-sign arms: on a Dale arm it is the
     * enforcement check, on a free-sign arm it is what proves the contrast is not
     * vacuous (a free-sign genome that happened to be column-uniform would make the
     * comparison meaningless). */
    dale: !!dale, dale_signs: daleSigns, exc_frac: excitatoryFraction(M),
    cols_uniform: columnsUniform(M).ok,
    structural: structuralSummary,
    w_min: minW, w_max: maxW, w_mass: sumW,
    stream_counts: S.counts(),
    wall_us: Number(process.hrtime.bigint() - t0) / 1000,
  };
}

/* One arm-appropriate lifetime: legacy arms run the verbatim legacy train() fed the
 * named streams through the composite adapter; pipeline arms run trainWithRule (with
 * developmental modules when the arm declares them). Returns {W, M} where M is the
 * ADULT mask (MLife when structural development ran, else the genome) — fitness must
 * evaluate the adult (spec §1.5). */
function runArmLifetime(arm, sim, M, N, task, { gW, gS, ruleRng, devStreams, daleSigns }) {
  const eta = arm.rule.eta ?? 0.05, gam = arm.rule.gamma ?? 0.01, clip = sim.update_clip ?? 5;
  const rid = arm.rule.id;
  if (LEGACY_IDS.includes(rid)) {
    const g = compositeGauss(nnz(M), gW, gS);
    return { W: trainDispatch(rid)(M, N, sim.inner_steps, eta, gam, clip, task, g).W, M };
  }
  const ruleParams = Object.fromEntries(Object.entries(arm.rule)
    .filter(([k, v]) => k !== "id" && v !== undefined));
  const res = trainWithRule(M, N, sim.inner_steps, eta, gam, clip, task, gS,
    { ruleId: rid, ruleParams, gInit: gW, ruleRng,
      devCfgs: arm.development, devStreams, signedMask: !!sim.signed_mask,
      daleSigns, ...(pipelineOpts(arm) ?? {}) });
  return { W: res.W, M: res.topo ? res.topo.MLife : M };
}

/* Mode II: rule-specific co-evolution (spec §46), the page's evolutionary scheme
 * (shared tasks per generation, top-3 truncation, elitism, age-carrying mutateProt)
 * with every random draw moved onto named context-derived streams:
 *
 *   mask     (evoSeedIdx, familyIdx)                       initial population
 *   task     (evoSeedIdx, familyIdx, gen, k)               generation task k (k=99: held-out)
 *   weights  (evoSeedIdx, familyIdx, gen, member, k)       W0 per lifetime
 *   samples  (evoSeedIdx, familyIdx, gen, member, k)       training draws per lifetime
 *   heldout  (evoSeedIdx, familyIdx, gen, member, k)       fitness evaluation points
 *   rule     (evoSeedIdx, familyIdx, gen, member, k)       rule-private randomness
 *   mutation (evoSeedIdx, familyIdx, gen, childIdx)        parent pick + mutation ops
 *   dale     (evoSeedIdx, familyIdx, member)               founder E/I types, Dale arms only
 *
 * Arms at the same (runSeed, evoSeedIdx, family) therefore share the initial population,
 * the task schedule, and the mutation-seed schedule (spec §28.3) — populations diverge
 * only through selection acting on rule-dependent fitness. Unlike the page, the LEGACY
 * arm is paired too (composite adapter); the page's sequential-stream discipline is a
 * replay-test concern, not a sweep concern. */
export function runEvolutionModeII({ runSeed, sim, evo, arm, evoSeedIdx, family, familyIdx,
  generations, onGeneration, onPopulation }) {
  setNONLIN(sim.nonlin ?? "relu");
  const N = sim.neurons, heldN = sim.heldout_examples;
  const S = mkStreams(runSeed);
  /* opt-in: 0 disables the probe entirely, so an arm without it consumes no creditprobe
   * stream and every published trajectory is unchanged */
  const creditProbe = evo.credit_probe_samples ?? 0;
  const cfg = { N, pop: evo.pop, initD: sim.initial_density, restarts: evo.restarts,
    steps: sim.inner_steps, opRate: evo.op_rate, alpha: evo.alpha ?? 0,
    signed: !!sim.signed_mask, neurons: false, maxN: N, dale: !!daleCfgFor(arm, sim) };
  const dale = daleCfgFor(arm, sim);

  /* Under Dale each founder draws its own type vector from the `dale` stream, addressed by
   * (evoSeedIdx, familyIdx, memberIdx); the pre-projection masks are bit-identical to the
   * non-Dale run at the same runSeed because daleProject never changes nnz. */
  let mem = seedPop(N, cfg.pop, cfg.initD, cfg.signed, S.uniform("mask", evoSeedIdx, familyIdx))
    .map((M, m) => ({ M, A: agesFor(N), An: nAgesFor(N),
      S: applyDale(dale, M, N, S.uniform("dale", evoSeedIdx, familyIdx, m)) }));

  let champRec = null;
  for (let gen = 0; gen < generations; gen++) {
    const tasks = [];
    for (let k = 0; k < cfg.restarts; k++) {
      tasks.push(mkTask(S.uniform("task", evoSeedIdx, familyIdx, gen, k), family));
    }
    const sc = [];
    for (let m = 0; m < mem.length; m++) {
      const rec = mem[m];
      let f = 0;
      for (let k = 0; k < cfg.restarts; k++) {
        const life = runArmLifetime(arm, sim, rec.M, N, tasks[k], {
          daleSigns: rec.S,
          gW: S.gauss("weights", evoSeedIdx, familyIdx, gen, m, k),
          gS: S.gauss("samples", evoSeedIdx, familyIdx, gen, m, k),
          ruleRng: S.uniform("rule", evoSeedIdx, familyIdx, gen, m, k),
          devStreams: {
            growth: S.uniform("growth", evoSeedIdx, familyIdx, gen, m, k),
            growthGauss: S.gauss("growth", evoSeedIdx, familyIdx, gen, m, k, 1),
            takeover: S.uniform("takeover", evoSeedIdx, familyIdx, gen, m, k),
          },
        });
        f += evalHeldout(life.W, life.M, N, heldN, tasks[k],
          S.gauss("heldout", evoSeedIdx, familyIdx, gen, m, k)).err;
      }
      sc.push({ rec, fit: f / cfg.restarts });
    }
    sc.sort((a, b) => a.fit - b.fit);
    const champ = sc[0].rec;

    // champion re-measure on a fresh held-out task (k=99 sentinel contexts)
    const heldTask = mkTask(S.uniform("task", evoSeedIdx, familyIdx, gen, 99), family);
    const lifeC = runArmLifetime(arm, sim, champ.M, N, heldTask, {
      daleSigns: champ.S,
      gW: S.gauss("weights", evoSeedIdx, familyIdx, gen, 99, 0),
      gS: S.gauss("samples", evoSeedIdx, familyIdx, gen, 99, 0),
      ruleRng: S.uniform("rule", evoSeedIdx, familyIdx, gen, 99, 0),
      devStreams: {
        growth: S.uniform("growth", evoSeedIdx, familyIdx, gen, 99, 0),
        growthGauss: S.gauss("growth", evoSeedIdx, familyIdx, gen, 99, 1),
        takeover: S.uniform("takeover", evoSeedIdx, familyIdx, gen, 99, 0),
      },
    });
    const champErr = evalHeldout(lifeC.W, lifeC.M, N, 256, heldTask,
      S.gauss("heldout", evoSeedIdx, familyIdx, gen, 99, 0)).err;
    champRec = { gen, champ_fit: sc[0].fit, champ_err: champErr,
      mean_fit: sc.reduce((s, x) => s + x.fit, 0) / sc.length,
      dens: density(champ.M, N),
      /* The instructive synapse and, under Dale, the neuron whose whole fan-out its sign
       * now commits: the mechanism the 2x2 is actually about (evolution.js §Dale's law). */
      fb: champ.M[OUT][ROOT], root_sign: champ.S ? champ.S[ROOT] : null,
      exc_frac: excitatoryFraction(champ.M),
      ...(creditProbe > 0
        ? creditClasses(lifeC.W, lifeC.M, N, heldTask,
          S.gauss("creditprobe", evoSeedIdx, familyIdx, gen), creditProbe) ?? {}
        : {}) };
    if (onGeneration) onGeneration(champRec);

    // next generation: elite + mutated children of the top 3
    const next = [{ M: cloneM(champ.M), A: ageAfter(champ.M, champ.M, champ.A),
      An: champ.An.map((v) => v + 1), S: champ.S ? champ.S.slice() : null }];
    let childIdx = 0;
    while (next.length < cfg.pop) {
      const mut = S.uniform("mutation", evoSeedIdx, familyIdx, gen, childIdx++);
      const p = sc[Math.floor(mut() * Math.min(3, sc.length))].rec;
      const M = cloneM(p.M), A = p.A.map((row) => row.slice()), An = p.An.slice();
      /* A non-null type vector switches mutateProt's Dale branch on: a new synapse takes
       * its sender's sign, a sign flip inverts a whole neuron's fan-out, and a moved
       * source adopts the new sender's type. The child owns its own copy. */
      const childS = (cfg.dale && p.S) ? p.S.slice() : null;
      mutateProt(M, A, cfg, mut, An, childS);
      next.push({ M, A: ageAfter(p.M, M, A), An: An.map((v) => (v < 0 ? 0 : v + 1)), S: childS });
    }
    mem = next;
    /* pop*N^2 comparisons against ~3M circuit evaluations per generation: under 1%. A
     * throw lands in the ledger as `failed` rather than producing a free-sign arm wearing
     * a Dale label. */
    if (cfg.dale) for (const rec of mem) assertDale(rec.M, rec.S, `gen ${gen}`);
    if (onPopulation) onPopulation(gen, mem);
  }
  return { championMask: mem[0].M, championSigns: mem[0].S ?? null,
    last: champRec, streamCounts: S.counts() };
}

/** Execute one Mode II job (arm x evo seed x family), streaming generation rows. */
export function executeCoEvolutionJob(job, manifest, writeRow, writeChampion) {
  const sim = manifest.simulation, sw = manifest.sweep;
  const { championMask, championSigns, last } = runEvolutionModeII({
    runSeed: manifest.experiment.seed, sim, evo: sw.evo, arm: job.arm,
    evoSeedIdx: job.evoSeedIdx, family: job.family, familyIdx: job.familyIdx,
    generations: sw.generations,
    onGeneration: (rec) => {
      if (rec.gen % (sw.generation_log_stride ?? 5) === 0 || rec.gen === sw.generations - 1) {
        writeRow({ config_hash: job.configHash, arm_id: job.armId, rule_id: job.arm.rule.id,
          evo_seed: job.evoSeedIdx, family: job.family, ...rec });
      }
    },
  });
  writeChampion({ config_hash: job.configHash, arm_id: job.armId, rule_id: job.arm.rule.id,
    evo_seed: job.evoSeedIdx, family: job.family,
    final_champ_err: last.champ_err, final_gen: last.gen, M: championMask,
    /* S is NOT derivable from M: 25.5% of neurons in the published champions have no
     * out-edges, and daleSignsFrom resolves a 0-0 tie to +1, so recovering types from the
     * mask would silently report a quarter of all neurons as excitatory. */
    S: championSigns, dale: !!daleCfgFor(job.arm, sim),
    dale_ok: championSigns ? columnsUniform(championMask).ok : null,
    fb: last.fb, root_sign: last.root_sign, exc_frac: last.exc_frac });
  return sw.generations;
}

/* Mode III: cross-rule transfer (spec §47). Take a champion mask evolved under rule A,
 * reset magnitudes, train it under rule B, evaluate. Champions come from a Mode II run's
 * champions shards; every (champion, target arm) cell trains on `transfer_seeds` fresh
 * paired lifetimes of the champion's own task family. Streams are addressed by the
 * champion's identity, so every target rule sees identical tasks/W0/samples per cell. */
export function runTransferLifetime({ runSeed, sim, targetArm, champ, champIdx, seedIdx,
  familyIdx }) {
  setNONLIN(sim.nonlin ?? "relu");
  const N = sim.neurons, heldN = sim.heldout_examples;
  const S = mkStreams(runSeed);
  const M = champ.M;
  const task = mkTask(S.uniform("task", champIdx, seedIdx), champ.family);
  /* Never project here: a champion evolved under Dale already IS column-uniform, and
   * projecting a free-sign champion would rewrite the very genome under test. Assert. */
  if (daleCfgFor(targetArm, sim) || champ.dale) {
    const { ok, violations } = columnsUniform(M);
    if (!ok) {
      throw new Error(`transfer: champion ${champ.arm_id}/e${champ.evo_seed} is not ` +
        `Dale-legal (${violations} mixed-sign cells) — refusing to transfer into a Dale arm`);
    }
    if (champ.S) assertDale(M, champ.S, "transfer champion");
  }
  const life = runArmLifetime(targetArm, sim, M, N, task, {
    daleSigns: champ.S ?? null,
    gW: S.gauss("weights", champIdx, seedIdx),
    gS: S.gauss("samples", champIdx, seedIdx),
    ruleRng: S.uniform("rule", champIdx, seedIdx),
    devStreams: {
      growth: S.uniform("growth", champIdx, seedIdx),
      growthGauss: S.gauss("growth", champIdx, seedIdx, 1),
      takeover: S.uniform("takeover", champIdx, seedIdx),
    },
  });
  const { err, loss } = evalHeldout(life.W, life.M, N, heldN, task,
    S.gauss("heldout", champIdx, seedIdx));
  return { source_arm: champ.arm_id, source_evo_seed: champ.evo_seed, family: champ.family,
    target_arm: targetArm.arm_id, target_rule: targetArm.rule.id,
    champ_idx: champIdx, seed_idx: seedIdx, err, loss };
}

export function executeTransferJob(job, manifest, writeRow) {
  const sim = manifest.simulation, sw = manifest.sweep;
  let rows = 0;
  for (const { champ, champIdx } of job.champs) {
    for (let seedIdx = 0; seedIdx < sw.transfer_seeds; seedIdx++) {
      let row;
      try {
        row = runTransferLifetime({ runSeed: manifest.experiment.seed, sim,
          targetArm: job.arm, champ, champIdx, seedIdx, familyIdx: 0 });
      } catch (e) {
        row = { source_arm: champ.arm_id, target_arm: job.arm.arm_id, champ_idx: champIdx,
          seed_idx: seedIdx, diverged: true, error: String(e && e.message || e) };
      }
      writeRow({ config_hash: job.configHash, ...row });
      rows++;
    }
  }
  return rows;
}

/** Execute one Mode I job (arm x seed block) and stream rows to the writer. */
export function executeFixedMaskJob(job, manifest, writeRow) {
  const sim = manifest.simulation, sw = manifest.sweep;
  const checkpoints = sw.checkpoints;
  let rows = 0;
  for (let seedIdx = job.seedLo; seedIdx <= job.seedHi; seedIdx++) {
    const maskIdx = sw.mask_per_seed === false ? 0 : seedIdx;
    for (let familyIdx = 0; familyIdx < sim.task_families.length; familyIdx++) {
      const family = sim.task_families[familyIdx];
      const taskIdx = seedIdx * sim.task_families.length + familyIdx;
      let row;
      try {
        row = runLifetimeModeI({ runSeed: manifest.experiment.seed, sim, arm: job.arm,
          maskIdx, seedIdx, taskIdx, family, familyIdx, checkpoints,
          logEvents: !!manifest.logging?.events });
      } catch (e) {
        row = { arm_id: job.armId, rule_id: job.arm.rule.id, mask_idx: maskIdx,
          seed_idx: seedIdx, task_idx: taskIdx, family, diverged: true,
          error: String(e && e.message || e) };
      }
      writeRow({ config_hash: job.configHash, ...row });
      rows++;
    }
  }
  return rows;
}
