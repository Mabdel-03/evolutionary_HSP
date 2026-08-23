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
 *
 * The exact-legacy arms run the verbatim legacy train() arithmetic, fed the SAME named
 * streams through a composite gaussian (first nnz(M) draws = weights stream, then the
 * samples stream) — this preserves pairing with the pipeline arms while keeping the
 * legacy code path untouched. Their held-out checkpoints come from chunked train()
 * calls (weights carry across chunks; the rule is stateless); alignment comes from a
 * measured full replicate over identical streams, whose final W must (and is asserted
 * to) equal the chunked run's bit-exactly.
 */
import { setNONLIN } from "../src/core/nonlin.js";
import { mkStreams } from "../src/core/prng.js";
import { mkTask } from "../src/core/tasks.js";
import { seedPop } from "../src/core/evolution.js";
import { buildEdges } from "../src/core/circuit.js";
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

export function runLifetimeModeI({ runSeed, sim, arm, maskIdx, seedIdx, taskIdx, family,
  familyIdx, checkpoints }) {
  setNONLIN(sim.nonlin ?? "relu");
  const N = sim.neurons, steps = sim.inner_steps, heldN = sim.heldout_examples;
  const eta = arm.rule.eta ?? 0.05, gam = arm.rule.gamma ?? 0.01, clip = sim.update_clip ?? 5;
  const rid = arm.rule.id;

  const S = mkStreams(runSeed);
  const M = seedPop(N, 1, sim.initial_density, !!sim.signed_mask,
    S.uniform("mask", maskIdx))[0];
  const task = mkTask(S.uniform("task", taskIdx, familyIdx), family);
  const E = buildEdges(M, N);
  const edges = nnz(M);

  const ckRecords = [];
  const heldoutFor = (ckptIdx) => S.gauss("heldout", taskIdx, seedIdx, ckptIdx);
  const t0 = process.hrtime.bigint();
  let align = null, signAgree = null, hebb = 0, hetero = 0, diag = null, W = null;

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
        measure: true,
        checkpointAt: checkpoints.slice(0, -1),
        onCheckpoint: (n, Wnow) => {
          const c = checkpoints.indexOf(n);
          const { err, loss } = evalHeldout(Wnow, M, N, heldN, task, heldoutFor(c), E);
          ckRecords.push({ n, err, loss });
        },
      });
    W = res.W;
    const c = checkpoints.length - 1;
    const { err, loss } = evalHeldout(W, M, N, heldN, task, heldoutFor(c), E);
    ckRecords.push({ n: steps, err, loss });
    align = res.align; signAgree = res.signAgree; hebb = res.hebb; hetero = res.hetero;
    diag = res.diag;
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
    w_min: minW, w_max: maxW, w_mass: sumW,
    stream_counts: S.counts(),
    wall_us: Number(process.hrtime.bigint() - t0) / 1000,
  };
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
          maskIdx, seedIdx, taskIdx, family, familyIdx, checkpoints });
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
