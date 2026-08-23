/* Shared observational state for the developmental modules D1-D8 (spec Part II).
 *
 * Spec §20.2's stability score consumes signals owned by three different modules (the
 * relative-efficacy share from D2, support/correlation EMAs from D4's own definition,
 * the burden term from D3). To keep modules independently toggleable without
 * double-updating EMAs, observation is centralized here: each module declares `needs`,
 * allocDevState unions them over ENABLED modules and allocates only those fields, and
 * observeShared updates every allocated field exactly once per sample.
 *
 * Layout: per-sample/per-edge quantities are Float64Array(E.n) keyed by the CURRENT edge
 * list (remapped by (i,j) on structural rebuild); slow per-cell bookkeeping
 * (streaks, cap marks) is N²-keyed and survives rebuilds untouched.
 */
import { remapEdgeBuffer } from "../core/topology.js";

const PER_EDGE = ["efficacyEma", "relShare", "heteroSupportEma", "correlationEma",
  "stabilityScore"];
const PER_CELL = ["lowScoreStreak", "capCandidate"];
const PER_NEURON = ["activityEma", "budget"];
const PER_CELL_F64 = ["growthScoreCo", "growthScoreLate"];

function allocDevState(topo, needs) {
  const { N } = topo, En = topo.edges.n;
  const dev = { needs: new Set(needs), snapshotRing: null };
  for (const f of PER_EDGE) if (dev.needs.has(f)) dev[f] = new Float64Array(En);
  for (const f of PER_NEURON) if (dev.needs.has(f)) dev[f] = new Float64Array(N);
  if (dev.needs.has("lowScoreStreak")) dev.lowScoreStreak = new Int32Array(N * N);
  if (dev.needs.has("capCandidate")) dev.capCandidate = new Uint8Array(N * N);
  for (const f of PER_CELL_F64) if (dev.needs.has(f)) dev[f] = new Float64Array(N * N);
  if (dev.needs.has("snapshotRing")) dev.snapshotRing = new Map();
  return dev;
}

/** Zero every allocated per-edge/per-cell field at (i,j); called on prune AND grow
 * (spec §2.3, §20.5, §22.4.3) BEFORE the rebuild, while the edge index is still valid
 * for pruned edges. */
function resetEdgeState(dev, topo, i, j) {
  const { N } = topo;
  const k = topo.edgeIndex[i * N + j];
  if (k >= 0) for (const f of PER_EDGE) if (dev[f]) dev[f][k] = 0;
  for (const f of PER_CELL) if (dev[f]) dev[f][i * N + j] = 0;
  for (const f of PER_CELL_F64) if (dev[f]) dev[f][i * N + j] = 0;
  if (dev.snapshotRing) dev.snapshotRing.delete(i * N + j);
}

/** Carry per-edge fields across a structural rebuild (old edge list -> new). */
function remapDevState(dev, oldEdges, newEdges, N) {
  for (const f of PER_EDGE) if (dev[f]) dev[f] = remapEdgeBuffer(dev[f], oldEdges, newEdges, N);
}

/* Per-sample shared observation (pipeline step 2). cfgs carries the per-module configs:
 * cfgs.homeostatic_scaling (D1: emaRate, activitySample), cfgs.relative_target_competition
 * (D2: emaRate, contributionWeight, lateSupportWeight), cfgs.pruning_with_patience
 * (D4: heteroScale — EMAs at D2's rate when D2 on, else D4's own emaRate), and
 * cfgs.exuberant_growth (D6: candidate EMAs, gated by schedule.growthAllowed). */
function observeShared(ctx, tr, dev, cfgs) {
  const { topo, W, N } = ctx;
  const { n, eI, eJ } = topo.edges;
  const f = tr.first, z = tr.second, c = tr.cnt;

  if (dev.activityEma) {
    const cfg = cfgs.homeostatic_scaling;
    const rho = cfg.emaRate;
    for (let i = 0; i < N; i++) {
      let a;
      if (cfg.activitySample === "rms_events") {
        a = c[i] === 0 ? 0 : Math.sqrt((f[i] * f[i] + z[i] * z[i]) / c[i]);
      } else if (cfg.activitySample === "spike_count") a = c[i];
      else a = Math.abs(f[i]);                          // abs_first (primary)
      dev.activityEma[i] = (1 - rho) * dev.activityEma[i] + rho * a;
    }
  }
  if (dev.efficacyEma) {
    const cfg = cfgs.relative_target_competition ?? cfgs.pruning_with_patience;
    const rho = cfg.emaRate ?? 0.05;
    const ac = cfg.contributionWeight ?? 1, ah = cfg.lateSupportWeight ?? 1;
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k];
      const contrib = Math.abs(topo.MLife[i][j] * W[i][j] * f[j]);
      const late = c[i] >= 2 ? Math.abs(z[i] * f[j]) : 0;
      dev.efficacyEma[k] = (1 - rho) * dev.efficacyEma[k] + rho * (ac * contrib + ah * late);
    }
  }
  if (dev.heteroSupportEma) {
    const rho = cfgs.pruning_with_patience?.emaRate ?? 0.05;
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k];
      const h = c[i] >= 2 ? Math.abs(z[i] * f[j]) : 0;
      dev.heteroSupportEma[k] = (1 - rho) * dev.heteroSupportEma[k] + rho * h;
    }
  }
  if (dev.correlationEma) {
    const rho = cfgs.pruning_with_patience?.emaRate ?? 0.05;
    for (let k = 0; k < n; k++) {
      const i = eI[k], j = eJ[k];
      const s = (f[j] !== 0 && f[i] !== 0) ? Math.sign(f[j] * f[i]) : 0;
      dev.correlationEma[k] = (1 - rho) * dev.correlationEma[k] + rho * s;
    }
  }
  if (dev.growthScoreCo && ctx.schedule.growthAllowed) {
    const cfg = cfgs.exuberant_growth;
    const rho = cfg.candidateEmaRate ?? 0.05;
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      if (i === j || topo.MLife[i][j] !== 0) continue;
      const key = i * N + j;
      dev.growthScoreCo[key] = (1 - rho) * dev.growthScoreCo[key] + rho * Math.abs(f[j] * f[i]);
      const m = c[i] >= 2 ? z[i] : 0;
      dev.growthScoreLate[key] = (1 - rho) * dev.growthScoreLate[key] + rho * Math.abs(m * f[j]);
    }
  }
}

/** Relative shares r_ij within each receiver (spec §18.3), written into dev.relShare;
 * single-input targets get share 1 (their competition delta is separately zeroed). */
function computeRelShares(ctx, dev, epsilon = 1e-8) {
  const { topo } = ctx;
  const { n, eI } = topo.edges;
  const sums = new Float64Array(ctx.N);
  for (let k = 0; k < n; k++) sums[eI[k]] += dev.efficacyEma[k] + epsilon;
  for (let k = 0; k < n; k++) {
    dev.relShare[k] = (dev.efficacyEma[k] + epsilon) / sums[eI[k]];
  }
}

export { allocDevState, resetEdgeState, remapDevState, observeShared, computeRelShares };
