/* Pre-launch control for E2 (fact 5 of the plan): are the narrow cones sample-limited, or
 * limited by the rule and the landscape regardless of samples and generations?
 *
 *   node sweep/e1/cone-control.mjs <out.json>
 *
 * A hand-wired N = 8 cone detector: latents L4 = relu(x2), L5 = relu(-x2), L6 = relu(x1)
 * and OUT <- +L6 - L4 - L5 (+ROOT for the teaching signal), with NO direct input-to-output
 * synapse (the prediction is the output's FIRST firing, and a direct synapse would make it
 * a half-plane one tick before the latent paths arrive). With ideal magnitudes
 * (W[OUT][L4] = W[OUT][L5] = cot w) the output is relu(x1) - cot(w) |x2|, positive exactly
 * inside the cone around the mask's own axis (x1 > 0 and |x2| / x1 < tan w). Measured, per cone (15/30/45 degrees):
 *   ideal          the ideal magnitudes on tasks aligned with the mask's frame (expect 100 %)
 *   trained        magnitudes drawn from the run's random W0 and trained for 50 / 200 / 500
 *                  samples under the oracle (C1), the source rule (C6) and frozen (C0), on
 *                  tasks of random orientation and on aligned tasks; 256 fresh lifetimes
 *                  each, 256 held-out points
 *   ideal_trained  the ideal magnitudes, then 50 samples of C1 / C6 (does the rule keep or
 *                  destroy a solution it is handed?)
 * If the ideal wiring cannot beat the majority at 200 and 500 samples the cones are not
 * sample-limited, and no horizon can fix what the lifetime cannot express or the rule
 * cannot keep. Seconds to a minute of compute, no evolution. */
import { writeFileSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { setNONLIN } from "../../src/core/nonlin.js";
import { mkStreams } from "../../src/core/prng.js";
import { train } from "../../src/core/legacy.js";
import { trainWithRule, evalHeldout } from "../../src/plasticity/pipeline.js";
import { mkTaskSpec, normalizeSpec, wedgeOf, taskGeometry } from "./tasks.mjs";
import { compositeGauss } from "./evolve.mjs";
import { stat } from "./agg-common.mjs";

const N = 8, IN1 = 0, IN2 = 1, ROOT = 2, OUT = 3, L4 = 4, L5 = 5, L6 = 6;
const SIM = { neurons: 8, signed_mask: true, initial_density: 0.5, nonlin: "relu", update_clip: 5, inner_steps: 50, heldout_examples: 48 };
const ARMS = {
  oracle_gradient: { eta: 0.04, gamma: 0.01 }, hsp_first_last: { eta: 0.05, gamma: 0.01 }, frozen: { eta: 0, gamma: 0 },
};
const CONES = [["w15", [1, 12]], ["w30", [1, 6]], ["w45", [1, 4]]];
const STEPS = [50, 200, 500], K = 256, HELD = 256, SEED = 424242;

function detectorMask() {
  const M = Array.from({ length: N }, () => new Array(N).fill(0));
  M[L4][IN2] = 1; M[L5][IN2] = -1; M[L6][IN1] = 1;
  M[OUT][L6] = 1; M[OUT][L4] = -1; M[OUT][L5] = -1; M[OUT][ROOT] = 1;
  return M;
}
function idealW(w) {
  const W = Array.from({ length: N }, () => new Array(N).fill(0));
  W[L4][IN2] = 1; W[L5][IN2] = 1; W[L6][IN1] = 1;
  W[OUT][L6] = 1; W[OUT][L4] = 1 / Math.tan(w); W[OUT][L5] = 1 / Math.tan(w); W[OUT][ROOT] = 0.5;
  return W;
}
const nnz = (M) => M.flat().filter((v) => v !== 0).length;
const alignedTask = (w) => ({ th: 0, w1: 1, w2: 0, kind: "wedge", w });
const cloneW = (W) => W.map((r) => r.slice());

/* one lifetime of `steps` samples under an arm, from W0 = initW (or opts.W), on task */
function lifetime(armId, M, task, steps, S, ctx, W0) {
  const { eta, gamma } = ARMS[armId];
  const gW = S.gauss("weights", ...ctx), gS = S.gauss("samples", ...ctx);
  if (armId === "hsp_first_last") {
    return W0 ? train(M, N, steps, eta, gamma, 5, task, gS, { W: cloneW(W0) }).W
      : train(M, N, steps, eta, gamma, 5, task, compositeGauss(nnz(M), gW, gS)).W;
  }
  return trainWithRule(M, N, steps, eta, gamma, 5, task, gS,
    { ruleId: armId, gInit: gW, ruleRng: S.uniform("rule", ...ctx), signedMask: true, ...(W0 ? { W: cloneW(W0) } : {}) }).W;
}

function main() {
  const outPath = resolve(process.argv[2] || "");
  if (!outPath) throw new Error("usage: node sweep/e1/cone-control.mjs <out.json>");
  setNONLIN("relu");
  const M = detectorMask();
  const out = { seed: SEED, lifetimes: K, heldout: HELD, steps: STEPS, detector: M, cones: {} };
  CONES.forEach(([label, wedge], ci) => {
    const spec = normalizeSpec({ label, family: "wedge", wedge }), w = wedgeOf(spec);
    const geo = taskGeometry(spec, { draws: 8, n: 2000 });
    const rec = { half_width_deg: Math.round(w * 180 / Math.PI), majority: geo.majority, line_ceiling: geo.line_ceiling,
      ideal: null, trained: {}, ideal_trained: {} };
    const S = mkStreams(SEED);
    /* ideal magnitudes on aligned tasks */
    { const accs = []; for (let k = 0; k < K; k++) { const t = alignedTask(w); accs.push(1 - evalHeldout(idealW(w), M, N, HELD, t, S.gauss("held", ci, 0, k)).err); }
      rec.ideal = stat(accs).mean; }
    for (const orient of ["random", "aligned"]) {
      rec.trained[orient] = {};
      for (const armId of Object.keys(ARMS)) {
        rec.trained[orient][armId] = {};
        STEPS.forEach((steps, si) => {
          const accs = [];
          for (let k = 0; k < K; k++) {
            const ctx = [ci, si, k, orient === "random" ? 1 : 2];
            const task = orient === "random" ? mkTaskSpec(S.uniform("task", ...ctx), spec) : alignedTask(w);
            const W = lifetime(armId, M, task, steps, S, ctx, null);
            accs.push(1 - evalHeldout(W, M, N, HELD, task, S.gauss("held", ...ctx)).err);
          }
          rec.trained[orient][armId][steps] = stat(accs).mean;
        });
      }
    }
    for (const armId of Object.keys(ARMS)) {
      const accs = [];
      for (let k = 0; k < K; k++) {
        const ctx = [ci, 9, k, 3], task = alignedTask(w);
        const W = lifetime(armId, M, task, 50, S, ctx, idealW(w));
        accs.push(1 - evalHeldout(W, M, N, HELD, task, S.gauss("held", ...ctx)).err);
      }
      rec.ideal_trained[armId] = stat(accs).mean;
    }
    out.cones[label] = rec;
    const f = (x) => (100 * x).toFixed(1);
    console.log(`${label}: majority ${f(geo.majority)} line ${f(geo.line_ceiling)} | ideal ${f(rec.ideal)} | ` +
      Object.keys(ARMS).map((a) => `${a.split("_")[0]} random ${STEPS.map((s) => f(rec.trained.random[a][s])).join("/")} aligned ${STEPS.map((s) => f(rec.trained.aligned[a][s])).join("/")} ideal+50 ${f(rec.ideal_trained[a])}`).join(" | "));
  });
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, JSON.stringify(out, null, 1));
  console.log(`wrote ${outPath}`);
}
main();
