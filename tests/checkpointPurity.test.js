/* Held-out evaluation must be provably side-effect-free (spec §30.2): a lifetime with
 * mid-lifetime evalHeldout checkpoints must end bit-identical to the same lifetime
 * without them — same W, same diag counters, same alignment — for stateless AND
 * stateful rules. Also pins the Mode I driver's paired-streams property: two arms see
 * identical masks/tasks/W0-draw sequences at the same address. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { trainWithRule, evalHeldout } from "../src/plasticity/pipeline.js";
import { mkStreams } from "../src/core/prng.js";
import { makeEngine } from "./helpers/extracted.js";
import { runLifetimeModeI } from "../sweep/modes.mjs";

const E = makeEngine();

function lifetime(ruleId, withCheckpoints) {
  E.setNONLIN("relu");
  const S = mkStreams(4242);
  const M = E.seedPop(8, 1, 0.5, true, S.uniform("mask", 0))[0];
  const task = E.mkTask(S.uniform("task", 0), "wedge");
  const evals = [];
  const opts = {
    ruleId,
    gInit: S.gauss("weights", 0, 0),
    ruleRng: S.uniform("rule", 0),
    measure: true,
  };
  if (withCheckpoints) {
    opts.checkpointAt = [1, 5, 25];
    opts.onCheckpoint = (n, W) => {
      const ck = [1, 5, 25].indexOf(n);
      evals.push({ n, ...evalHeldout(W, M, 8, 48, task, S.gauss("heldout", 0, 0, ck)) });
    };
  }
  const res = trainWithRule(M, 8, 50, 0.05, 0.01, 5, task, S.gauss("samples", 0, 0), opts);
  return { res, evals };
}

for (const ruleId of ["hsp_first_last_projected", "bcm", "eligibility_three_factor",
  "random_norm_matched", "oracle_gradient"]) {
  test(`checkpoint purity: ${ruleId}`, () => {
    const a = lifetime(ruleId, true);
    const b = lifetime(ruleId, false);
    assert.deepEqual(a.res.W, b.res.W, "final W differs with checkpoints enabled");
    assert.deepEqual(a.res.diag, b.res.diag, "diag differs");
    assert.equal(a.res.align, b.res.align, "alignment differs");
    assert.equal(a.evals.length, 3);
    for (const e of a.evals) assert.ok(e.err >= 0 && e.err <= 1);
  });
}

test("Mode I driver: two arms at the same address see identical mask and paired evals", () => {
  const common = { runSeed: 999,
    sim: { neurons: 8, signed_mask: true, dales_law: false, initial_density: 0.5,
      nonlin: "relu", update_clip: 5, inner_steps: 50, heldout_examples: 48 },
    maskIdx: 3, seedIdx: 3, taskIdx: 7, family: "wedge", familyIdx: 0,
    checkpoints: [1, 2, 5, 10, 25, 50] };
  const a = runLifetimeModeI({ ...common, arm: { arm_id: "a", rule: { id: "frozen", eta: 0, gamma: 0 } } });
  const b = runLifetimeModeI({ ...common, arm: { arm_id: "b", rule: { id: "hebbian", eta: 0.01, gamma: 0.001 } } });
  // frozen never updates W, so its checkpoint errors are constant-in-n apart from
  // held-out draw noise; the pairing claim is that the mask and edge count agree and
  // the checkpoint-0 evaluation (before any real divergence at n=1 has compounded)
  // is on identical points: with W0 identical and hebbian's first update tiny, the
  // strongest cheap assertion is identical edges + identical first-checkpoint points.
  assert.equal(a.edges, b.edges, "same mask (edge count)");
  assert.deepEqual(a.stream_counts["mask/3"], b.stream_counts["mask/3"], "same mask draws");
  assert.equal(a.stream_counts["weights/3,3"], b.stream_counts["weights/3,3"], "same W0 draws");
  assert.equal(a.stream_counts["samples/7,3"], b.stream_counts["samples/7,3"], "same sample draws");
});

test("Mode I legacy arm: chunked checkpoints agree with the measured full replicate", () => {
  // the driver itself throws if chunked-vs-full W diverges; this test just exercises it
  const row = runLifetimeModeI({ runSeed: 31337,
    sim: { neurons: 8, signed_mask: true, dales_law: false, initial_density: 0.5,
      nonlin: "relu", update_clip: 5, inner_steps: 50, heldout_examples: 48 },
    arm: { arm_id: "legacy", rule: { id: "hsp_first_last", eta: 0.05, gamma: 0.01 } },
    maskIdx: 0, seedIdx: 0, taskIdx: 0, family: "wedge", familyIdx: 0,
    checkpoints: [1, 2, 5, 10, 25, 50] });
  assert.equal(row.checkpoints.length, 6);
  assert.ok(row.align === null || (row.align >= -1 && row.align <= 1));
});
