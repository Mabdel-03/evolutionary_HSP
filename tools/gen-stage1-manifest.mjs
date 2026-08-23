/* Generates sweep/manifests/stage1_screen.json — the Stage 1 fast-rule screen
 * (spec §30): Mode I, N=8, signed, Dale off, density 0.5, wedge/nwedge/teacher,
 * 16 paired seeds, matched 12-point tuning grids per rule (spec §30.3/§51).
 *
 * Grids (all 12 points per tunable rule — the matched budget):
 *   common:      eta_mult {0.25,1,4} x gamma_mult {0,0.25,1,4} over the rule's defaults
 *   bcm:         eta_mult {0.25,1,4} x theta_rate {0.001,0.01,0.05,0.1}, gamma default
 *   stdp_pair:   eta_mult {0.25,1,4} x tau {0.5,1,2,4} (tauPlus=tauMinus), gamma default
 *   eligibility: eta_mult {0.25,1,4} x lambda {0,0.5,0.9,0.99}, gamma default
 * Rules whose default gamma is 0 (oja, oracle) grid gamma over a reference 0.01 so the
 * gamma axis stays non-degenerate (documented deviation; multipliers of 0 collapse).
 * Single-config anchors (no grid): frozen, the exact-legacy arm, legacy-projected,
 * reserved-injection — they are decomposition references, not ranking contestants.
 */
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { RULES } from "../src/plasticity/rules.js";

const REPO = join(dirname(fileURLToPath(import.meta.url)), "..");

const ETA_MULT = [0.25, 1, 4];
const GAMMA_MULT = [0, 0.25, 1, 4];
const GAMMA_REF = 0.01;

const arms = [];
function gridArm(ruleId, point, params) {
  arms.push({ arm_id: `${ruleId}__${point}`, rule: { id: ruleId, ...params }, grid_point: point });
}

const commonGridRules = ["hebbian", "oja", "hsp_first_last_projected", "hsp_late_only",
  "hsp_late_minus_early", "hsp_error_gated", "oracle_gradient", "random_norm_matched"];
for (const rid of commonGridRules) {
  const d = RULES[rid].defaults;
  const gammaBase = d.gamma > 0 ? d.gamma : GAMMA_REF;
  for (const em of ETA_MULT) for (const gm of GAMMA_MULT) {
    gridArm(rid, `e${em}_g${gm}`, { eta: d.eta * em, gamma: gammaBase * gm });
  }
}
{
  const d = RULES.bcm.defaults;
  for (const em of ETA_MULT) for (const tr of [0.001, 0.01, 0.05, 0.1]) {
    gridArm("bcm", `e${em}_tr${tr}`, { eta: d.eta * em, gamma: d.gamma, theta_rate: tr });
  }
}
{
  const d = RULES.stdp_pair.defaults;
  for (const em of ETA_MULT) for (const tau of [0.5, 1, 2, 4]) {
    gridArm("stdp_pair", `e${em}_tau${tau}`, { eta: d.eta * em, gamma: d.gamma,
      tau_plus: tau, tau_minus: tau });
  }
}
{
  const d = RULES.eligibility_three_factor.defaults;
  for (const em of ETA_MULT) for (const lam of [0, 0.5, 0.9, 0.99]) {
    gridArm("eligibility_three_factor", `e${em}_l${lam}`, { eta: d.eta * em, gamma: d.gamma,
      lambda: lam });
  }
}
arms.push({ arm_id: "frozen", rule: { id: "frozen", eta: 0, gamma: 0 } });
arms.push({ arm_id: "hsp_first_last", rule: { id: "hsp_first_last", eta: 0.05, gamma: 0.01 } });
arms.push({ arm_id: "hsp_first_last_legacy_projected",
  rule: { id: "hsp_first_last_legacy_projected", eta: 0.05, gamma: 0.01 } });
arms.push({ arm_id: "hsp_first_last_reserved_injection",
  rule: { id: "hsp_first_last_reserved_injection", eta: 0.05, gamma: 0.01 } });

const manifest = {
  experiment: {
    name: "stage1_screen",
    seed: 20260824,
    paired_randomness: true,
    notes: "Spec section 30 fast-rule screen, Mode I. Matched 12-point tuning budgets; config selection by 50-sample held-out accuracy (tiebreak AULC) feeds stage1_confirm.",
  },
  simulation: {
    neurons: 8, signed_mask: true, dales_law: false, initial_density: 0.5,
    nonlin: "relu", update_clip: 5, inner_steps: 50, heldout_examples: 48,
    task_families: ["wedge", "nwedge", "teacher"],
  },
  sweep: {
    mode: "fixed_mask", seeds: 16, seed_block_size: 8,
    checkpoints: [1, 2, 5, 10, 25, 50],
    arms,
  },
  logging: { per_sample: false, alignment: true },
};

const out = join(REPO, "sweep", "manifests", "stage1_screen.json");
writeFileSync(out, JSON.stringify(manifest, null, 2));
console.log(`wrote ${out}: ${arms.length} arms, ` +
  `${arms.length * 16 * 3} lifetimes`);
