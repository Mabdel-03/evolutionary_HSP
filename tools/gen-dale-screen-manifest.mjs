/* Generates sweep/manifests/dale_screen.json — the spec §59 Dale tuning screen.
 *
 * Mode I, N=8, signed, DALE ON for every arm, density 0.5, wedge/nwedge/teacher,
 * 16 paired seeds, matched 12-point grids per rule (spec §30.3/§51, enforced by the
 * validator). The published grids were tuned with Dale off, so every rule is re-tuned
 * here: ranking rules against each other on configs chosen under a different constraint
 * would confound the rule with its tuning.
 *
 * Grids (12 points each):
 *   common:      eta_mult {0.25,1,4} x gamma_mult {0,0.25,1,4} over the rule's defaults
 *   dale_typed:  eta_mult {0.25,1,4} x etaInhMult {0,0.25,1,4} at the default gamma
 *   inh_homeo:   eta_mult {0.25,1,4} x rho0 {0.1,0.5,2.0} + 3 rateCap {1,5,20} at centre
 * Single-config anchors (no grid_point, exempt from the matched budget): frozen, the two
 * legacy arms, and the typed rule at etaInhMult 0 (the frozen-inhibition ablation).
 */
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { RULES } from "../src/plasticity/rules.js";

const REPO = join(dirname(fileURLToPath(import.meta.url)), "..");
const ETA_MULT = [0.25, 1, 4];
const GAMMA_MULT = [0, 0.25, 1, 4];
const GAMMA_REF = 0.01;
const DALE = { enabled: true };

const arms = [];
function gridArm(ruleId, point, params) {
  arms.push({ arm_id: `${ruleId}__${point}`, rule: { id: ruleId, ...params },
    dale: DALE, grid_point: point });
}
function anchor(armId, rule) {
  arms.push({ arm_id: armId, rule, dale: DALE });
}

const commonGridRules = ["hebbian", "oja", "bcm", "stdp_pair", "eligibility_three_factor",
  "hsp_first_last_projected", "hsp_late_only", "hsp_late_minus_early", "hsp_error_gated",
  "hsp_first_last_effective", "hsp_error_gated_effective", "oracle_gradient"];
for (const rid of commonGridRules) {
  const d = RULES[rid].defaults;
  const gammaBase = d.gamma > 0 ? d.gamma : GAMMA_REF;
  for (const em of ETA_MULT) for (const gm of GAMMA_MULT) {
    gridArm(rid, `e${em}_g${gm}`, { eta: d.eta * em, gamma: gammaBase * gm });
  }
}
{ /* C11: the second axis is the inhibitory rate multiplier, not gamma */
  const d = RULES.hsp_dale_typed.defaults;
  for (const em of ETA_MULT) for (const im of [0, 0.25, 1, 4]) {
    gridArm("hsp_dale_typed", `e${em}_i${im}`,
      { eta: d.eta * em, gamma: d.gamma, eta_inh_mult: im });
  }
}
{ /* C12: the target rate is the rule's own parameter; the cap gets the spare 3 points.
   * rho0 spans the measured transmitted-value range (median ~0.16 to well past p90). */
  const d = RULES.inhibitory_homeostatic.defaults;
  for (const em of ETA_MULT) for (const r0 of [0.1, 0.5, 2.0]) {
    gridArm("inhibitory_homeostatic", `e${em}_r${r0}`,
      { eta: d.eta * em, gamma: d.gamma, eta_inh: d.etaInh * em, rho0: r0 });
  }
  for (const cap of [1, 5, 20]) {
    gridArm("inhibitory_homeostatic", `cap${cap}`,
      { eta: d.eta, gamma: d.gamma, eta_inh: d.etaInh, rho0: 0.5, rate_cap: cap });
  }
}

anchor("frozen", { id: "frozen", eta: 0, gamma: 0 });
anchor("hsp_first_last", { id: "hsp_first_last", eta: 0.05, gamma: 0.01 });
anchor("hsp_first_last_legacy_projected",
  { id: "hsp_first_last_legacy_projected", eta: 0.05, gamma: 0.01 });
anchor("hsp_first_last_reserved_injection",
  { id: "hsp_first_last_reserved_injection", eta: 0.05, gamma: 0.01 });
anchor("hsp_dale_typed__inhfrozen",
  { id: "hsp_dale_typed", eta: 0.05, gamma: 0.01, eta_inh_mult: 0 });

const manifest = {
  experiment: { name: "dale_screen", seed: 20260828, paired_randomness: true,
    notes: "Spec section 59 Dale tuning screen (Mode I). Every arm runs under Dale. " +
      "Matched 12-point grids per rule; the published grids were tuned with Dale off, so " +
      "every rule is re-tuned here rather than inherited. Ranking comes from Mode II." },
  simulation: { neurons: 8, signed_mask: true, dales_law: true, initial_density: 0.5,
    nonlin: "relu", update_clip: 5, inner_steps: 50, heldout_examples: 48,
    task_families: ["wedge", "nwedge", "teacher"] },
  sweep: { mode: "fixed_mask", seeds: 16, seed_block_size: 8,
    checkpoints: [1, 2, 5, 10, 25, 50], arms },
  analysis: { baselines: ["frozen", "hsp_first_last_projected__e1_g1"] },
  logging: { per_sample: false, alignment: true },
};
const out = join(REPO, "sweep", "manifests", "dale_screen.json");
writeFileSync(out, JSON.stringify(manifest, null, 2) + "\n");
console.log(`wrote ${out}: ${arms.length} arms ` +
  `(${arms.filter((a) => a.grid_point).length} grid + ${arms.filter((a) => !a.grid_point).length} anchors), ` +
  `${arms.length * manifest.sweep.seeds * manifest.simulation.task_families.length} lifetimes`);
