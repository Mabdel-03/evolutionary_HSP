/* Generates sweep/manifests/stage2_factorial.json — the Stage 2 developmental factorial
 * (spec §31): top Stage-1 rules × 2^4 over the four factors
 *   F1 = D2 relative target competition
 *   F2 = D3 axon resource budget (soft_and_hard)
 *   F3 = D4+D5 structural refinement (pruning + takeover, one factor per spec §31)
 *   F4 = D7 critical period
 * Mode II (co-evolution) at experiment seed 20260825 — the SAME seed and evo settings as
 * stage1_mode2, so each rule's all-off cell (0000) is exactly its stage1_mode2 arm and is
 * not re-run here; the factorial analysis joins them by (evo_seed, family).
 * Cells with D4 on but D3 off set pruning burden_weight to 0 (the stability score's
 * burden term needs budgets; spec §20.2 coefficients are engineering defaults).
 * Family: wedge only (pre-registered; teacher reserved for winner confirmation).
 */
import { writeFileSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const REPO = join(dirname(fileURLToPath(import.meta.url)), "..");

const TOP_RULES = ["hsp_error_gated", "hsp_late_only", "hsp_late_minus_early"];
const confirm = JSON.parse(readFileSync(join(REPO, "sweep", "manifests", "stage1_confirm.json"), "utf8"));
const selectedCfg = Object.fromEntries(confirm.sweep.arms.map((a) => [a.rule.id, a.rule]));

function devFor(bits) {
  const [f1, f2, f3, f4] = bits;
  const dev = {};
  if (f1) dev.relative_target_competition = { enabled: true, beta: 0.005, ema_rate: 0.05 };
  if (f2) dev.axon_resource_budget = { enabled: true, mode: "soft_and_hard", kappa: 0.002,
    budget_mode: "initial_multiple", budget_multiplier: 1.0 };
  if (f3) {
    dev.pruning_with_patience = { enabled: true, structural_interval: 5,
      threshold_mode: "within_target_quantile", bottom_quantile: 0.25, patience_checks: 3,
      burden_weight: f2 ? 0.2 : 0 };
    dev.synaptic_takeover = { enabled: true, redistribution_fraction: 0.5, temperature: 0.25 };
  }
  if (f4) dev.critical_period = { enabled: true, structural_close_fraction: 0.75,
    growth_end_fraction: 0.25, early_pruning_enabled: false };
  return dev;
}

const arms = [];
for (const rid of TOP_RULES) {
  const rule = selectedCfg[rid];
  if (!rule) throw new Error(`no selected config for ${rid}`);
  for (let m = 1; m < 16; m++) {          // 0000 comes from stage1_mode2
    const bits = [m & 1, (m >> 1) & 1, (m >> 2) & 1, (m >> 3) & 1];
    arms.push({ arm_id: `${rid}__f${bits.join("")}`, rule, development: devFor(bits),
      factorial: { rule: rid, f1_competition: !!bits[0], f2_budget: !!bits[1],
        f3_structural: !!bits[2], f4_critical: !!bits[3] } });
  }
}

const manifest = {
  experiment: { name: "stage2_factorial", seed: 20260825, paired_randomness: true,
    notes: "Spec section 31 developmental 2^4 factorial on the Stage-1 top rules, Mode II. All-off cells = the rules' stage1_mode2 arms (same seed/evo settings). Family wedge; last-quarter champion score; effects vs all-off with bootstrap CIs." },
  simulation: { neurons: 8, signed_mask: true, dales_law: false, initial_density: 0.5,
    nonlin: "relu", update_clip: 5, inner_steps: 50, heldout_examples: 48,
    task_families: ["wedge"] },
  sweep: { mode: "co_evolution", seeds: 8, generations: 200, generation_log_stride: 5,
    evo: { pop: 20, restarts: 3, op_rate: 0.7, alpha: 0 }, arms },
  logging: { per_sample: false },
};

const out = join(REPO, "sweep", "manifests", "stage2_factorial.json");
writeFileSync(out, JSON.stringify(manifest, null, 2));
console.log(`wrote ${out}: ${arms.length} arms x 8 seeds = ${arms.length * 8} evolution runs`);
