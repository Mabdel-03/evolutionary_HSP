/* Manifest validator (spec §44 + runner-specific checks). JSON manifests only — the
 * spec's YAML examples transcribe 1:1 and a YAML parser would be this repo's first
 * dependency. Every rule is a named check; run.mjs refuses to start on errors. */
import { RULES } from "../src/plasticity/rules.js";

const LEGACY_IDS = ["hsp_first_last", "hsp_first_last_legacy_projected"];

export function knownRuleIds() {
  return [...Object.keys(RULES), ...LEGACY_IDS];
}

export function validate(manifest) {
  const errors = [], warnings = [];
  const err = (m) => errors.push(m);
  const warn = (m) => warnings.push(m);

  const ex = manifest.experiment, sim = manifest.simulation, sw = manifest.sweep;
  if (!ex?.name) err("experiment.name missing");
  if (!Number.isInteger(ex?.seed)) err("experiment.seed must be an integer");
  if (!sim) err("simulation block missing");
  if (!sw) err("sweep block missing");
  if (errors.length) return { ok: false, errors, warnings };

  if (sim.neurons < 4) err("simulation.neurons must be >= 4 (fixed roles use 0..3)");
  if (!(sim.initial_density > 0 && sim.initial_density <= 1)) err("simulation.initial_density out of (0,1]");
  if (sim.dales_law && !sim.signed_mask) err("dales_law requires signed_mask");
  if (!Array.isArray(sim.task_families) || sim.task_families.length === 0)
    err("simulation.task_families must be a non-empty array");
  for (const f of sim.task_families ?? []) {
    if (!["half", "wedge", "nwedge", "teacher", "xor"].includes(f)) err(`unknown task family: ${f}`);
    if (f === "xor") warn("quadrants/xor must not be a sole first-stage ranking task (spec §52)");
  }
  if (!(sim.inner_steps >= 1)) err("simulation.inner_steps must be >= 1");
  if (!(sim.heldout_examples >= 1)) err("simulation.heldout_examples must be >= 1");

  if (!["fixed_mask", "co_evolution", "transfer"].includes(sw.mode))
    err(`sweep.mode ${sw.mode}: implemented modes are fixed_mask, co_evolution, transfer`);
  if (sw.mode === "transfer") {
    if (!sw.champion_source_run) err("transfer mode requires sweep.champion_source_run");
    if (!(sw.transfer_seeds >= 1)) err("transfer mode requires sweep.transfer_seeds >= 1");
  }
  if (sw.mode !== "transfer" && !(sw.seeds >= 1)) err("sweep.seeds must be >= 1");
  if (!Array.isArray(sw.arms) || sw.arms.length === 0) err("sweep.arms must be non-empty");

  if (sw.mode === "fixed_mask") {
    const ck = sw.checkpoints ?? [];
    if (!ck.length) err("sweep.checkpoints must be non-empty");
    for (let i = 1; i < ck.length; i++) if (ck[i] <= ck[i - 1]) err("sweep.checkpoints must be strictly ascending");
    if (ck.length && ck[ck.length - 1] !== sim.inner_steps)
      err(`last checkpoint (${ck[ck.length - 1]}) must equal inner_steps (${sim.inner_steps})`);
  }
  if (sw.mode === "co_evolution") {
    if (!(sw.generations >= 1)) err("sweep.generations must be >= 1 for co_evolution");
    if (!sw.evo) err("sweep.evo block required for co_evolution");
    else {
      if (!(sw.evo.pop >= 4)) err("sweep.evo.pop must be >= 4");
      if (!(sw.evo.restarts >= 1)) err("sweep.evo.restarts must be >= 1");
      if (!(sw.evo.op_rate > 0 && sw.evo.op_rate < 1)) err("sweep.evo.op_rate out of (0,1)");
    }
  }

  const known = new Set(knownRuleIds());
  const seenArm = new Set();
  const gridCounts = new Map(); // rule family -> count of grid arms
  for (const arm of sw.arms ?? []) {
    if (!arm.arm_id) { err("an arm is missing arm_id"); continue; }
    if (seenArm.has(arm.arm_id)) err(`duplicate arm_id: ${arm.arm_id}`);
    seenArm.add(arm.arm_id);
    const rid = arm.rule?.id;
    if (!known.has(rid)) err(`arm ${arm.arm_id}: unknown rule.id ${rid}`);
    const devOn = new Set(Object.entries(arm.development ?? {})
      .filter(([, v]) => v && v.enabled !== false).map(([k]) => k));
    if (devOn.size) {
      if (LEGACY_IDS.includes(rid))
        err(`arm ${arm.arm_id}: developmental modules cannot combine with the exact-legacy arms (spec §11.2)`);
      // dependency rules (spec §44 + module design)
      if (devOn.has("synaptic_takeover") && !devOn.has("pruning_with_patience"))
        err(`arm ${arm.arm_id}: takeover requires pruning (spec §44)`);
      const cap = arm.development?.target_winner_cap;
      if (devOn.has("target_winner_cap")) {
        if (cap.k !== null && cap.k !== undefined && cap.k < 1)
          err(`arm ${arm.arm_id}: target_winner_cap.k < 1`);
        if ((cap.use_pruning_patience ?? cap.usePruningPatience ?? true) &&
            !devOn.has("pruning_with_patience"))
          err(`arm ${arm.arm_id}: winner cap in patience mode requires pruning_with_patience`);
      }
      const d4 = arm.development?.pruning_with_patience;
      if (devOn.has("pruning_with_patience") &&
          (d4.burden_weight ?? d4.burdenWeight ?? 0.2) > 0 && !devOn.has("axon_resource_budget"))
        err(`arm ${arm.arm_id}: pruning burden_weight > 0 requires axon_resource_budget (set it to 0 or enable D3)`);
      const d7 = arm.development?.critical_period;
      if (devOn.has("critical_period")) {
        const ge = d7.growth_end_fraction ?? d7.growthEndFraction ?? 0.25;
        const cl = d7.structural_close_fraction ?? d7.structuralCloseFraction ?? 0.75;
        if (!(ge >= 0 && ge <= 1 && cl >= 0 && cl <= 1)) err(`arm ${arm.arm_id}: critical-period fractions outside [0,1]`);
        if (ge > cl) err(`arm ${arm.arm_id}: growth_end_fraction > structural_close_fraction`);
      }
      const d6 = arm.development?.exuberant_growth;
      if (devOn.has("exuberant_growth") && sim.neurons > 16 && (d6.ongoing_growth ?? d6.ongoingGrowth))
        warn(`arm ${arm.arm_id}: ongoing growth at N>16 costs O(N^2) per sample — headless only`);
      if (devOn.has("pruning_with_patience") && !devOn.has("critical_period"))
        warn(`arm ${arm.arm_id}: within_target_quantile pruning always marks >=1 in-edge per receiver ` +
          `(ceil(q*d)>=1), so without critical_period closure every receiver drains toward in-degree 0 ` +
          `over a long lifetime — deliberate spec behavior (§20.6), but know it is on`);
    }
    if (arm.grid_point) gridCounts.set(rid, (gridCounts.get(rid) ?? 0) + 1);
    if (LEGACY_IDS.includes(rid)) {
      for (const k of Object.keys(arm.rule)) {
        if (!["id", "eta", "gamma"].includes(k))
          err(`arm ${arm.arm_id}: legacy arm accepts only eta/gamma params, got ${k}`);
      }
    }
  }
  if (gridCounts.size > 1) {
    const counts = [...gridCounts.values()];
    if (new Set(counts).size !== 1)
      err(`matched tuning budget violated (spec §30.3/§51): grid sizes ${JSON.stringify([...gridCounts.entries()])}`);
  }

  const est = sw.arms.length * sw.seeds * (sim.task_families?.length ?? 1);
  if (est > 200000) warn(`${est} lifetimes: consider splitting the run`);
  return { ok: errors.length === 0, errors, warnings };
}
