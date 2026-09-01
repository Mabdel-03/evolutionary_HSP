/* E1 manifest validation and job expansion. The job (the resume unit) is one
 * (arm, task spec, evo seed) evolution; config_hash covers the arm, the simulation and
 * evo blocks, the generation count and the normalized spec. */
import { configHash } from "../jobs.mjs";
import { NONLINS } from "../../src/core/nonlin.js";
import { normalizeSpec } from "./tasks.mjs";
import { assertE1Rule } from "./evolve.mjs";

export function validateE1(manifest) {
  const errors = [];
  const err = (m) => errors.push(m);
  const ex = manifest.experiment, sim = manifest.simulation, sw = manifest.sweep;
  if (!ex?.name) err("experiment.name missing");
  if (!Number.isInteger(ex?.seed)) err("experiment.seed must be an integer");
  if (!sim) err("simulation block missing");
  if (!sw) err("sweep block missing");
  if (errors.length) return { ok: false, errors };
  if (!(sim.neurons >= 4)) err("simulation.neurons must be >= 4");
  if (!(sim.initial_density > 0 && sim.initial_density <= 1)) err("simulation.initial_density out of (0,1]");
  if (!(sim.inner_steps >= 1)) err("simulation.inner_steps must be >= 1");
  if (!(sim.heldout_examples >= 1)) err("simulation.heldout_examples must be >= 1");
  if (sim.nonlin !== undefined && !NONLINS[sim.nonlin]) err(`unknown simulation.nonlin ${sim.nonlin}`);
  if (sim.dales_law) err("E1 does not support dales_law");
  if (sw.mode !== "e1_geometry") err(`sweep.mode must be e1_geometry (got ${sw.mode})`);
  if (!(sw.seeds >= 1)) err("sweep.seeds must be >= 1");
  if (!(sw.generations >= 1)) err("sweep.generations must be >= 1");
  if (sw.generation_log_stride !== undefined && !(sw.generation_log_stride >= 1)) err("generation_log_stride must be >= 1");
  if (!sw.evo) err("sweep.evo block required");
  else {
    if (!(sw.evo.pop >= 4)) err("sweep.evo.pop must be >= 4");
    if (!(sw.evo.restarts >= 1)) err("sweep.evo.restarts must be >= 1");
    if (!(sw.evo.op_rate > 0 && sw.evo.op_rate < 1)) err("sweep.evo.op_rate out of (0,1)");
  }
  if (!Array.isArray(sw.tasks) || !sw.tasks.length) err("sweep.tasks must be a non-empty array");
  else {
    const labels = new Set();
    for (const t of sw.tasks) {
      try {
        const s = normalizeSpec(t);
        if (labels.has(s.label)) err(`duplicate task label ${s.label}`);
        labels.add(s.label);
      } catch (e) { err(e.message); }
    }
  }
  if (!Array.isArray(sw.arms) || !sw.arms.length) err("sweep.arms must be non-empty");
  else {
    const seen = new Set();
    for (const arm of sw.arms) {
      if (!arm.arm_id) { err("an arm is missing arm_id"); continue; }
      if (seen.has(arm.arm_id)) err(`duplicate arm_id ${arm.arm_id}`);
      seen.add(arm.arm_id);
      for (const k of Object.keys(arm)) {
        if (!["arm_id", "rule", "notes"].includes(k)) err(`arm ${arm.arm_id}: E1 admits plain rules only (key "${k}")`);
      }
      try { assertE1Rule(arm.rule?.id); } catch (e) { err(`arm ${arm.arm_id}: ${e.message}`); }
    }
  }
  return { ok: errors.length === 0, errors };
}

export function expandE1Jobs(manifest) {
  const sw = manifest.sweep, jobs = [];
  for (const arm of sw.arms) {
    for (let taskIdx = 0; taskIdx < sw.tasks.length; taskIdx++) {
      const spec = normalizeSpec(sw.tasks[taskIdx]);
      const hash = configHash({ arm, simulation: manifest.simulation, evo: sw.evo,
        generations: sw.generations, spec });
      for (let evoSeedIdx = 0; evoSeedIdx < sw.seeds; evoSeedIdx++) {
        jobs.push({ mode: "e1_geometry", jobId: `${arm.arm_id}__${spec.label}__e${evoSeedIdx}`,
          armId: arm.arm_id, arm, configHash: hash, evoSeedIdx, taskIdx, spec });
      }
    }
  }
  return jobs;
}
