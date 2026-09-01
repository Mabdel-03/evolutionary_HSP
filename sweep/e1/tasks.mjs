/* E1 task specifications: a task family plus the geometry knobs that tasks.js keeps in
 * module globals (wedge half-width, label-noise rate).
 *
 * mkTask snapshots TASK_WEDGE and TASK_NOISE into the task object at creation and labelOf
 * reads the object, so setting the globals around one mkTask call is sufficient and leaves
 * no state behind (restored in `finally`). The default spec of a family reproduces
 * mkTask(r, family) bit-exactly, which is what lets E1 at the default wedge and teacher
 * specs replay the published stage1_mode2 trajectories (tests/e1.test.js). */
import { mkTask, TASK_WEDGE, TASK_NOISE, setTASK_WEDGE, setTASK_NOISE, taskScan,
  taskMajority, taskCeiling } from "../../src/core/tasks.js";
import { mkRng } from "../../src/core/prng.js";

export const FAMILIES = ["half", "wedge", "nwedge", "teacher", "xor"];
const SPEC_KEYS = ["label", "family", "wedge", "noise"];

/* Half-widths are a rational multiple of pi, [num, den], so that the default [1, 3]
 * evaluates to exactly Math.PI / 3 (1 * x is exact). A decimal degree value converted
 * back to radians can differ in the last bit, and labelOf compares against the width. */
export function wedgeOf(spec) {
  if (!spec.wedge) return null;
  return spec.wedge[0] * Math.PI / spec.wedge[1];
}
export function wedgeDeg(spec) {
  const w = wedgeOf(spec);
  return w === null ? null : Math.round(w * 180 / Math.PI * 1e6) / 1e6;
}

export function normalizeSpec(spec) {
  if (!spec || typeof spec !== "object") throw new Error("E1 task spec must be an object");
  const tag = spec.label ?? "?";
  for (const k of Object.keys(spec)) {
    if (!SPEC_KEYS.includes(k)) throw new Error(`E1 task spec ${tag}: unknown key "${k}"`);
  }
  if (!FAMILIES.includes(spec.family)) throw new Error(`E1 task spec ${tag}: unknown family ${spec.family}`);
  if (typeof spec.label !== "string" || !/^[A-Za-z0-9]+$/.test(spec.label)) {
    throw new Error(`E1 task spec: label must be alphanumeric (got ${JSON.stringify(spec.label)})`);
  }
  const out = { label: spec.label, family: spec.family };
  const cone = spec.family === "wedge" || spec.family === "nwedge";
  if (spec.wedge !== undefined) {
    if (!cone) throw new Error(`E1 task spec ${tag}: wedge applies to wedge/nwedge only`);
    const w = spec.wedge;
    if (!Array.isArray(w) || w.length !== 2 || !Number.isInteger(w[0]) || !Number.isInteger(w[1])
      || !(w[0] > 0) || !(w[1] > 0) || !(w[0] / w[1] < 1)) {
      throw new Error(`E1 task spec ${tag}: wedge must be [num, den] with 0 < num/den < 1 (a fraction of pi)`);
    }
    out.wedge = [w[0], w[1]];
  } else if (cone) out.wedge = [1, 3];
  if (spec.noise !== undefined) {
    if (spec.family !== "nwedge") throw new Error(`E1 task spec ${tag}: noise applies to nwedge only`);
    if (!(spec.noise >= 0 && spec.noise < 0.5)) throw new Error(`E1 task spec ${tag}: noise outside [0, 0.5)`);
    out.noise = spec.noise;
  } else if (spec.family === "nwedge") out.noise = 0.15;
  return out;
}

/* One task drawn from stream r under the spec's geometry. Bit-identical to mkTask(r, family)
 * when the spec carries the family defaults, and stateless: the globals are restored
 * before returning even if mkTask throws. */
export function mkTaskSpec(r, spec) {
  const w0 = TASK_WEDGE, p0 = TASK_NOISE;
  try {
    if (spec.wedge) setTASK_WEDGE(wedgeOf(spec));
    if (spec.noise !== undefined) setTASK_NOISE(spec.noise);
    return mkTask(r, spec.family);
  } finally {
    setTASK_WEDGE(w0);
    setTASK_NOISE(p0);
  }
}

/* Geometry statistics of a spec, averaged over `draws` tasks from a fixed stream:
 *   crossings      label flips around the unit circle (the noiseless twin for nwedge,
 *                  since hashed label noise flips at every scan step)
 *   share          share of directions labelled +1 (the class balance)
 *   majority       accuracy of the constant majority answer
 *   line_ceiling   best half-plane through the origin, fit and scored on disjoint halves
 *   angle_ceiling  best function of direction alone, same protocol */
export function taskGeometry(spec, { draws = 24, n = 4000, scan = 2048 } = {}) {
  const r = mkRng(97531);
  const acc = { crossings: 0, share: 0, majority: 0, line: 0, angle: 0 };
  for (let k = 0; k < draws; k++) {
    const task = mkTaskSpec(r, spec);
    const twin = spec.family === "nwedge" ? { ...task, kind: "wedge" } : task;
    acc.crossings += taskScan(twin, scan).flips;
    acc.share += taskScan(task, scan).share;
    acc.majority += taskMajority(task, n, 24680 + k);
    acc.line += taskCeiling(task, n, 13579 + k, "line");
    acc.angle += taskCeiling(task, n, 13579 + k, "angle");
  }
  return { draws, crossings: acc.crossings / draws, share: acc.share / draws,
    majority: acc.majority / draws, line_ceiling: acc.line / draws, angle_ceiling: acc.angle / draws };
}
