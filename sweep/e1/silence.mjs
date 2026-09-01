/* Does the evolved champion's output neuron fire at all?
 *
 *   node sweep/e1/silence.mjs results/<run_id>   -> results/<run_id>/silence.json
 *
 * An output that never fires predicts -1 on every point, which on a cone task is the
 * majority answer. For every final champion (arm x task x seed) this trains one fresh
 * lifetime under the champion's own rule on a fresh task and counts, on 256 held-out
 * points, how often the output fired; a champion is "silent" when it never did. */
import { readFileSync, writeFileSync, readdirSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { readShard } from "../logging.mjs";
import { mkStreams } from "../../src/core/prng.js";
import { setNONLIN } from "../../src/core/nonlin.js";
import { buildEdges, runCircuit } from "../../src/core/circuit.js";
import { labelOf } from "../../src/core/tasks.js";
import { mkTaskSpec, normalizeSpec } from "./tasks.mjs";
import { plainLifetime } from "./evolve.mjs";

const SEED = 20260902, POINTS = 256;

async function main() {
  const runDir = resolve(process.argv[2] || "");
  if (!existsSync(join(runDir, "manifest.resolved.json"))) throw new Error("usage: node sweep/e1/silence.mjs results/<run_id>");
  const manifest = JSON.parse(readFileSync(join(runDir, "manifest.resolved.json"), "utf8"));
  const sim = manifest.simulation, N = sim.neurons;
  setNONLIN(sim.nonlin ?? "relu");
  const S = mkStreams(SEED);
  const out = { seed: SEED, points: POINTS, by_arm: {} };
  const files = readdirSync(join(runDir, "raw")).filter((f) => f.endsWith(".champions.jsonl.gz")).sort();
  manifest.sweep.arms.forEach((arm, ai) => {
    out.by_arm[arm.arm_id] = {};
    manifest.sweep.tasks.forEach((t, ti) => {
      out.by_arm[arm.arm_id][normalizeSpec(t).label] = { champions: 0, silent_champions: 0, out_fired: 0, points: 0 };
    });
  });
  for (const f of files) {
    for await (const c of readShard(join(runDir, "raw", f))) {
      const arm = manifest.sweep.arms.find((a) => a.arm_id === c.arm_id);
      const ai = manifest.sweep.arms.indexOf(arm), ti = c.task_idx, e = c.evo_seed;
      const spec = normalizeSpec(c.spec);
      const task = mkTaskSpec(S.uniform("task", ai, ti, e), spec);
      const W = plainLifetime(arm, sim, c.M, N, task, S, [ai, ti, e]);
      const g = S.gauss("heldout", ai, ti, e), E = buildEdges(c.M, N);
      let fired = 0;
      for (let k = 0; k < POINTS; k++) {
        const x1 = g(), x2 = g();
        if (runCircuit(W, c.M, N, x1, x2, labelOf(task, x1, x2), false, E).outputFired) fired++;
      }
      const rec = out.by_arm[c.arm_id][spec.label];
      rec.champions++; rec.points += POINTS; rec.out_fired += fired;
      if (fired === 0) rec.silent_champions++;
    }
  }
  for (const byTask of Object.values(out.by_arm)) for (const r of Object.values(byTask)) {
    r.out_fired_share = r.points ? r.out_fired / r.points : null;
    r.silent_share = r.champions ? r.silent_champions / r.champions : null;
  }
  writeFileSync(join(runDir, "silence.json"), JSON.stringify(out, null, 1));
  console.log(`wrote ${join(runDir, "silence.json")} (${files.length} champion shards)`);
}
main().catch((e) => { console.error(e); process.exit(1); });
