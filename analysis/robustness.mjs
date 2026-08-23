/* Spec §37 robustness probe over Mode II champions.
 *
 *   node analysis/robustness.mjs results/<mode2_run> [--arms a,b,c] [--out <dir>]
 *
 * For each champion mask (wedge family): accuracy after deleting 5/10/20% of its edges,
 * random vs targeted (targeted = highest trained |W| edges from an undamaged reference
 * lifetime — the "highest-efficacy" reading of §37). Each damaged mask is retrained from
 * scratch under the champion's own rule on paired streams and evaluated on 48 held-out
 * points; deltas are paired per champion. Deterministic: deletion draws come from named
 * counter streams keyed by (champIdx, level, variant).
 */
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { readShard } from "../sweep/logging.mjs";
import { mean } from "./stats.mjs";

const { mkStreams } = await import("../src/core/prng.js");
const { mkTask } = await import("../src/core/tasks.js");
const { setNONLIN } = await import("../src/core/nonlin.js");
const { evalHeldout, trainDispatch, trainWithRule } = await import("../src/plasticity/pipeline.js");

const LEGACY_IDS = ["hsp_first_last", "hsp_first_last_legacy_projected"];

function edgesOf(M) {
  const out = [];
  for (let i = 0; i < M.length; i++) for (let j = 0; j < M.length; j++)
    if (M[i][j] !== 0) out.push([i, j]);
  return out;
}
function nnz(M) { return edgesOf(M).length; }
function compositeGauss(n, a, b) { let left = n; return () => (left-- > 0 ? a() : b()); }

function trainAndEval(rule, M, N, task, S, ctxKey) {
  const eta = rule.eta ?? 0.05, gam = rule.gamma ?? 0.01;
  const gW = S.gauss("weights", ...ctxKey), gS = S.gauss("samples", ...ctxKey);
  let W;
  if (LEGACY_IDS.includes(rule.id)) {
    W = trainDispatch(rule.id)(M, N, 50, eta, gam, 5, task, compositeGauss(nnz(M), gW, gS)).W;
  } else {
    const params = Object.fromEntries(Object.entries(rule).filter(([k, v]) => k !== "id" && v !== undefined));
    W = trainWithRule(M, N, 50, eta, gam, 5, task, gS, {
      ruleId: rule.id, ruleParams: params, gInit: gW,
      ruleRng: S.uniform("rule", ...ctxKey) }).W;
  }
  return { W, acc: 1 - evalHeldout(W, M, N, 48, task, S.gauss("heldout", ...ctxKey)).err };
}

async function main() {
  const runDir = resolve(process.argv[2]);
  const armFilter = process.argv.includes("--arms")
    ? process.argv[process.argv.indexOf("--arms") + 1].split(",") : null;
  const manifest = JSON.parse(readFileSync(join(runDir, "manifest.resolved.json"), "utf8"));
  const armRule = Object.fromEntries(manifest.sweep.arms.map((a) => [a.arm_id, a.rule]));
  setNONLIN(manifest.simulation.nonlin ?? "relu");
  const N = manifest.simulation.neurons;

  const champs = [];
  for (const f of readdirSync(join(runDir, "raw"))) {
    if (!f.endsWith(".champions.jsonl.gz")) continue;
    for await (const c of readShard(join(runDir, "raw", f))) {
      if (c.family !== "wedge") continue;
      if (armFilter && !armFilter.includes(c.arm_id)) continue;
      champs.push(c);
    }
  }
  champs.sort((a, b) => a.arm_id.localeCompare(b.arm_id) || a.evo_seed - b.evo_seed);

  const LEVELS = [0.05, 0.1, 0.2];
  const results = [];
  for (let ci = 0; ci < champs.length; ci++) {
    const c = champs[ci];
    const rule = armRule[c.arm_id];
    const S0 = mkStreams(3737);
    const task = mkTask(S0.uniform("task", ci), "wedge");
    const ref = trainAndEval(rule, c.M, N, task, S0, [ci, 0, 0]);
    const ranked = edgesOf(c.M)
      .map(([i, j]) => ({ i, j, w: Math.abs(ref.W[i][j]) }))
      .sort((a, b) => b.w - a.w);
    for (const level of LEVELS) {
      const kDel = Math.max(1, Math.round(ranked.length * level));
      for (const variant of ["random", "targeted"]) {
        const M2 = c.M.map((r) => r.slice());
        if (variant === "targeted") {
          for (let q = 0; q < kDel; q++) M2[ranked[q].i][ranked[q].j] = 0;
        } else {
          const u = S0.uniform("delete", ci, Math.round(level * 100));
          const pool = edgesOf(c.M);
          for (let q = 0; q < kDel; q++) {
            const idx = Math.floor(u() * pool.length);
            const [i, j] = pool.splice(idx, 1)[0];
            M2[i][j] = 0;
          }
        }
        const probes = [];
        for (let s = 1; s <= 3; s++) {
          probes.push(trainAndEval(rule, M2, N, task, S0,
            [ci, Math.round(level * 100), variant === "targeted" ? 1000 + s : s]).acc);
        }
        results.push({ arm_id: c.arm_id, evo_seed: c.evo_seed, level, variant,
          acc: mean(probes), ref_acc: ref.acc, delta: mean(probes) - ref.acc });
      }
    }
  }
  const summary = {};
  for (const r of results) {
    const key = `${r.arm_id}|${r.level}|${r.variant}`;
    if (!summary[key]) summary[key] = [];
    summary[key].push(r.delta);
  }
  const lines = ["| arm | deletion | random Δacc | targeted Δacc |", "|---|---|---|---|"];
  const arms = [...new Set(results.map((r) => r.arm_id))];
  for (const a of arms) for (const level of LEVELS) {
    const rnd = summary[`${a}|${level}|random`], tgt = summary[`${a}|${level}|targeted`];
    lines.push(`| ${a} | ${level * 100}% | ${(mean(rnd) * 100).toFixed(1)}pp | ${(mean(tgt) * 100).toFixed(1)}pp |`);
  }
  writeFileSync(join(runDir, "robustness.json"), JSON.stringify({ results }, null, 2));
  writeFileSync(join(runDir, "robustness.md"),
    `# Robustness (§37) — ${manifest.run_id}\n\n${lines.join("\n")}\n`);
  console.log(lines.join("\n"));
}

main().catch((e) => { console.error(e); process.exit(1); });
