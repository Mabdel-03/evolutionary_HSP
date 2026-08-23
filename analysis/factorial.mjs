/* Stage 2 factorial analysis (spec §31).
 *
 *   node analysis/factorial.mjs results/<stage2_run> [results/<mode2_screen_run>]
 *
 * Builds, per rule, the 2^4 cell map over factors (f1 competition, f2 budget,
 * f3 structural=D4+D5, f4 critical period); the all-off cell (0000) comes from the
 * Mode II screen run (same experiment seed => same paired runs). Scores are the
 * pre-registered last-quarter mean champion accuracy per (evo_seed, family) run.
 * Emits main effects and 2-way interactions with seeded bootstrap CIs, per-cell paired
 * deltas vs all-off, and writes factorial.json + gate.md into the stage2 run dir.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { loadShardsBySuffix } from "./aggregate.mjs";
import { factorialEffects, pairedDelta, bootstrapCI, mean } from "./stats.mjs";

const FACTORS = ["competition", "budget", "structural", "critical"];

function runScores(rows, armId, lastQ) {
  const byRun = new Map();
  for (const r of rows) {
    if (r.arm_id !== armId || r.gen < lastQ) continue;
    const k = `${r.evo_seed}/${r.family}`;
    if (!byRun.has(k)) byRun.set(k, []);
    byRun.get(k).push(r.champ_err);
  }
  return new Map([...byRun].map(([k, v]) => [k, 1 - mean(v)]));
}

async function main() {
  const stage2Dir = resolve(process.argv[2]);
  const screenDir = resolve(process.argv[3] ?? "results/20260823_stage1_mode2_9e7e12adaf627822");
  const manifest = JSON.parse(readFileSync(join(stage2Dir, "manifest.resolved.json"), "utf8"));
  const G = manifest.sweep.generations, lastQ = G * 0.75;
  const seed = manifest.experiment.seed;
  const rows = await loadShardsBySuffix(stage2Dir, ".generations.jsonl.gz");
  const screenRows = await loadShardsBySuffix(screenDir, ".generations.jsonl.gz");

  const rules = [...new Set(manifest.sweep.arms.map((a) => a.factorial.rule))];
  const out = { run_id: manifest.run_id, factors: FACTORS, rules: {} };
  const lines = [];
  for (const rid of rules) {
    // screen arm ids equal the rule id; family filter: factorial ran wedge only
    const cells = new Map();
    const base = runScores(screenRows.filter((r) => r.family === "wedge"), rid, lastQ);
    cells.set("0000", base);
    for (const arm of manifest.sweep.arms) {
      if (arm.factorial.rule !== rid) continue;
      const bits = [arm.factorial.f1_competition, arm.factorial.f2_budget,
        arm.factorial.f3_structural, arm.factorial.f4_critical]
        .map((b) => (b ? "1" : "0")).join("");
      cells.set(bits, runScores(rows, arm.arm_id, lastQ));
    }
    const fx = factorialEffects(cells, FACTORS, { seed });
    // per-cell paired deltas vs all-off
    const perCell = {};
    for (const [bits, scores] of cells) {
      if (bits === "0000") continue;
      const a = [], b = [];
      for (const [k, v] of scores) if (base.has(k)) { a.push(v); b.push(base.get(k)); }
      if (a.length < 2) continue;
      const pd = pairedDelta(a, b);
      perCell[bits] = { ...pd, ci: bootstrapCI(a.map((v, i) => v - b[i]), { seed }),
        acc: mean(a) };
    }
    out.rules[rid] = { effects: fx, cells: perCell,
      base_acc: mean([...base.values()]) };

    lines.push(`\n## ${rid} (all-off: ${(out.rules[rid].base_acc * 100).toFixed(1)}%, n_runs ${fx.n_runs})`);
    lines.push(`| factor | main effect | 95% CI |`, `|---|---|---|`);
    for (const f of FACTORS) {
      const e = fx.main[f];
      lines.push(`| ${f} | ${(e.effect * 100).toFixed(2)}pp | [${(e.ci.lo * 100).toFixed(2)}, ${(e.ci.hi * 100).toFixed(2)}] |`);
    }
    const sigInts = Object.entries(fx.interactions)
      .filter(([, e]) => e.ci.lo > 0 || e.ci.hi < 0);
    if (sigInts.length) {
      lines.push(`| interaction | effect | 95% CI |`, `|---|---|---|`);
      for (const [k, e] of sigInts) {
        lines.push(`| ${k} | ${(e.effect * 100).toFixed(2)}pp | [${(e.ci.lo * 100).toFixed(2)}, ${(e.ci.hi * 100).toFixed(2)}] |`);
      }
    }
    const best = Object.entries(perCell).sort(([, a], [, b]) => b.md - a.md)[0];
    if (best) lines.push(`best cell vs all-off: ${best[0]} ` +
      `(${(best[1].md * 100).toFixed(2)}pp, CI [${(best[1].ci.lo * 100).toFixed(2)}, ${(best[1].ci.hi * 100).toFixed(2)}])`);
  }
  writeFileSync(join(stage2Dir, "factorial.json"), JSON.stringify(out, null, 2));
  const md = `# Stage 2 developmental factorial — ${manifest.run_id}\n` + lines.join("\n") + "\n";
  writeFileSync(join(stage2Dir, "gate.md"), md);
  console.log(md);
}

main().catch((e) => { console.error(e); process.exit(1); });
