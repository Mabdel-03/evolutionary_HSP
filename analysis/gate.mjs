/* Decision gates between sweep stages — pre-registered, scripted, reviewable.
 *
 *   node analysis/gate.mjs results/<run_id> --gate stage0
 *
 * Reads summary.json (runs aggregate first if missing), prints the verdict, and writes
 * results/<run_id>/gate.md. Gate definitions live HERE, in code committed before the
 * data existed — not in post-hoc judgment. */
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";

function fmtPd(p) {
  if (!p) return "n/a";
  return `md=${p.md >= 0 ? "+" : ""}${(p.md * 100).toFixed(2)}pp sig=${p.sig.toFixed(2)} ` +
    `CI[${(p.ci.lo * 100).toFixed(2)}, ${(p.ci.hi * 100).toFixed(2)}]pp n=${p.n}`;
}

export function gateStage0(summary) {
  const lines = [], checks = [];
  const arms = summary.arms;
  const vsProj = summary.paired["hsp_first_last_projected"] ?? {};
  const vsLegacy = summary.paired["hsp_first_last"] ?? {};

  const check = (name, pass, detail) => {
    checks.push({ name, pass, detail });
    lines.push(`- [${pass ? "PASS" : "FAIL"}] ${name}: ${detail}`);
  };

  // 1. The plan-registered criterion: DIRECT paired oracle-vs-frozen delta on held-out
  // accuracy at 50 samples, sig >= 3 and bootstrap CI excluding 0.
  {
    const o = (summary.paired["frozen"] ?? {})["oracle_gradient"];
    check("oracle beats frozen (direct paired, sig >= 3, CI > 0)",
      !!o && o.md > 0 && o.sig >= 3 && o.ci.lo > 0, fmtPd(o));
  }
  // 2. random_norm_matched must NOT beat the projected baseline (content-vs-energy)
  {
    const r = vsProj["random_norm_matched"];
    check("random_norm_matched <= projected baseline (sig(md>0) < 2)",
      !!r && !(r.md > 0 && r.sig >= 2), fmtPd(r));
  }
  // 3. root-injection success rate on HSP arms
  {
    const rate = arms["hsp_first_last_projected"]?.root_injection_rate;
    check("root-injection success > 50% of samples (else promote reserved-injection control)",
      rate != null && rate > 0.5, `rate=${(rate * 100).toFixed(1)}%`);
  }
  // 4. the three-baseline decomposition, published not judged
  {
    const lp = vsLegacy["hsp_first_last_legacy_projected"];
    const pp = vsLegacy["hsp_first_last_projected"];
    lines.push(`- [INFO] projection effect (legacy_projected vs legacy): ${fmtPd(lp)}`);
    lines.push(`- [INFO] pipeline+streams effect (pipeline_projected vs legacy): ${fmtPd(pp)}`);
    const ri = vsProj["hsp_first_last_reserved_injection"];
    lines.push(`- [INFO] reserved-injection vs projected: ${fmtPd(ri)}`);
  }
  // 5. divergence
  {
    const totalDiv = Object.values(arms).reduce((s, a) => s + (a.diverged ?? 0), 0);
    check("no diverged lifetimes", totalDiv === 0, `${totalDiv} diverged`);
  }

  const pass = checks.every((c) => c.pass);
  return { pass, checks, report: lines.join("\n") };
}

/* Stage 1 config selection (spec §30.3): per rule, the best grid point by mean held-out
 * accuracy at the 50-sample checkpoint, tiebreak AULC. Emits stage1_confirm.json with
 * the selected configs at 40 FRESH paired seeds (indices disjoint from the screen's) as
 * a reviewable file, and reports the searched grid per rule (spec §51). */
export function gateStage1Select(summary, screenManifest) {
  const byRule = new Map();
  for (const arm of screenManifest.sweep.arms) {
    const rid = arm.rule.id;
    if (!byRule.has(rid)) byRule.set(rid, []);
    byRule.get(rid).push(arm);
  }
  const lines = [], selected = [];
  for (const [rid, armList] of byRule) {
    let best = null;
    for (const arm of armList) {
      const s = summary.arms[arm.arm_id];
      if (!s) continue;
      const cand = { arm, acc: s.final_acc, aulc: s.aulc };
      if (!best || cand.acc > best.acc + 1e-12 ||
          (Math.abs(cand.acc - best.acc) <= 1e-12 && cand.aulc > best.aulc)) best = cand;
    }
    if (!best) continue;
    selected.push({ arm_id: rid, rule: best.arm.rule });
    lines.push(`- ${rid}: selected ${best.arm.arm_id} ` +
      `(acc ${(best.acc * 100).toFixed(1)}%, AULC ${(best.aulc * 100).toFixed(1)}; ` +
      `searched ${armList.length} configs)`);
  }
  const confirm = {
    experiment: { name: "stage1_confirm",
      seed: screenManifest.experiment.seed,
      paired_randomness: true,
      notes: "Selected configs from stage1_screen at 40 fresh paired seeds (indices 100-139 via seed_offset).",
    },
    simulation: screenManifest.simulation,
    sweep: { mode: "fixed_mask", seeds: 40, seed_offset: 100, seed_block_size: 10,
      checkpoints: screenManifest.sweep.checkpoints, arms: selected },
    logging: screenManifest.logging,
  };
  return { selected, confirm, report: lines.join("\n") };
}

/* Stage 1 ranking on the confirmation set: paired delta vs the pipeline-projected
 * baseline; top-3 = largest deltas whose bootstrap 95% CI excludes 0; pre-registered
 * fallback = two largest point estimates; C7 graduates regardless (spec §32 needs it). */
export function gateStage1Rank(summary) {
  const vsProj = summary.paired["hsp_first_last_projected"] ?? {};
  const CONTROLS = new Set(["frozen", "oracle_gradient", "hsp_first_last",
    "hsp_first_last_legacy_projected", "hsp_first_last_reserved_injection",
    "random_norm_matched"]);
  const ranked = Object.entries(vsProj)
    .filter(([armId]) => !CONTROLS.has(armId))
    .sort(([, a], [, b]) => b.md - a.md);
  const lines = ["| arm | Δacc vs baseline | sig | 95% CI | CI>0 |", "|---|---|---|---|---|"];
  for (const [armId, p] of ranked) {
    lines.push(`| ${armId} | ${(p.md * 100).toFixed(2)}pp | ${p.sig.toFixed(2)} | ` +
      `[${(p.ci.lo * 100).toFixed(2)}, ${(p.ci.hi * 100).toFixed(2)}] | ${p.ci.lo > 0 ? "YES" : "no"} |`);
  }
  let top = ranked.filter(([, p]) => p.md > 0 && p.ci.lo > 0).slice(0, 3).map(([id]) => id);
  let fallback = false;
  if (top.length < 2) { top = ranked.slice(0, 2).map(([id]) => id); fallback = true; }
  if (!top.includes("hsp_late_only") && ranked.some(([id]) => id === "hsp_late_only")) {
    top.push("hsp_late_only");
    lines.push("", "- C7 hsp_late_only graduates regardless of rank (pre-registered: the 11-arm sweep requires it).");
  }
  lines.push("", `Top rules${fallback ? " (FALLBACK: no CI-qualified winners — largest point estimates)" : ""}: ${top.join(", ")}`);
  return { top, fallback, report: lines.join("\n") };
}

async function main() {
  const runDir = resolve(process.argv[2]);
  const gateName = process.argv.includes("--gate")
    ? process.argv[process.argv.indexOf("--gate") + 1] : "stage0";
  if (!existsSync(join(runDir, "summary.json"))) {
    console.error("summary.json missing — run analysis/aggregate.mjs first");
    process.exit(1);
  }
  const summary = JSON.parse(readFileSync(join(runDir, "summary.json"), "utf8"));
  let result;
  if (gateName === "stage0") result = gateStage0(summary);
  else if (gateName === "stage1-select") {
    const manifest = JSON.parse(readFileSync(join(runDir, "manifest.resolved.json"), "utf8"));
    const r = gateStage1Select(summary, manifest);
    const out = resolve(runDir, "..", "..", "sweep", "manifests", "stage1_confirm.json");
    writeFileSync(out, JSON.stringify(r.confirm, null, 2));
    console.log(r.report);
    console.log(`\nwrote ${out} (${r.selected.length} selected configs, 40 fresh seeds)`);
    writeFileSync(join(runDir, "gate.md"),
      `# Gate stage1-select — ${summary.run_id}\n\n${r.report}\n`);
    return;
  }
  else if (gateName === "stage1-rank") {
    const r = gateStage1Rank(summary);
    const md = `# Gate stage1-rank — ${summary.run_id}\n\n${r.report}\n`;
    writeFileSync(join(runDir, "gate.md"), md);
    console.log(md);
    return;
  }
  else if (gateName === "stage1-mode2") {
    const m2 = summary.mode2;
    const vsProj = m2.paired["hsp_first_last_projected"] ?? {};
    const lines = ["| arm | final acc (last-quarter champions) | Δ vs baseline | sig | 95% CI | CI>0 | dens |",
      "|---|---|---|---|---|---|---|"];
    const rankable = Object.entries(m2.arms)
      .sort(([, a], [, b]) => b.final_acc - a.final_acc);
    for (const [armId, a] of rankable) {
      const p = vsProj[armId];
      lines.push(`| ${armId} | ${(a.final_acc * 100).toFixed(1)}% | ` +
        (p ? `${(p.md * 100).toFixed(2)}pp | ${p.sig.toFixed(2)} | ` +
             `[${(p.ci.lo * 100).toFixed(2)}, ${(p.ci.hi * 100).toFixed(2)}] | ${p.ci.lo > 0 ? "YES" : "no"}`
           : "baseline | — | — | —") +
        ` | ${(a.mean_final_density * 100).toFixed(0)}% |`);
    }
    const md = `# Gate stage1-mode2 — ${summary.run_id}\n\n${lines.join("\n")}\n`;
    writeFileSync(join(runDir, "gate.md"), md);
    console.log(md);
    return;
  }
  else throw new Error(`unknown gate ${gateName}`);

  const header = `# Gate ${gateName} — ${summary.run_id}\n\nVerdict: **${result.pass ? "PASS" : "FAIL"}**\n\n`;
  const armTable = ["| arm | final acc | AULC | align | inj rate | clip rate |", "|---|---|---|---|---|---|",
    ...Object.entries(summary.arms).map(([id, a]) =>
      `| ${id} | ${(a.final_acc * 100).toFixed(1)}% | ${(a.aulc * 100).toFixed(1)} | ` +
      `${a.align != null && !isNaN(a.align) ? a.align.toFixed(3) : "—"} | ` +
      `${a.root_injection_rate != null ? (a.root_injection_rate * 100).toFixed(0) + "%" : "—"} | ` +
      `${a.clip_rate != null ? (a.clip_rate * 100).toFixed(0) + "%" : "—"} |`)].join("\n");
  const md = header + result.report + "\n\n## Arms\n\n" + armTable + "\n";
  writeFileSync(join(runDir, "gate.md"), md);
  console.log(md);
  process.exit(result.pass ? 0 : 3);
}

if (process.argv[1] && resolve(process.argv[1]).endsWith("gate.mjs")) {
  main().catch((e) => { console.error(e); process.exit(1); });
}
