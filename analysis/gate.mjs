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
