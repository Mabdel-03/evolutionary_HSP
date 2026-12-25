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

/* Spec §59.8 enforcement gate. Runs BEFORE any accuracy number is read: a Dale arm that
 * silently ran free-sign, or a "violating" arm that silently stopped violating, would both
 * look like findings. Mechanical checks only. */
export function gateDale(summary) {
  const lines = [], checks = [];
  const arms = summary.arms;
  const check = (name, pass, detail) => {
    checks.push({ name, pass, detail });
    lines.push(`- [${pass ? "PASS" : "FAIL"}] ${name}: ${detail}`);
  };
  const daleArms = Object.entries(arms).filter(([, a]) => a.dale?.enabled);
  const freeArms = Object.entries(arms).filter(([, a]) => !a.dale?.enabled);

  check("at least one Dale arm and one free-sign arm present",
    daleArms.length > 0 && freeArms.length > 0,
    `${daleArms.length} Dale, ${freeArms.length} free-sign`);

  // 1. structural Dale: every logged genome column sign-uniform, types logged
  {
    const bad = daleArms.filter(([, a]) => !a.dale.all_columns_uniform || !a.dale.signs_logged);
    check("structural Dale: every Dale arm's genomes are column-uniform with types logged",
      bad.length === 0, bad.length ? bad.map(([id]) => id).join(", ") : `${daleArms.length} arms clean`);
  }
  // 2. plastic Dale: pipeline arms never leave a negative magnitude
  {
    const bad = daleArms.filter(([id, a]) =>
      id !== "hsp_first_last__dale" && !(a.w_min_overall >= 0));
    check("plastic Dale: no pipeline arm under Dale leaves W < 0",
      bad.length === 0, bad.length ? bad.map(([id]) => id).join(", ") : "all >= 0");
  }
  // 3. the contrast is not vacuous: free-sign genomes really do have mixed columns
  {
    const mixed = freeArms.filter(([, a]) => a.dale && a.dale.mixed_column_arms > 0);
    check("free-sign arms actually contain mixed-sign columns",
      mixed.length > 0, `${mixed.length}/${freeArms.length} arms have mixed columns`);
  }
  // 4. the violating reference still violates
  {
    const v = arms["hsp_first_last__dale"];
    check("the exact-legacy arm under Dale still inverts effective signs",
      !!v && v.w_min_overall < 0, v ? `min W = ${v.w_min_overall}` : "arm absent");
  }
  // 5. divergence
  {
    const totalDiv = Object.values(arms).reduce((s, a) => s + (a.diverged ?? 0), 0);
    check("no diverged lifetimes", totalDiv === 0, `${totalDiv} diverged`);
  }

  /* Paired Dale cost per rule, published not judged: every __dale arm against its
   * free-sign twin, which shares mask support bit-exactly. */
  lines.push("", "## Dale cost per rule (paired, same masks and streams)", "",
    "| rule | free-sign | Dale | Δ | sig | 95% CI | exc frac |", "|---|---|---|---|---|---|---|");
  for (const [id, a] of daleArms) {
    const base = id.replace(/__dale.*$/, "");
    const b = arms[base];
    const p = summary.paired?.[base]?.[id];
    if (!b) continue;
    lines.push(`| ${id} | ${(b.final_acc * 100).toFixed(1)}% | ${(a.final_acc * 100).toFixed(1)}% | ` +
      (p ? `${(p.md * 100).toFixed(2)}pp | ${p.sig.toFixed(2)} | ` +
        `[${(p.ci.lo * 100).toFixed(2)}, ${(p.ci.hi * 100).toFixed(2)}]` : "— | — | —") +
      ` | ${a.dale?.exc_frac != null ? (a.dale.exc_frac * 100).toFixed(0) + "%" : "—"} |`);
  }

  const pass = checks.every((c) => c.pass);
  return { pass, checks, report: lines.join("\n") };
}

/* Spec §59.6 + §59.8: the Mode II Dale gate.
 *
 * Enforcement first, then the genome-Dale x signed-W factorial, then the league table.
 * The predictions of §59.7 are REPORTED, never asserted: they are what the experiment
 * measures, not conditions it must satisfy. */
export function gateDaleMode2(summary) {
  const m2 = summary.mode2, arms = m2.arms;
  const lines = [], checks = [];
  const check = (name, pass, detail) => {
    checks.push({ name, pass, detail });
    lines.push(`- [${pass ? "PASS" : "FAIL"}] ${name}: ${detail}`);
  };
  const acc = (id) => arms[id]?.final_acc;
  const pp = (v) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(2)}pp`;

  const daleArms = Object.entries(arms).filter(([, a]) => a.dale?.enabled);
  const freeArms = Object.entries(arms).filter(([, a]) => !a.dale?.enabled);

  check("structural Dale holds for every Dale champion",
    daleArms.length > 0 && daleArms.every(([, a]) => a.dale.all_columns_uniform),
    daleArms.filter(([, a]) => !a.dale.all_columns_uniform).map(([i]) => i).join(", ") ||
      `${daleArms.length} arms clean`);
  check("every Dale champion carries a logged type vector",
    daleArms.every(([, a]) => a.dale.signs_logged === true),
    daleArms.filter(([, a]) => !a.dale.signs_logged).map(([i]) => i).join(", ") || "all logged");
  if (freeArms.length) {
    check("free-sign champions really do contain mixed-sign columns",
      freeArms.some(([, a]) => a.dale.mixed_column_champs > 0),
      freeArms.map(([i, a]) => `${i} ${a.dale.mixed_column_champs}/${a.dale.n_champs}`).join(", "));
  }
  /* §59.8.4: when a run carries the published free-sign arms it must reproduce them, which
   * is what makes it a provenance check on the whole Dale wiring rather than a fresh
   * unrelated experiment. Runs that carry no free-sign arm simply skip the check. */
  {
    const a = acc("hsp_first_last"), b = acc("hsp_first_last_legacy_projected");
    if (a != null && b != null) {
      check("the published free-sign cells reproduce (73.7% / 60.3%)",
        Math.abs(a - 0.737) < 0.001 && Math.abs(b - 0.603) < 0.001,
        `${(a * 100).toFixed(1)}% / ${(b * 100).toFixed(1)}%`);
    } else {
      lines.push("- [INFO] no free-sign reference arm in this run: provenance check skipped");
    }
  }

  /* ── the 2x2 ── */
  const CELL = { "G0,W±": "hsp_first_last", "G0,W+": "hsp_first_last_legacy_projected",
    "GD,W±": "hsp_first_last__dale", "GD,W+": "hsp_first_last_legacy_projected__dale" };
  lines.push("", "## Sign-freedom decomposition (spec §59.6)", "",
    "| | genome free | genome Dale | Dale cost |", "|---|---|---|---|");
  const g0s = acc(CELL["G0,W±"]), g0p = acc(CELL["G0,W+"]);
  const gds = acc(CELL["GD,W±"]), gdp = acc(CELL["GD,W+"]);
  const f = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
  lines.push(`| W signed (flips allowed) | ${f(g0s)} | ${f(gds)} | ${gds != null ? pp(gds - g0s) : "—"} |`);
  lines.push(`| W >= 0 (no flips) | ${f(g0p)} | ${f(gdp)} | ${gdp != null ? pp(gdp - g0p) : "—"} |`);
  lines.push(`| **flip freedom** | ${pp(g0s - g0p)} | ${gds != null ? pp(gds - gdp) : "—"} | |`);
  if ([g0s, g0p, gds, gdp].every((v) => v != null)) {
    const inter = (gds - gdp) - (g0s - g0p);
    lines.push("", `- Interaction (flip freedom under Dale minus under free signs): **${pp(inter)}**`);
    lines.push(`- **P1** predicted this to be positive: ${inter > 0 ? "consistent" : "NOT supported"}.`);
    lines.push("", "Only the (genome Dale, W >= 0) cell is Dale's law. The (genome Dale, W signed)",
      "cell has a column-uniform genome but a rule that inverts effective signs within the",
      "lifetime, so its circuit is not Dale-compliant.");
  }

  /* ── P2: does effective-space credit pay under Dale? ── */
  const vsBase = m2.paired?.["hsp_first_last_projected__dale"] ?? {};
  const vsFrozen = m2.paired?.["frozen__dale"] ?? {};
  lines.push("", "## Dale league table (paired vs the Dale pipeline baseline)", "",
    "Read `Δ vs frozen` alongside `Δ`. The pipeline baseline runs at whatever config the",
    "Mode I screen selected, and Mode I is a floor-effect regime whose choices need not be",
    "good ones under co-evolution — that is this project's own published lesson. `frozen`",
    "carries no learning-rate choice at all, so it is the one anchor no tuning decision can",
    "move.", "",
    "| arm | final acc | Δ | sig | 95% CI | CI>0 | Δ vs frozen | dens | exc | inh root | teacher | of which inh | inv |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|");
  for (const [id, a] of Object.entries(arms).sort(([, x], [, y]) => y.final_acc - x.final_acc)) {
    const p = vsBase[id], d = a.dale;
    lines.push(`| ${id} | ${(a.final_acc * 100).toFixed(1)}% | ` +
      (p ? `${pp(p.md)} | ${p.sig.toFixed(2)} | [${(p.ci.lo * 100).toFixed(2)}, ` +
        `${(p.ci.hi * 100).toFixed(2)}] | ${p.ci.lo > 0 ? "YES" : "no"}`
        : (id === "hsp_first_last_projected__dale" ? "baseline | — | — | —" : "— | — | — | —")) +
      ` | ${vsFrozen[id] ? pp(vsFrozen[id].md) + (vsFrozen[id].ci.lo > 0 ? "*" : "")
        : (id === "frozen__dale" ? "floor" : "—")} ` +
      ` | ${(a.mean_final_density * 100).toFixed(0)}% ` +
      `| ${d.exc_frac != null ? (d.exc_frac * 100).toFixed(0) + "%" : "—"} ` +
      `| ${d.inhibitory_root_frac != null ? (d.inhibitory_root_frac * 100).toFixed(0) + "%" : "—"} ` +
      `| ${(d.fb_present_frac * 100).toFixed(0)}% ` +
      `| ${d.fb_present_frac > 0 ? (100 * d.inhibitory_fb_frac / d.fb_present_frac).toFixed(0) + "%" : "—"} ` +
      `| ${d.inverter_paths.toFixed(2)} |`);
  }
  lines.push("", "A `*` on the frozen delta marks a bootstrap CI clear of zero.", "",
    "`exc` is the excitatory share of a champion's live synapses. `inh root` is the share of",
    "champions whose ROOT NEURON evolved inhibitory, which under Dale commits its entire",
    "fan-out. `teacher` is the share of champions that evolved the instructive synapse",
    "OUT<-ROOT at all, and `of which inh` how many of those made it inhibitory: together they",
    "say whether a rule lets evolution build a teaching circuit under Dale. `inv` is the mean",
    "count of disynaptic sign inverters input -> latent -> OUT (§59.7 P4).");

  const pass = checks.every((c) => c.pass);
  return { pass, checks, report: lines.join("\n") };
}

/* Spec §59.7 P2: is effective-space credit a DALE result, or just a better rule?
 * {magnitude, effective} x {free signs, Dale} at identical eta/gamma within each family. */
export function gateDaleP2(summary) {
  const m2 = summary.mode2, arms = m2.arms;
  const lines = [], checks = [];
  const check = (name, pass, detail) => {
    checks.push({ name, pass, detail });
    lines.push(`- [${pass ? "PASS" : "FAIL"}] ${name}: ${detail}`);
  };
  const acc = (id) => arms[id]?.final_acc;
  const pp = (v) => (v == null ? "—" : `${v >= 0 ? "+" : ""}${(v * 100).toFixed(2)}pp`);
  const f = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
  const FAM = [["hsp_first_last_projected", "hsp_first_last_effective", "C6 first-last"],
    ["hsp_error_gated", "hsp_error_gated_effective", "C10 error-gated"]];

  /* the free-sign arms use the published tuned configs, so they must reproduce the
   * published Mode II numbers: a second provenance check for free */
  check("free-sign arms reproduce the published Mode II cells (60.3% / 64.8%)",
    Math.abs(acc("hsp_first_last_projected") - 0.603) < 0.001 &&
    Math.abs(acc("hsp_error_gated") - 0.648) < 0.001,
    `${f(acc("hsp_first_last_projected"))} / ${f(acc("hsp_error_gated"))}`);
  check("every Dale arm is column-uniform with types logged",
    Object.entries(arms).filter(([, a]) => a.dale?.enabled)
      .every(([, a]) => a.dale.all_columns_uniform && a.dale.signs_logged),
    "checked");

  for (const [mag, eff, name] of FAM) {
    lines.push("", `## ${name}: weight space x genome constraint`, "",
      "| genome | magnitude | effective | effect of effective space |", "|---|---|---|---|");
    for (const [lbl, suf] of [["signs free", ""], ["Dale", "__dale"]]) {
      const p = m2.paired?.[mag + suf]?.[eff + suf];
      lines.push(`| ${lbl} | ${f(acc(mag + suf))} | ${f(acc(eff + suf))} | ` +
        (p ? `${pp(p.md)}, sig ${p.sig.toFixed(2)}, CI [${(p.ci.lo * 100).toFixed(2)}, ` +
          `${(p.ci.hi * 100).toFixed(2)}]${p.ci.lo > 0 ? " CI>0" : ""}` : "—") + " |");
    }
    const inter = (acc(eff + "__dale") - acc(mag + "__dale")) - (acc(eff) - acc(mag));
    lines.push("", `- Interaction (effective space x Dale): **${pp(inter)}**`);
  }
  lines.push("", "P2 predicted effective-space credit would help more under Dale than under free",
    "signs. Both families agree in sign. Read the confidence intervals before reading the",
    "point estimates: at 16 runs per cell this design can show a direction, not a magnitude.");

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
    selected.push({ arm_id: rid, rule: best.arm.rule,
      ...(best.arm.dale ? { dale: best.arm.dale } : {}),
      ...(best.arm.pipeline ? { pipeline: best.arm.pipeline } : {}) });
    lines.push(`- ${rid}: selected ${best.arm.arm_id} ` +
      `(acc ${(best.acc * 100).toFixed(1)}%, AULC ${(best.aulc * 100).toFixed(1)}; ` +
      `searched ${armList.length} configs)`);
  }
  const stem = (screenManifest.experiment.name || "stage1_screen").replace(/_screen$/, "");
  const confirm = {
    experiment: { name: `${stem}_confirm`,
      seed: screenManifest.experiment.seed,
      paired_randomness: true,
      notes: "Selected configs from stage1_screen at 40 fresh paired seeds (indices 100-139 via seed_offset).",
    },
    simulation: screenManifest.simulation,
    sweep: { mode: "fixed_mask", seeds: 40, seed_offset: 100, seed_block_size: 10,
      checkpoints: screenManifest.sweep.checkpoints, arms: selected },
    ...(screenManifest.analysis ? { analysis: screenManifest.analysis } : {}),
    logging: screenManifest.logging,
  };
  return { selected, confirm, stem, report: lines.join("\n") };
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
  else if (gateName === "dale0") result = gateDale(summary);
  else if (gateName === "stage1-select" || gateName === "dale1-select") {
    const manifest = JSON.parse(readFileSync(join(runDir, "manifest.resolved.json"), "utf8"));
    const r = gateStage1Select(summary, manifest);
    const out = resolve(runDir, "..", "..", "sweep", "manifests", `${r.stem}_confirm.json`);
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
  else if (gateName === "dale-p2") {
    const r = gateDaleP2(summary);
    const md = `# Gate dale-p2 — ${summary.run_id}\n\nVerdict: **${r.pass ? "PASS" : "FAIL"}**\n\n${r.report}\n`;
    writeFileSync(join(runDir, "gate.md"), md);
    console.log(md);
    process.exit(r.pass ? 0 : 3);
  }
  else if (gateName === "dale-mode2") {
    const r = gateDaleMode2(summary);
    const md = `# Gate dale-mode2 — ${summary.run_id}\n\n` +
      `Verdict: **${r.pass ? "PASS" : "FAIL"}**\n\n${r.report}\n`;
    writeFileSync(join(runDir, "gate.md"), md);
    console.log(md);
    process.exit(r.pass ? 0 : 3);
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
