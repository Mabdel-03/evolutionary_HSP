/* E2 horizon analysis: the three answers, from summary.json + relearn.json (+ controls).
 *
 *   node sweep/e1/horizon.mjs results/<run_id>   -> results/<run_id>/horizon.json (+ tables on stdout)
 *
 * (b) Does a task become learnable given time? Per seed, from the inline checkpoint curve
 *     (32 fresh lifetimes x 256 points per checkpoint): above(g) = re-measured accuracy
 *     exceeds majority + 5 pp. A seed has JUMPED when above holds at the final two
 *     checkpoints; its jump generation is the first checkpoint g with above(g) and
 *     above(next(g)) after which above holds at a majority of the later checkpoints
 *     (single excursions and the oracle's early dense-mask transients do not count);
 *     seeds above somewhere but not at the end are transient. Counts carry exact
 *     Clopper-Pearson intervals, and the frozen arm's count on the same task is the
 *     empirical false-discovery rate printed beside every other arm.
 *     Confirmatory family (one-sided, exact sign-flip, Holm): on the target tasks, the
 *     end-window per-seed checkpoint accuracy contrasts C6 - C0, C6 - C7s, C6p - C7,
 *     C7s - C0; the same pairs as jump counts (exact McNemar, pooled over the tasks).
 * (c) Is late learning carried by the one-firing branch? Per jumped champion of C6 / C6p /
 *     C7s, the same draws retrained with the one-firing credit zeroed (no_one) and with the
 *     two-firing credit zeroed (no_two): own - no_one and own - no_two after the jump.
 *     Share LEVELS in jumped seeds (tick-partitioned, input-excluded), read against the
 *     pre-registered bands; a difference-in-differences of the share around each jump
 *     against the frozen twin and the arm's own non-jumping seeds; timing; the stratified
 *     Spearman (descriptive).
 * (a) Shares at horizon are in summary.json (windows, shares.delta_200_end); this script
 *     tabulates them for the arms where they can vary.
 * Everything outside the confirmatory family is exploratory and labelled so.
 *
 * Post-hoc sensitivity fields (added after review, always labelled): the registered jump
 * generation can reach back across long sub-threshold stretches when a long end plateau
 * makes the majority clause hold from an early pair; jump_gen_sustained is the first
 * consecutive pair after the last run of >= 3 consecutive below-threshold checkpoints, and
 * the necessity deltas are reported for both onsets. The necessity p is the pre-registered
 * binomial sign test (p_sign); the sign-flip p is kept beside it (p_flip). */
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { readShard } from "../logging.mjs";
import { stat, isNum, tCI, signFlipP, signTestP, clopperPearson, mcnemarExact, spearman, holm, fisherCI, detectableRho, meanOf,
  QUANTITIES, E2_QUANTITIES } from "./agg-common.mjs";

const CODE = { hsp_first_last: "C6", hsp_first_last_projected: "C6p", hsp_late_only: "C7", hsp_late_minus_early: "C8",
  hsp_error_gated: "C10", oracle_gradient: "C1", hebbian: "C2", frozen: "C0", hsp_late_only_signed: "C7s" };
const TARGET_TASKS = ["w45", "nw60", "xor"];
const JUMP_MARGIN = 0.05;
const MILESTONES = [200, 1000, 2000, 5000, 10000];
const CONFIRMATORY = [["hsp_first_last", "frozen"], ["hsp_first_last", "hsp_late_only_signed"],
  ["hsp_first_last_projected", "hsp_late_only"], ["hsp_late_only_signed", "frozen"]];
const FOREST = [["hsp_first_last", "hsp_late_only_signed"], ["hsp_first_last_projected", "hsp_late_only"],
  ["hsp_first_last", "hsp_first_last_projected"], ["hsp_late_only_signed", "frozen"], ["oracle_gradient", "hsp_first_last"],
  ["hebbian", "frozen"], ["hsp_error_gated", "hsp_late_only"], ["hsp_first_last", "frozen"]];
const ABLATED = ["hsp_first_last", "hsp_first_last_projected", "hsp_late_only_signed"];
const SHARE_LEVELS = ["err_share_mass", "err_share_neuron", "hf_mass", "hf_recv", "hf_neuron", "fired", "root_inj_share", "root_outdeg", "dens"];
const MASS_ARMS = ["hsp_first_last", "hsp_first_last_projected", "oracle_gradient", "hebbian"];
const PRESENT_MIN = 0.03;
const median = (a) => { const v = [...a].sort((x, y) => x - y); if (!v.length) return null; const m = v.length >> 1; return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2; };
const WARN = [];
const warn = (m) => { WARN.push(m); console.error("warning: " + m); };
const pct = (x) => (isNum(x) ? (100 * x).toFixed(1) : "--");
const pp = (x) => (isNum(x) ? (x >= 0 ? "+" : "") + (100 * x).toFixed(1) : "--");
const fmtP = (p) => (isNum(p) ? p.toFixed(4) : "--");

/* one-sided or two-sided paired contrast with the three statistics */
function contrast(a, b, { alternative = "two-sided" } = {}) {
  const d = [];
  for (let i = 0; i < a.length; i++) if (isNum(a[i]) && isNum(b[i])) d.push(a[i] - b[i]);
  if (d.length < 2) return { md: d.length ? d[0] : null, n: d.length, ci_t: null, p_exact: null, present: null, per_seed: d };
  const t = tCI(d);
  const p = d.length <= 20 ? signFlipP(d, { alternative }).p : null;
  const present = alternative === "greater" ? (t.lo > 0 && t.md >= PRESENT_MIN) : (t.lo > 0 || t.hi < 0) && Math.abs(t.md) >= PRESENT_MIN;
  return { md: t.md, se: t.se, n: d.length, ci_t: { lo: t.lo, hi: t.hi }, p_exact: p, present, seeds_up: d.filter((x) => x > 0).length, per_seed: d };
}
/* last upward crossing of `level` on (gens, values), interpolated in log10(gen) */
function lastUpCrossing(gens, vals, level) {
  let out = null;
  for (let i = 1; i < gens.length; i++) {
    if (!isNum(vals[i - 1]) || !isNum(vals[i])) continue;
    if (vals[i - 1] < level && vals[i] >= level) {
      const lg0 = Math.log10(Math.max(gens[i - 1], 1)), lg1 = Math.log10(Math.max(gens[i], 1));
      const f = (level - vals[i - 1]) / (vals[i] - vals[i - 1]);
      out = Math.round(Math.pow(10, lg0 + f * (lg1 - lg0)));
    }
  }
  if (out === null && isNum(vals[0]) && vals[0] >= level) out = gens[0];
  return out;
}

async function main() {
  const runDir = resolve(process.argv[2] || "");
  if (!existsSync(join(runDir, "summary.json"))) throw new Error("usage: node sweep/e1/horizon.mjs results/<run_id> (aggregate first)");
  const S = JSON.parse(readFileSync(join(runDir, "summary.json"), "utf8"));
  if (!S.e2) throw new Error("horizon.mjs needs an E2 summary (aggregate.mjs on a manifest with the E2 keys)");
  const RL = existsSync(join(runDir, "relearn.json")) ? JSON.parse(readFileSync(join(runDir, "relearn.json"), "utf8")) : null;
  if (!RL) throw new Error("relearn.json missing (the inline checkpoint curve)");
  const transferPath = join(runDir, "controls", "transfer_nw60.json");
  const TR = existsSync(transferPath) ? JSON.parse(readFileSync(transferPath, "utf8")) : null;
  const G = S.generations, arms = S.arms, tasks = S.task_order.filter((t) => arms.some((a) => S.by_arm[a].by_task[t].n_runs > 0));
  const completeTasks = tasks.filter((t) => arms.every((a) => S.by_arm[a].by_task[t].n_runs === S.seeds));
  for (const t of tasks) if (!completeTasks.includes(t)) warn(`task ${t} is incomplete (${arms.filter((a) => S.by_arm[a].by_task[t].n_runs !== S.seeds).length} arms short of ${S.seeds} seeds); its cells are exploratory`);
  if (!arms.includes("frozen")) warn("frozen arm absent: no empirical false-discovery reference");
  const gensRL = RL.checkpoints, nCk = gensRL.length;
  const cell = (a, t) => S.by_arm[a]?.by_task?.[t];
  const rlOf = (a, t) => RL.by_arm?.[a]?.[t] ?? null;
  const seedsOf = (a, t) => (rlOf(a, t) ? Object.keys(rlOf(a, t)).map(Number).sort((x, y) => x - y) : []);
  const thr = (t) => S.tasks[t].geometry.majority + JUMP_MARGIN;
  const lastK = Math.min(5, nCk);

  /* ── (b) per-seed jumps ─────────────────────────────────────────────────────── */
  const jumps = {};   // arm -> task -> { seeds: {seed: {...}}, k_end, k_transient, ... }
  for (const a of arms) {
    jumps[a] = {};
    for (const t of tasks) {
      const rl = rlOf(a, t);
      if (!rl) continue;
      const seeds = seedsOf(a, t), per = {};
      for (const s of seeds) {
        const cks = rl[s];
        if (!cks || cks.length !== nCk) continue;
        const acc = cks.map((c) => c.acc), above = acc.map((v) => isNum(v) && v > thr(t));
        const jumped = nCk >= 2 && above[nCk - 1] && above[nCk - 2];
        let jumpGen = null, pairSomewhere = false;
        for (let i = 0; i + 1 < nCk; i++) {
          if (!(above[i] && above[i + 1])) continue;
          pairSomewhere = true;
          const later = above.slice(i + 1);
          if (jumped && later.filter(Boolean).length > later.length / 2) { jumpGen = gensRL[i]; break; }
        }
        /* registered: transient = above somewhere but not at the end; the pair-based variant is kept */
        const transient = above.some(Boolean) && !jumped, transientPair = pairSomewhere && !jumped;
        /* post-hoc sensitivity onset: first consecutive pair after the last run of >= 3 below */
        let jumpGenSustained = null, belowAfter = null, maxBelowRun = null;
        if (jumped) {
          let lastGapEnd = -1, run = 0;
          for (let i = 0; i < nCk; i++) { if (!above[i]) { run++; if (run >= 3) lastGapEnd = i; } else run = 0; }
          for (let i = lastGapEnd + 1; i + 1 < nCk; i++) if (above[i] && above[i + 1]) { jumpGenSustained = gensRL[i]; break; }
          if (jumpGen !== null) {
            const from = gensRL.indexOf(jumpGen);
            belowAfter = 0; maxBelowRun = 0; run = 0;
            for (let i = from; i < nCk; i++) { if (!above[i]) { belowAfter++; run++; if (run > maxBelowRun) maxBelowRun = run; } else run = 0; }
          }
        }
        /* nw60 only: the same status against the per-arm transfer level (C7s and arms without an
         * E1 twin fall back to the majority) */
        let aboveTr = null;
        if (t === "nw60" && TR) {
          const lvl = TR.by_arm?.[a]?.transfer_level;
          const thrTr = Math.max(S.tasks[t].geometry.majority, isNum(lvl) ? lvl : 0) + JUMP_MARGIN;
          aboveTr = acc.map((v) => isNum(v) && v > thrTr);
        }
        const endAcc = meanOf(acc.slice(nCk - lastK));
        const at200 = meanOf(acc.filter((_, i) => gensRL[i] >= 150 && gensRL[i] <= 199));
        const statusAt = (g) => { const idx = gensRL.map((x, i) => [x, i]).filter(([x]) => x <= g).map(([, i]) => i); return idx.length >= 2 && above[idx.at(-1)] && above[idx.at(-2)]; };
        per[s] = { jumped, jump_gen: jumpGen, jump_gen_sustained: jumpGenSustained, below_after_jump: belowAfter,
          max_below_run_after_jump: maxBelowRun, transient, transient_pair: transientPair, end_acc: endAcc, at200_acc: at200,
          jumped_transfer: aboveTr ? (aboveTr[nCk - 1] && aboveTr[nCk - 2]) : null,
          status: Object.fromEntries(MILESTONES.filter((m) => m <= G).map((m) => [m, statusAt(m === G ? G - 1 : m)])),
          fired_end: meanOf(cks.slice(nCk - lastK).map((c) => c.fired_share)) };
      }
      const n = Object.keys(per).length;
      if (n !== seeds.length) warn(`${a}/${t}: ${seeds.length - n} seeds dropped (checkpoint arrays not of length ${nCk})`);
      const kEnd = Object.values(per).filter((p) => p.jumped).length;
      const byMilestone = {};
      for (const m of MILESTONES.filter((m) => m <= G)) {
        const kBy = Object.values(per).filter((p) => p.jumped && p.jump_gen !== null && p.jump_gen <= m).length;
        const kStatus = Object.values(per).filter((p) => p.status[m]).length;
        byMilestone[m] = { k_by: kBy, k_status: kStatus, n, ...(n ? { cp_by: clopperPearson(kBy, n), cp_status: clopperPearson(kStatus, n) } : {}) };
      }
      const jg = Object.values(per).filter((p) => p.jumped && p.jump_gen !== null).map((p) => p.jump_gen).sort((x, y) => x - y);
      const jgs = Object.values(per).filter((p) => p.jumped && p.jump_gen_sustained !== null).map((p) => p.jump_gen_sustained).sort((x, y) => x - y);
      const kTr = Object.values(per).filter((p) => p.jumped_transfer === true).length;
      jumps[a][t] = { n, k_end: kEnd, k_transient: Object.values(per).filter((p) => p.transient).length,
        k_transient_pair: Object.values(per).filter((p) => p.transient_pair).length,
        k_end_transfer: t === "nw60" && TR ? kTr : null,
        cp_end: n ? clopperPearson(kEnd, n) : null, median_jump_gen: median(jg), median_jump_gen_sustained: median(jgs),
        jump_gens: jg, jump_gens_sustained: jgs, milestones: byMilestone, seeds: per };
    }
  }
  /* classification */
  const classes = {};
  for (const a of arms) for (const t of tasks) {
    const j = jumps[a]?.[t], f = jumps.frozen?.[t];
    if (!j || !j.n) continue;
    const k200 = j.milestones[200]?.k_status ?? 0, kEnd = j.k_end, kC0 = f ? f.k_end : null;
    const h = cell(a, t).horizon, improving = h?.gain_200_end?.ci_t && h.gain_200_end.ci_t.lo > 0 && h.gain_200_end.md >= PRESENT_MIN;
    const kBy200 = j.milestones[200]?.k_by ?? 0;
    let cls;
    if (!TARGET_TASKS.includes(t)) {
      /* context tasks (exploratory): the task is learnable, but a rule may not learn it */
      if (kEnd === 0) cls = "not learned";
      else if (kBy200 >= 2) cls = improving ? "learned by 200, still improving" : "learned by 200";
      else if (kEnd >= 2 && (kC0 === null || kEnd > kC0)) cls = "learned late";
      else cls = "not learned";
    }
    else if (kEnd >= 2 && kEnd > kBy200 && (kC0 === null || kEnd > kC0)) cls = "learned late";
    else if (kEnd >= 2 && kC0 !== null && kEnd <= kC0) cls = "solved by wiring";
    else cls = "not learned";
    if (TARGET_TASKS.includes(t) && kC0 === null) warn(`${a}/${t}: classified without a frozen reference`);
    classes[`${a}/${t}`] = { class: cls, k_by_200: kBy200, k_status_200: k200, k_end: kEnd, k_frozen_end: kC0, n: j.n, improving: !!improving,
      note: "registered rule: k(200) is the count of jumped seeds whose jump generation is at or before 200 (k_by); k_status_200 is the number of seeds above the threshold at checkpoints 180 and 199" };
  }

  /* ── confirmatory family ────────────────────────────────────────────────────── */
  const endAccs = (a, t) => { const j = jumps[a]?.[t]; if (!j) return null; const seeds = Object.keys(j.seeds).map(Number).sort((x, y) => x - y); return { seeds, acc: seeds.map((s) => j.seeds[s].end_acc) }; };
  const aligned = (x, y) => { const a = [], b = []; x.seeds.forEach((s, i) => { const k = y.seeds.indexOf(s); if (k >= 0) { a.push(x.acc[i]); b.push(y.acc[k]); } }); return [a, b]; };
  const family = [];
  for (const t of TARGET_TASKS.filter((t) => tasks.includes(t))) {
    for (const [A, B] of CONFIRMATORY) {
      const x = endAccs(A, t), y = endAccs(B, t);
      if (!x || !y) { warn(`family test ${CODE[A]} - ${CODE[B]} on ${t} dropped (arm missing); Holm family shrinks`); continue; }
      const [a, b] = aligned(x, y);
      const c = contrast(a, b, { alternative: "greater" });
      /* jump counts: discordant seeds */
      const jA = jumps[A][t].seeds, jB = jumps[B][t].seeds;
      let onlyA = 0, onlyB = 0;
      for (const s of x.seeds) if (s in jA && s in jB) { if (jA[s].jumped && !jB[s].jumped) onlyA++; if (!jA[s].jumped && jB[s].jumped) onlyB++; }
      family.push({ task: t, a: A, b: B, label: `${CODE[A] ?? A} - ${CODE[B] ?? B}`, ...c, discordant_a_only: onlyA, discordant_b_only: onlyB,
        mcnemar_p_greater: mcnemarExact(onlyA, onlyB, { alternative: "greater" }).p });
    }
  }
  const holmAdj = holm(family.map((f) => f.p_exact));
  family.forEach((f, i) => {
    f.p_holm = holmAdj[i]; f.reject_holm = isNum(f.p_holm) && f.p_holm < 0.05;
    f.present_vs_holm = f.present === f.reject_holm ? "agree" : (f.reject_holm ? "holm_only" : "present_only");
    f.class = f.present ? "present" : (f.ci_t && f.ci_t.hi < PRESENT_MIN ? "no gain" : (f.ci_t && f.ci_t.lo <= 0 ? "undetermined" : "below 3 pp"));
  });
  /* pooled McNemar over the target tasks per pair */
  const pooled = {};
  for (const [A, B] of CONFIRMATORY) {
    const rows = family.filter((f) => f.a === A && f.b === B);
    if (!rows.length) continue;
    const oa = rows.reduce((s, f) => s + f.discordant_a_only, 0), ob = rows.reduce((s, f) => s + f.discordant_b_only, 0);
    pooled[`${CODE[A]} - ${CODE[B]}`] = { a_only: oa, b_only: ob, p_greater: mcnemarExact(oa, ob, { alternative: "greater" }).p, tasks: rows.map((r) => r.task) };
  }

  /* ── (c) per-champion necessity ─────────────────────────────────────────────── */
  const necessity = {};
  for (const a of ABLATED.filter((x) => arms.includes(x))) {
    necessity[a] = {};
    for (const t of tasks) {
      const j = jumps[a]?.[t], rl = rlOf(a, t);
      if (!j || !rl) continue;
      const perSeed = [];
      const identical = a === "hsp_late_only_signed";   // own gate = late_only = the no_one variant: d_no_one is 0 by construction
      for (const [s, p] of Object.entries(j.seeds)) {
        if (!p.jumped || p.jump_gen === null) continue;
        const after = rl[s].filter((c) => c.gen >= p.jump_gen && c.ablation);
        const afterS = p.jump_gen_sustained === null ? [] : rl[s].filter((c) => c.gen >= p.jump_gen_sustained && c.ablation);
        if (!after.length) continue;
        const dd = (arr, k) => meanOf(arr.map((c) => c.ablation.own.acc - c.ablation[k].acc));
        const last = after.at(-1);
        perSeed.push({ seed: +s, jump_gen: p.jump_gen, jump_gen_sustained: p.jump_gen_sustained, checkpoints: after.length,
          d_no_one: dd(after, "no_one"), d_no_two: dd(after, "no_two"),
          d_no_one_sustained: afterS.length ? dd(afterS, "no_one") : null, d_no_two_sustained: afterS.length ? dd(afterS, "no_two") : null,
          final: { own: last.ablation.own.acc, no_one: last.ablation.no_one.acc, no_two: last.ablation.no_two.acc, own_plain: last.acc } });
      }
      const necStat = (d, ident = false) => {
        if (!d.length) return null;
        const st = stat(d), ci = d.length > 1 ? tCI(d) : null;
        if (ident) return { ...st, ci_t: ci, p_sign: null, n_sign: 0, p_flip: null, present: false, identical_by_construction: true };
        const sg = signTestP(d);
        return { ...st, ci_t: ci, p_sign: sg.p, n_sign: sg.n, p_flip: d.length <= 20 ? signFlipP(d).p : null,
          present: !!(ci && (ci.lo > 0 || ci.hi < 0) && Math.abs(st.mean) >= PRESENT_MIN) };
      };
      necessity[a][t] = { n_jumped: perSeed.length, per_seed: perSeed,
        d_no_one: necStat(perSeed.map((p) => p.d_no_one), identical),
        d_no_two: necStat(perSeed.map((p) => p.d_no_two)),
        d_no_one_sustained: necStat(perSeed.map((p) => p.d_no_one_sustained).filter(isNum), identical),
        d_no_two_sustained: necStat(perSeed.map((p) => p.d_no_two_sustained).filter(isNum)),
        min_attainable_p: perSeed.length ? 2 / Math.pow(2, perSeed.length) : null,
        note: "p_sign = pre-registered binomial sign test over jumped seeds (zeros dropped); p_flip = exact sign-flip; present = t interval excludes 0 and |mean| >= 3 pp" };
    }
  }

  /* per-champion root out-degree at the above-threshold checkpoints of jumped seeds (raw rows) */
  async function outdegAtCheckpoints(a, t, s, jumpGen, thrT) {
    const p = join(runDir, "raw", `${a}__${t}__e${s}.generations.jsonl.gz`);
    if (!existsSync(p)) return null;
    const cks = rlOf(a, t)?.[s]; if (!cks) return null;
    const aboveGens = new Set(cks.filter((c) => c.gen >= jumpGen && isNum(c.acc) && c.acc > thrT).map((c) => c.gen));
    let n = 0, zero = 0;
    for await (const r of readShard(p)) if (aboveGens.has(r.gen)) { n++; if (!(r.root_outdeg > 0)) zero++; }
    return { above_checkpoints: n, zero_outdeg_checkpoints: zero };
  }
  /* ── (c) share levels in jumped vs non-jumped seeds, end window ─────────────── */
  const levels = {};
  for (const a of arms) {
    levels[a] = {};
    for (const t of tasks) {
      const c = cell(a, t), j = jumps[a]?.[t];
      if (!c || !c.n_runs || !j || !c.windows?.end) continue;
      const jumpedSeeds = Object.entries(j.seeds).filter(([, p]) => p.jumped).map(([s]) => +s);
      const rec = { n_jumped: jumpedSeeds.length, n_other: c.seeds.length - jumpedSeeds.length, jumped: {}, other: {} };
      for (const q of SHARE_LEVELS) {
        const w = c.windows.end[q]; if (!w) continue;
        const jv = [], ov = [];
        c.seeds.forEach((s, i) => (jumpedSeeds.includes(s) ? jv : ov).push(w.per_seed[i]));
        rec.jumped[q] = stat(jv); rec.other[q] = stat(ov);
      }
      const em = rec.jumped.err_share_mass?.mean, hm = rec.jumped.hf_mass?.mean;
      rec.band = jumpedSeeds.length === 0 ? null : !MASS_ARMS.includes(a) ? "n/a (no Hebbian branch)"
        : (isNum(em) && em < 0.5 && isNum(hm) && hm < 0.8) ? "H_user band" : (isNum(hm) && hm > 0.9) ? "H_alt band" : "inconclusive";
      rec.root_outdeg_positive = jumpedSeeds.length ? c.seeds.map((s, i) => [s, c.windows.end.root_outdeg?.per_seed[i]]).filter(([s]) => jumpedSeeds.includes(s)).filter(([, v]) => v > 0).length : null;
      /* per champion: at the above-threshold checkpoints after the jump, how many champions have no synapse leaving the root */
      let ckN = 0, ckZero = 0, seedsWithZero = 0, checked = 0;
      for (const s of jumpedSeeds) {
        const o = await outdegAtCheckpoints(a, t, s, j.seeds[s].jump_gen, thr(t));
        if (!o) continue;
        checked++; ckN += o.above_checkpoints; ckZero += o.zero_outdeg_checkpoints; if (o.zero_outdeg_checkpoints > 0) seedsWithZero++;
      }
      rec.champion_outdeg = { seeds_checked: checked, above_checkpoints: ckN, zero_outdeg_checkpoints: ckZero, seeds_with_a_zero_outdeg_champion: seedsWithZero };
      levels[a][t] = rec;
    }
  }

  /* ── (c) difference-in-differences around each jump (raw shards) ─────────────── */
  const DID_Q = ["hf_neuron", "hf_mass", "err_share_mass", "fired"];
  const ALLQ = { ...QUANTITIES, ...E2_QUANTITIES };
  async function winRows(a, t, s, lo, hi) {
    const p = join(runDir, "raw", `${a}__${t}__e${s}.generations.jsonl.gz`);
    if (!existsSync(p)) return null;
    const out = Object.fromEntries(DID_Q.map((q) => [q, []]));
    for await (const r of readShard(p)) if (r.gen >= lo && r.gen <= hi) for (const q of DID_Q) out[q].push(ALLQ[q](r));
    return Object.fromEntries(DID_Q.map((q) => [q, meanOf(out[q])]));
  }
  const did = {};
  for (const a of arms) {
    if (a === "frozen") continue;
    did[a] = {};
    for (const t of tasks) {
      const j = jumps[a]?.[t]; if (!j) continue;
      const rows = [];
      for (const [s, p] of Object.entries(j.seeds)) {
        if (!p.jumped || p.jump_gen === null) continue;
        const tj = p.jump_gen;
        if (tj < 500 || 2 * tj > G - 1) { rows.push({ seed: +s, jump_gen: tj, available: false }); continue; }
        const before = [Math.floor(tj / 2), tj - 1], after = [tj + 1, 2 * tj];
        const own0 = await winRows(a, t, s, ...before), own1 = await winRows(a, t, s, ...after);
        const fr0 = await winRows("frozen", t, s, ...before), fr1 = await winRows("frozen", t, s, ...after);
        const others = Object.entries(j.seeds).filter(([s2, p2]) => !p2.jumped && +s2 !== +s).map(([s2]) => +s2);
        const oth0 = [], oth1 = [];
        for (const s2 of others) { const x = await winRows(a, t, s2, ...before), y = await winRows(a, t, s2, ...after); if (x && y) { oth0.push(x); oth1.push(y); } }
        const rec = { seed: +s, jump_gen: tj, available: !!(own0 && own1), windows: { before, after }, delta: {}, did_frozen: {}, did_others: {}, n_others: oth0.length };
        for (const q of DID_Q) {
          const d = own0 && own1 && isNum(own0[q]) && isNum(own1[q]) ? own1[q] - own0[q] : null;
          rec.delta[q] = d;
          rec.did_frozen[q] = d !== null && fr0 && fr1 && isNum(fr0[q]) && isNum(fr1[q]) ? d - (fr1[q] - fr0[q]) : null;
          const od = oth0.map((x, i) => (isNum(x[q]) && isNum(oth1[i][q]) ? oth1[i][q] - x[q] : null)).filter(isNum);
          rec.did_others[q] = d !== null && od.length ? d - meanOf(od) : null;
        }
        rows.push(rec);
      }
      if (rows.length) did[a][t] = rows;
    }
  }

  /* ── timing ──────────────────────────────────────────────────────────────────── */
  const timing = {};
  for (const a of arms) {
    timing[a] = {};
    for (const t of tasks) {
      const c = cell(a, t), j = jumps[a]?.[t];
      if (!c || !c.n_runs || !c.relearn) continue;
      const acc = c.relearn.acc, gens = c.relearn.gens;
      const start = meanOf(acc.filter((_, i) => gens[i] >= 150 && gens[i] <= 199)), end = meanOf(acc.slice(nCk - lastK));
      const gain = isNum(start) && isNum(end) ? end - start : null;
      const gated = gain !== null && gain >= PRESENT_MIN && c.horizon?.gain_200_end?.ci_t && c.horizon.gain_200_end.ci_t.lo > 0;
      const t50 = gated ? lastUpCrossing(gens, acc, start + 0.5 * gain) : null, t90 = gated ? lastUpCrossing(gens, acc, start + 0.9 * gain) : null;
      /* population-mean co-primary curve from the aggregator's popmean (dense stride points + bins) */
      const pm = c.popmean.filter((p) => isNum(p.acc)).sort((x, y) => x.gen - y.gen);
      const pg = pm.map((p) => p.gen), pv = pm.map((p) => p.acc);
      const ps = meanOf(pv.filter((_, i) => pg[i] >= 150 && pg[i] <= 199)), pe = meanOf(pv.filter((_, i) => pg[i] >= Math.floor(0.75 * G)));
      const pgain = isNum(ps) && isNum(pe) ? pe - ps : null;
      const pgated = pgain !== null && pgain >= PRESENT_MIN && c.horizon?.gain_200_end_pop?.ci_t && c.horizon.gain_200_end_pop.ci_t.lo > 0;
      timing[a][t] = { checkpoint: { start, end, gain, gated: !!gated, t50, t90 },
        popmean: { start: ps, end: pe, gain: pgain, gated: !!pgated, t50: pgated ? lastUpCrossing(pg, pv, ps + 0.5 * pgain) : null, t90: pgated ? lastUpCrossing(pg, pv, ps + 0.9 * pgain) : null },
        median_jump_gen: j?.median_jump_gen ?? null, jump_gens: j?.jump_gens ?? [] };
    }
  }

  /* ── Spearman, stratified (descriptive) ──────────────────────────────────────── */
  const withCI = (r) => ({ ...r, ci: fisherCI(r.rho, r.n), detectable_rho: detectableRho(r.n) });
  const spear = { within_cell: {}, within_task_across_arms: {}, pooled_task_confounded: null,
    note: "descriptive; x = jump generation (registered onset; _sustained twin = post-hoc onset), y = end-window error-carrying mass share; H_user predicts rho < 0 (later jumps, lower share)" };
  const poolX = [], poolY = [];
  for (const a of arms) for (const t of completeTasks) {
    const j = jumps[a]?.[t], c = cell(a, t);
    if (!j || !c?.windows?.end) continue;
    const xs = [], ys = [], xs2 = [], ys2 = [];
    c.seeds.forEach((s, i) => { const p = j.seeds[s]; const y = c.windows.end.err_share_mass?.per_seed[i];
      if (p?.jumped && p.jump_gen !== null && isNum(y)) { xs.push(p.jump_gen); ys.push(y); }
      if (p?.jumped && p.jump_gen_sustained !== null && isNum(y)) { xs2.push(p.jump_gen_sustained); ys2.push(y); } });
    if (xs.length >= 4) spear.within_cell[`${a}/${t}`] = { ...withCI(spearman(xs, ys)), sustained: xs2.length >= 4 ? withCI(spearman(xs2, ys2)) : null };
    if (j.median_jump_gen !== null && MASS_ARMS.includes(a) && isNum(c.windows.end.err_share_mass?.mean)) { poolX.push(j.median_jump_gen); poolY.push(c.windows.end.err_share_mass.mean); }
  }
  for (const t of completeTasks) {
    const xs = [], ys = [];
    for (const a of arms) { const j = jumps[a]?.[t], c = cell(a, t); if (j?.median_jump_gen !== null && j?.median_jump_gen !== undefined && MASS_ARMS.includes(a) && isNum(c.windows?.end?.err_share_mass?.mean)) { xs.push(j.median_jump_gen); ys.push(c.windows.end.err_share_mass.mean); } }
    if (xs.length >= 3) spear.within_task_across_arms[t] = { ...withCI(spearman(xs, ys)), n_arms: xs.length };
  }
  if (poolX.length >= 3) spear.pooled_task_confounded = withCI(spearman(poolX, poolY));
  /* question (c) as posed: across tasks, do the tasks a rule takes longer to learn carry more
   * Hebbian credit? One point per task with >= 2 jumped seeds: the median registered jump
   * generation against the jumped seeds' end-window error-carrying mass share and Hebbian
   * magnitude share (1 - hf_mass). Descriptive; tasks differ in geometry as well as in time. */
  spear.across_tasks = {};
  for (const a of arms) {
    const pts = [];
    for (const t of completeTasks) {
      const j = jumps[a]?.[t], c = cell(a, t);
      if (!j || j.k_end < 2 || j.median_jump_gen === null || !c?.windows?.end) continue;
      const js = c.seeds.map((s, i) => [s, i]).filter(([s]) => j.seeds[s]?.jumped);
      const em = meanOf(js.map(([, i]) => c.windows.end.err_share_mass?.per_seed[i]));
      const hm = meanOf(js.map(([, i]) => c.windows.end.hf_mass?.per_seed[i]));
      const hn = meanOf(js.map(([, i]) => c.windows.end.hf_neuron?.per_seed[i]));
      pts.push({ task: t, k_end: j.k_end, median_jump_gen: j.median_jump_gen, median_jump_gen_sustained: j.median_jump_gen_sustained,
        err_share_mass: em, hebb_mass: isNum(hm) ? 1 - hm : null, hebb_neuron: isNum(hn) ? 1 - hn : null });
    }
    if (pts.length < 3) continue;
    const x = pts.map((p) => p.median_jump_gen);
    spear.across_tasks[a] = { points: pts, n_tasks: pts.length,
      rho_err_share: spearman(x, pts.map((p) => p.err_share_mass)).rho,
      rho_hebb_mass: spearman(x, pts.map((p) => p.hebb_mass)).rho,
      rho_hebb_neuron: spearman(x, pts.map((p) => p.hebb_neuron)).rho,
      detectable_rho: detectableRho(pts.length) };
  }

  /* ── ablation forest at the end window (summary final = last quarter) ─────────── */
  const forest = {};
  for (const t of tasks) {
    forest[t] = {};
    for (const [A, B] of FOREST) {
      const ca = cell(A, t), cb = cell(B, t);
      if (!ca?.n_runs || !cb?.n_runs) continue;
      const a = [], b = [];
      ca.seeds.forEach((s, i) => { const k = cb.seeds.indexOf(s); if (k >= 0) { a.push(ca.final.acc.per_seed[i]); b.push(cb.final.acc.per_seed[k]); } });
      forest[t][`${CODE[A]} - ${CODE[B]}`] = contrast(a, b);
    }
  }

  /* ── (a) share table for the arms where the share can vary ───────────────────── */
  const shares = {};
  for (const a of arms) {
    shares[a] = {};
    for (const t of tasks) {
      const c = cell(a, t); if (!c?.n_runs || !c.windows) continue;
      const rec = {};
      for (const q of ["hf_neuron", "hf_mass", "hf_recv", "err_share_mass", "fired", "root_inj_share", "root_outdeg"]) {
        rec[q] = { windows: Object.fromEntries(Object.entries(c.windows).map(([w, o]) => [w, o[q]?.mean ?? null])), delta_200_end: c.shares?.[q]?.delta_200_end ?? null };
      }
      shares[a][t] = rec;
    }
  }

  /* ── output ──────────────────────────────────────────────────────────────────── */
  const out = { run_id: S.run_id, generated: new Date().toISOString(), generations: G, checkpoints: gensRL, jump_margin: JUMP_MARGIN,
    tasks, complete_tasks: completeTasks, warnings: WARN, arms, target_tasks: TARGET_TASKS.filter((t) => tasks.includes(t)), transfer_levels: TR ? Object.fromEntries(Object.entries(TR.by_arm).map(([a, r]) => [a, r.transfer_level])) : null,
    definitions: { jumped: "above majority + 5 pp at the final two checkpoints", jump_gen: "first checkpoint g with above(g) and above(next g) after which above holds at a majority of later checkpoints",
      jump_gen_sustained: "post-hoc: first consecutive pair after the last run of >= 3 consecutive below-threshold checkpoints",
      transient: "above somewhere but not jumped (registered); transient_pair: above at two consecutive checkpoints but not jumped",
      k_by: "jumped seeds whose jump generation is at or before the milestone (the registered k(g))", k_status: "seeds above at the two checkpoints ending at the milestone",
      k_end_transfer: "nw60 only: jumped against max(majority, the arm's transfer level) + 5 pp; arms without an E1 clean-cone twin fall back to the majority",
      end_window_checkpoints: lastK, decision_rule: S.decision_rule, confirmatory: "one-sided exact sign-flip on the end-window per-seed checkpoint accuracy, Holm at 5 % over the family" },
    jumps, classes, confirmatory: { family, pooled_mcnemar: pooled }, necessity, levels, did, timing, spearman: spear, forest, shares };
  writeFileSync(join(runDir, "horizon.json"), JSON.stringify(out, null, 1));

  /* tables */
  const code = (a) => CODE[a] ?? a;
  console.log(`\n=== (b) learnability at horizon: jumped seeds k/n (status at 200 -> by end) [frozen k]; class; end-window checkpoint accuracy ===`);
  for (const t of tasks) {
    const geo = S.tasks[t].geometry;
    console.log(`task ${t}: majority ${pct(geo.majority)} line ${pct(geo.line_ceiling)} angle ${pct(geo.angle_ceiling)}${TR && t === "nw60" ? " (transfer levels: " + Object.entries(TR.by_arm).map(([a, r]) => code(a) + " " + pct(r.transfer_level)).join(", ") + ")" : ""}`);
    for (const a of arms) {
      const j = jumps[a]?.[t], cl = classes[`${a}/${t}`]; if (!j || !j.n) continue;
      const ends = Object.values(j.seeds).map((p) => p.end_acc);
      console.log(`  ${code(a).padEnd(4)} k200 ${String(j.milestones[200]?.k_by ?? 0).padStart(2)} (status ${String(j.milestones[200]?.k_status ?? 0).padStart(2)}) -> ${String(j.k_end).padStart(2)}/${j.n} [C0 ${cl.k_frozen_end ?? "-"}]${j.k_end_transfer !== null ? " transfer-level " + j.k_end_transfer : ""} transient ${j.k_transient}  ${cl.class.padEnd(18)} end ${pct(stat(ends).mean)} +/- ${pct(stat(ends).se)}  median jump ${j.median_jump_gen ?? "-"} (sustained ${j.median_jump_gen_sustained ?? "-"})`);
    }
  }
  console.log(`\n=== confirmatory family (one-sided, exact sign-flip; Holm over ${family.length} tests) ===`);
  for (const f of family) console.log(`  ${f.task.padEnd(5)} ${f.label.padEnd(10)} md ${pp(f.md)} pp  t95 [${pp(f.ci_t?.lo)}, ${pp(f.ci_t?.hi)}]  p ${fmtP(f.p_exact)}  holm ${fmtP(f.p_holm)} ${f.reject_holm ? "REJECT" : "      "} ${f.class.padEnd(12)} ${f.present_vs_holm.padEnd(12)} jumps A-only ${f.discordant_a_only} B-only ${f.discordant_b_only} (McNemar p ${fmtP(f.mcnemar_p_greater)})`);
  for (const [k, v] of Object.entries(pooled)) console.log(`  pooled ${k}: A-only ${v.a_only}, B-only ${v.b_only}, McNemar p ${fmtP(v.p_greater)} over ${v.tasks.join("/")}`);
  console.log(`\n=== (c) per-champion necessity on jumped seeds: own - no_one (Hebbian branch removed) and own - no_two (returning signal removed), mean after the jump ===`);
  for (const a of Object.keys(necessity)) for (const t of Object.keys(necessity[a])) {
    const r = necessity[a][t]; if (!r.n_jumped) continue;
    console.log(`  ${code(a).padEnd(4)} ${t.padEnd(7)} n ${r.n_jumped}  d_no_one ${r.d_no_one.identical_by_construction ? "0 by construction" : pp(r.d_no_one.mean) + " (sign p " + fmtP(r.d_no_one.p_sign) + ", flip p " + fmtP(r.d_no_one.p_flip) + ")"}  d_no_two ${pp(r.d_no_two.mean)} (sign p ${fmtP(r.d_no_two.p_sign)}) present ${r.d_no_two.present}  sustained onset: d_no_two ${pp(r.d_no_two_sustained?.mean)}`);
  }
  console.log(`\n=== (c) share levels in jumped seeds (end window): err_share_mass / hf_mass / hf_recv / fired / root_inj / root out-degree > 0 ===`);
  for (const a of arms) for (const t of tasks) {
    const r = levels[a]?.[t]; if (!r || !r.n_jumped) continue;
    console.log(`  ${code(a).padEnd(4)} ${t.padEnd(7)} jumped ${r.n_jumped}: err_mass ${pct(r.jumped.err_share_mass?.mean)} hf_mass ${pct(r.jumped.hf_mass?.mean)} hf_recv ${pct(r.jumped.hf_recv?.mean)} fired ${pct(r.jumped.fired?.mean)} root_inj ${pct(r.jumped.root_inj_share?.mean)} outdeg>0 ${r.root_outdeg_positive}/${r.n_jumped} (champions with zero out-degree at above-threshold checkpoints: ${r.champion_outdeg.seeds_with_a_zero_outdeg_champion}/${r.champion_outdeg.seeds_checked}, ${r.champion_outdeg.zero_outdeg_checkpoints}/${r.champion_outdeg.above_checkpoints} checkpoints)  | others (${r.n_other}): err_mass ${pct(r.other.err_share_mass?.mean)} hf_mass ${pct(r.other.hf_mass?.mean)}  -> ${r.band}`);
  }
  console.log(`\n=== (c) across tasks: median jump generation vs shares of the jumped seeds (descriptive) ===`);
  for (const [a, r] of Object.entries(spear.across_tasks)) {
    console.log(`  ${code(a).padEnd(4)} rho(jump gen, err share) ${isNum(r.rho_err_share) ? r.rho_err_share.toFixed(2) : "--"}  rho(jump gen, Hebbian mass) ${isNum(r.rho_hebb_mass) ? r.rho_hebb_mass.toFixed(2) : "--"}  rho(jump gen, Hebbian per neuron) ${isNum(r.rho_hebb_neuron) ? r.rho_hebb_neuron.toFixed(2) : "--"}  over ${r.n_tasks} tasks: ` +
      r.points.map((p) => `${p.task} ${p.median_jump_gen}/${pct(p.err_share_mass)}/${pct(p.hebb_mass)}`).join("  "));
  }
  console.log(`\n=== ablation forest at the end window (pp, t95, exact two-sided p) ===`);
  for (const t of tasks) for (const [k, v] of Object.entries(forest[t])) console.log(`  ${t.padEnd(7)} ${k.padEnd(10)} ${pp(v.md)} [${pp(v.ci_t?.lo)}, ${pp(v.ci_t?.hi)}] p ${fmtP(v.p_exact)}${v.present ? " *" : ""}`);
  if (WARN.length) console.log(`\nwarnings (${WARN.length}):\n  ` + WARN.join("\n  "));
  console.log(`\nwrote ${join(runDir, "horizon.json")}`);
}
main().catch((e) => { console.error(e); process.exit(1); });
