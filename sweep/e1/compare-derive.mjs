/* Derived quantities for the 200-versus-10,000-generation comparison brief (report/compare)
 * that the committed E2 summary does not carry, computed once from the raw generation
 * shards and committed as <run>/derived_compare.json so the brief rebuilds from committed
 * files alone.
 *
 *   node sweep/e1/compare-derive.mjs results/<e2_run>
 *
 * Per (arm, task, seed) and per summary window (at200 = 150..199, ..., end = last quarter):
 * window means of the per-champion neuron counts behind the E1 per-neuron share, split by
 * where the neuron sits. The E1 readout counts a fired neuron as Hebbian when its last
 * transmitted value equals its first; the two inputs are loaded as their own first firing
 * and count as Hebbian unless a synapse drives them again, and the root fires once when it
 * injects. hebb and hetero are the E1 counts (/N); recv_hebb and recv_het the same split
 * over receivers only (inputs and root excluded); in_root_hebb = hebb - recv_hebb is the
 * Hebbian count contributed by the inputs and the root; popmean = 1 - mean_fit, the
 * population-mean selection accuracy, averaged over every generation of the window.
 *
 * Synapse retention (per rule, over the five learnable geometries, seeds shared with E1): the
 * E1 run's final champions ARE these lineages' generation-199 champions (bit-identical), so for
 * each lineage every live synapse of the generation-199 champion is checked for presence in the
 * generation-9999 champion; the root-to-output teaching synapse is counted apart from all others.
 * Accumulation is left to right in generation order, as in the aggregator. */
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { readShard } from "../logging.mjs";

const Q = ["hebb", "hetero", "n_recv_hebb_excl", "n_recv_het_excl", "n_in_fired", "n_root_fired", "popmean"];
const E1_DIR = "results/20260901_e1_geometry_3ca004baceff6b93";
const LEARN = ["half", "w75", "teacher", "w60", "nw60"];
const OUT_N = 3, ROOT_N = 2;

async function main() {
  const runDir = resolve(process.argv[2] || "");
  if (!existsSync(join(runDir, "summary.json"))) throw new Error("usage: node sweep/e1/compare-derive.mjs results/<e2_run>");
  const S = JSON.parse(readFileSync(join(runDir, "summary.json"), "utf8"));
  const wins = Object.entries(S.windows);
  const out = { run_id: S.run_id, windows: S.windows, quantities: Q, n: 8,
    note: "window means per seed of per-champion counts / N; in_root_hebb = hebb - n_recv_hebb_excl", by_arm: {} };
  let shards = 0, rows = 0;
  for (const armId of S.arms) {
    out.by_arm[armId] = {};
    for (const t of S.task_order) {
      const cell = S.by_arm[armId].by_task[t];
      if (!cell.n_runs) continue;
      const rec = { seeds: cell.seeds };
      for (const [w] of wins) rec[w] = Object.fromEntries([...Q, "in_root_hebb"].map((q) => [q, []]));
      for (const seed of cell.seeds) {
        const acc = Object.fromEntries(wins.map(([w]) => [w, Object.fromEntries(Q.map((q) => [q, { s: 0, n: 0 }]))]));
        for await (const r of readShard(join(runDir, "raw", `${armId}__${t}__e${seed}.generations.jsonl.gz`))) {
          rows++;
          const row = { ...r, popmean: Number.isFinite(r.mean_fit) ? 1 - r.mean_fit : null };
          for (const [w, { lo, hi }] of wins) {
            if (row.gen < lo || row.gen > hi) continue;
            for (const q of Q) if (Number.isFinite(row[q])) { acc[w][q].s += row[q]; acc[w][q].n++; }
          }
        }
        shards++;
        for (const [w] of wins) {
          const m = Object.fromEntries(Q.map((q) => [q, acc[w][q].n ? acc[w][q].s / acc[w][q].n : null]));
          for (const q of Q) rec[w][q].push(m[q]);
          rec[w].in_root_hebb.push(m.hebb !== null && m.n_recv_hebb_excl !== null ? m.hebb - m.n_recv_hebb_excl : null);
        }
      }
      out.by_arm[armId][t] = rec;
    }
  }
  /* synapse retention between the generation-199 champion (E1 final) and the generation-9999 champion (E2 final) */
  const repo = resolve(join(runDir, "..", ".."));
  const e1raw = join(repo, E1_DIR, "raw");
  if (!existsSync(e1raw)) throw new Error("E1 raw champion shards are needed for the retention analysis");
  const lastChamp = async (p) => { let c = null; for await (const r of readShard(p)) c = r; return c; };
  out.retention = { definition: "share of live synapses of the generation-199 champion still live (any sign) in the generation-9999 champion of the same lineage; sign_kept: of those, same sign", tasks: LEARN, by_arm: {} };
  for (const armId of S.arms) {
    const rec = { teach: { had: 0, kept: 0, sign_kept: 0 }, other: { had: 0, kept: 0, sign_kept: 0 }, lineages: 0 };
    for (const t of LEARN) for (let seed = 0; seed < 8; seed++) {
      const p1 = join(e1raw, `${armId}__${t}__e${seed}.champions.jsonl.gz`);
      if (!existsSync(p1)) continue;
      const a = await lastChamp(p1), b = await lastChamp(join(runDir, "raw", `${armId}__${t}__e${seed}.champions.jsonl.gz`));
      if (a.final_gen !== 199 || b.final_gen !== S.generations - 1) throw new Error(`retention: unexpected champion generations for ${armId}/${t}/e${seed}`);
      rec.lineages++;
      for (let i = 0; i < a.M.length; i++) for (let j = 0; j < a.M.length; j++) {
        if (a.M[i][j] === 0) continue;
        const k = i === OUT_N && j === ROOT_N ? "teach" : "other";
        rec[k].had++;
        if (b.M[i][j] !== 0) { rec[k].kept++; if (Math.sign(b.M[i][j]) === Math.sign(a.M[i][j])) rec[k].sign_kept++; }
      }
    }
    out.retention.by_arm[armId] = rec;
  }
  writeFileSync(join(runDir, "derived_compare.json"), JSON.stringify(out, null, 1));
  console.log(`derived_compare.json: ${shards} runs, ${rows} rows`);
}
main().catch((e) => { console.error(e); process.exit(1); });
