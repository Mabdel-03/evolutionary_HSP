/* Code provenance for long runs: every worker forks a fresh node and imports the tree as
 * it exists at that moment, so a run's meta.json (HEAD + dirty flag, captured once) cannot
 * identify the code that actually ran. Each job therefore records a hash over the
 * worker's import closure, and the aggregator refuses a run whose markers disagree. */
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

export const CODE_HASH_SETS = [
  ["sweep/e1", (f) => f.endsWith(".mjs")],
  ["sweep", (f) => f === "logging.mjs" || f === "jobs.mjs"],
  ["src/core", (f) => f.endsWith(".js")],
  ["src/plasticity", (f) => f.endsWith(".js")],
];
export function codeHashFiles(repo) {
  const files = [];
  for (const [dir, ok] of CODE_HASH_SETS) {
    for (const f of readdirSync(join(repo, dir)).sort()) if (ok(f)) files.push(`${dir}/${f}`);
  }
  return files;
}
export function codeHash(repo) {
  const h = createHash("sha256");
  for (const rel of codeHashFiles(repo)) {
    h.update(rel); h.update("\0"); h.update(readFileSync(join(repo, rel))); h.update("\0");
  }
  return h.digest("hex").slice(0, 16);
}
