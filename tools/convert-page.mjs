/* One-shot conversion of index.html into the module page.
 *
 * - <script> (L507) becomes <script type="module">.
 * - Core lines 508-1652 are dropped (they now live in src/core/, certified bit-exact by
 *   the replay gate); an auto-computed import block takes their place.
 * - The three global assignment sites become setter calls:
 *     WINIT=0.5;            -> setWINIT(0.5);
 *     NONLIN=nlKind();      -> setNONLIN(nlKind());
 *     TASK_KIND=taskKind(); -> setTASK_KIND(taskKind());
 * - Page code (L1653-3518) is otherwise verbatim.
 *
 * Import detection scans comment-stripped page code for identifiers in the export table;
 * over-matching (identifiers inside strings) is harmless — unused import bindings are
 * legal — while a missed import would throw loudly at page load.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const REPO = join(dirname(fileURLToPath(import.meta.url)), "..");
const SRC = join(REPO, "index.html");
const lines = readFileSync(SRC, "utf8").split("\n");

if (lines[506].trim() !== "<script>") throw new Error("L507 is not <script>: " + lines[506]);
if (lines[507].trim() !== '"use strict";') throw new Error("L508 is not use strict");

/* export table: name -> module file under src/core/ */
const TABLE = {};
const add = (mod, names) => names.forEach((n) => { TABLE[n] = mod; });
add("constants.js", ["IN1", "IN2", "ROOT", "OUT", "RCEIL", "WCLIP", "CHANCE"]);
add("nonlin.js", ["NONLIN", "NONLINS", "getNONLIN", "setNONLIN"]);
add("prng.js", ["mkRng", "mkGauss"]);
add("tasks.js", ["TASK_KIND", "TASK_NOISE", "TASK_WEDGE", "TASK_TEACHER", "TASK_TEACHER_BEST",
  "TASK_TEACHER_PROBE", "TASK_TEACHER_SKEW", "teacherOut", "taskScan", "taskCrossings",
  "mkTask", "labelOf", "taskMajority", "taskCeiling",
  "getTASK_KIND", "setTASK_KIND", "setTASK_NOISE", "setTASK_WEDGE"]);
add("loss.js", ["predOf", "lossf", "dLdy"]);
add("circuit.js", ["scratchFor", "buildEdges", "runCircuit"]);
add("gradient.js", ["plastTerm", "gradFromTrace", "trueGrad", "gradFD", "cosim"]);
add("legacy.js", ["WINIT", "initW", "train", "getWINIT", "setWINIT"]);
add("probe.js", ["readout", "readoutAngle", "fitness", "accOf", "density"]);
add("evolution.js", ["EVO", "seedPop", "mutate", "generation", "MAXN", "cloneM", "STRUCT_OPS",
  "mutateStruct", "generationStruct", "agesFor", "ageAfter", "pickWeighted", "protCandidates",
  "signsFor", "daleProject", "daleSignsFrom", "nAgesFor", "growNeuron", "dropNeuron",
  "mutateProt", "generationProtSteps", "generationProt", "knockout"]);
add("louvain.js", ["buildAdj", "modularity", "clusterCircuit", "rewireMask", "alignClusters"]);

let page = lines.slice(1652, 3517).join("\n"); // L1653..3517 (page code before </script>)

/* setter conversions — each must occur exactly once */
const conversions = [
  [/^WINIT=0\.5;$/m, "setWINIT(0.5);"],
  [/^  NONLIN=nlKind\(\);$/m, "  setNONLIN(nlKind());"],
  [/^  TASK_KIND=taskKind\(\);$/m, "  setTASK_KIND(taskKind());"],
];
for (const [re, repl] of conversions) {
  const m = page.match(new RegExp(re.source, "gm"));
  if (!m || m.length !== 1) throw new Error(`conversion site not unique for ${re}: ${m?.length ?? 0} matches`);
  page = page.replace(re, repl);
}

/* import scan on comment-stripped page code */
const scan = page.replace(/\/\*[\s\S]*?\*\//g, " ").replace(/\/\/[^\n]*/g, " ");
const needs = new Map();
for (const [name, mod] of Object.entries(TABLE)) {
  if (name === "WINIT") continue; // only the (converted) assignment used it
  if (new RegExp(`\\b${name}\\b`).test(scan)) {
    if (!needs.has(mod)) needs.set(mod, new Set());
    needs.get(mod).add(name);
  }
}
/* the three setters are introduced by the conversions above */
needs.get("legacy.js")?.add("setWINIT") ?? needs.set("legacy.js", new Set(["setWINIT"]));
needs.get("nonlin.js").add("setNONLIN");
needs.get("tasks.js").add("setTASK_KIND");

const importBlock = [...needs.entries()]
  .sort(([a], [b]) => a.localeCompare(b))
  .map(([mod, names]) => `import { ${[...names].sort().join(", ")} } from "./src/core/${mod}";`)
  .join("\n");

const out = [
  ...lines.slice(0, 506),                 // L1..506
  '<script type="module">',               // L507
  importBlock,
  "",
  page,                                   // converted page code
  "</script>",
  ...lines.slice(3518),                   // </body></html>
].join("\n");

writeFileSync(SRC, out);
console.log("index.html converted. Imports:");
console.log(importBlock);
