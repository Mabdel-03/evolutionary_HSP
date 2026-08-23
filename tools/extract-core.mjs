/* One-shot extraction of the simulator core from index.html into src/core/ modules.
 *
 * Code motion is VERBATIM by line range — same lines, same comments — so the extraction
 * is auditable by diff and the bit-exact replay gate certifies it. This script only
 * prepends import lines, appends setter shims for the three mutable globals the page
 * assigns (NONLIN, TASK_KIND, WINIT), and appends one bottom `export {...}` line per
 * module (the constrained style tools/build-page.mjs relies on).
 *
 * mkRng/mkGauss (L780-782) are NOT re-extracted: src/core/prng.js is their home.
 * trainStep (L1011-1040) is deliberately dropped: zero call sites in this repo; its
 * upstream purpose (bit-parity with train for an animation page) is superseded by the
 * shared pipeline this refactor introduces.
 */
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const REPO = join(dirname(fileURLToPath(import.meta.url)), "..");
const lines = readFileSync(join(REPO, "index.html"), "utf8").split("\n");
const cut = (a, b) => lines.slice(a - 1, b).join("\n"); // 1-indexed inclusive

/* module -> { ranges, declares, exports (subset of declares + extras), extra code } */
const MODULES = {
  "constants.js": {
    ranges: [[509, 512]],
    declares: ["IN1", "IN2", "ROOT", "OUT", "RCEIL", "WCLIP", "CHANCE"],
    exports: ["IN1", "IN2", "ROOT", "OUT", "RCEIL", "WCLIP", "CHANCE"],
  },
  "nonlin.js": {
    ranges: [[514, 533]],
    declares: ["NONLIN", "NONLINS"],
    extra: [
      "function getNONLIN(){ return NONLIN; }",
      "function setNONLIN(v){ NONLIN = v; }",
    ],
    exports: ["NONLIN", "NONLINS", "getNONLIN", "setNONLIN"],
  },
  "tasks.js": {
    ranges: [[535, 772]],
    declares: ["TASK_KIND", "TASK_NOISE", "TASK_WEDGE", "TASK_TEACHER", "TASK_TEACHER_BEST",
      "TASK_TEACHER_PROBE", "TASK_TEACHER_SKEW", "_taskHash", "_tbufA", "_tbufB", "teacherOut",
      "taskScan", "taskCrossings", "mkTask", "labelOf", "taskMajority", "taskCeiling"],
    extra: [
      "function getTASK_KIND(){ return TASK_KIND; }",
      "function setTASK_KIND(v){ TASK_KIND = v; }",
      "function setTASK_NOISE(v){ TASK_NOISE = v; }",
      "function setTASK_WEDGE(v){ TASK_WEDGE = v; }",
    ],
    exports: ["TASK_KIND", "TASK_NOISE", "TASK_WEDGE", "TASK_TEACHER", "TASK_TEACHER_BEST",
      "TASK_TEACHER_PROBE", "TASK_TEACHER_SKEW", "teacherOut", "taskScan", "taskCrossings",
      "mkTask", "labelOf", "taskMajority", "taskCeiling",
      "getTASK_KIND", "setTASK_KIND", "setTASK_NOISE", "setTASK_WEDGE"],
  },
  "loss.js": {
    ranges: [[773, 773], [784, 793]],
    declares: ["predOf", "lossf", "dLdy"],
    exports: ["predOf", "lossf", "dLdy"],
  },
  "circuit.js": {
    ranges: [[795, 890]],
    declares: ["_scratch", "scratchFor", "_bufN", "_bufA", "_bufH", "_bufG", "bufsFor",
      "buildEdges", "runCircuit"],
    exports: ["scratchFor", "buildEdges", "runCircuit"],
  },
  "gradient.js": {
    ranges: [[892, 951]],
    declares: ["plastTerm", "gradFromTrace", "trueGrad", "gradFD", "cosim"],
    exports: ["plastTerm", "gradFromTrace", "trueGrad", "gradFD", "cosim"],
  },
  "legacy.js": {
    ranges: [[952, 1010]],
    declares: ["WINIT", "initW", "train"],
    extra: [
      "function getWINIT(){ return WINIT; }",
      "function setWINIT(v){ WINIT = v; }",
    ],
    exports: ["WINIT", "initW", "train", "getWINIT", "setWINIT"],
  },
  "probe.js": {
    ranges: [[1042, 1114]],
    declares: ["readout", "readoutAngle", "fitness", "accOf", "density"],
    exports: ["readout", "readoutAngle", "fitness", "accOf", "density"],
  },
  "evolution.js": {
    ranges: [[775, 778], [1116, 1526]],
    declares: ["EVO", "seedPop", "mutate", "generation", "MAXN", "cloneM", "cellsOf",
      "pickCell", "newSyn", "opAddSyn", "opDelSyn", "opFlipSign", "opRewire", "opAddNeuron",
      "opDelNeuron", "STRUCT_OPS", "mutateStruct", "generationStruct", "agesFor", "ageAfter",
      "pickWeighted", "protCandidates", "signsFor", "daleProject", "daleSignsFrom", "nAgesFor",
      "growNeuron", "dropNeuron", "mutateProt", "generationProtSteps", "generationProt",
      "knockout"],
    exports: ["EVO", "seedPop", "mutate", "generation", "MAXN", "cloneM", "STRUCT_OPS",
      "mutateStruct", "generationStruct", "agesFor", "ageAfter", "pickWeighted",
      "protCandidates", "signsFor", "daleProject", "daleSignsFrom", "nAgesFor", "growNeuron",
      "dropNeuron", "mutateProt", "generationProtSteps", "generationProt", "knockout"],
  },
  "louvain.js": {
    ranges: [[1528, 1651]],
    declares: ["buildAdj", "modularity", "clusterCircuit", "rewireMask", "alignClusters"],
    exports: ["buildAdj", "modularity", "clusterCircuit", "rewireMask", "alignClusters"],
  },
};

/* prng.js already exists; register its declarations for import resolution. */
const EXTERNAL = { "prng.js": ["mkRng", "mkGauss"] };

const declHome = new Map();
for (const [mod, def] of Object.entries(MODULES))
  for (const d of def.declares) declHome.set(d, mod);
for (const [mod, names] of Object.entries(EXTERNAL))
  for (const d of names) declHome.set(d, mod);

const stripComments = (s) =>
  s.replace(/\/\*[\s\S]*?\*\//g, " ").replace(/\/\/[^\n]*/g, " ");

let total = 0;
for (const [mod, def] of Object.entries(MODULES)) {
  const body = def.ranges.map(([a, b]) => cut(a, b)).join("\n");
  const scan = stripComments(body);
  const needs = new Map(); // sourceModule -> Set(names)
  for (const [name, home] of declHome) {
    if (home === mod) continue;
    if (new RegExp(`\\b${name}\\b`).test(scan)) {
      if (!needs.has(home)) needs.set(home, new Set());
      needs.get(home).add(name);
    }
  }
  const importLines = [...needs.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([home, names]) => `import { ${[...names].sort().join(", ")} } from "./${home}";`);
  const out = [
    ...importLines,
    importLines.length ? "" : null,
    body,
    def.extra ? "\n" + def.extra.join("\n") : null,
    "",
    `export { ${def.exports.join(", ")} };`,
    "",
  ].filter((x) => x !== null).join("\n");
  writeFileSync(join(REPO, "src", "core", mod), out);
  console.log(`${mod}: ${body.split("\n").length} lines moved, imports from [${[...needs.keys()].join(", ")}]`);
  total += body.split("\n").length;
}
console.log(`total core lines moved: ${total}`);
