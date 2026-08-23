/* The legacy replay oracle.
 *
 * Loads the pristine upstream simulator (git tag `upstream-v3`, the exact code behind
 * every published number) and runs its pure compute core inside a `node:vm` sandbox.
 * Everything replay-related keys off this one module: the fixture generator, the
 * bit-exact replay tests, and the extraction self-checks all call `loadLegacy()`.
 *
 * The oracle is pinned to the git tag, not the working tree, so later edits to
 * index.html can never silently weaken it. The md5 gate makes tampering loud.
 *
 * The slice L508..(before mkChunker) is verified DOM-free: no document/window/
 * performance/timer/Math.random references. Running legacy and new engine in the same
 * V8 process is what makes bit-exactness of Math.log/cos/exp (mkGauss) a guarantee
 * rather than a hope.
 */
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import vm from "node:vm";

export const PRISTINE_TAG = "upstream-v3";
export const PRISTINE_MD5 = "c0fac739b752b84f629577fdca8442fd";

const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..");

/** Fetch the pristine page source from git, md5-gated. */
export function pristineSource() {
  const src = execFileSync("git", ["show", `${PRISTINE_TAG}:index.html`], {
    cwd: REPO_ROOT,
    encoding: "utf8",
    maxBuffer: 1 << 24,
  });
  const md5 = createHash("md5").update(src).digest("hex");
  if (md5 !== PRISTINE_MD5) {
    throw new Error(
      `pristine ${PRISTINE_TAG}:index.html md5 mismatch: got ${md5}, want ${PRISTINE_MD5}`
    );
  }
  return src;
}

/** Slice the pure compute core out of the page source ("use strict" .. before mkChunker). */
export function coreSlice(src) {
  const lines = src.split("\n");
  const start = lines.findIndex((l) => l.trim() === '"use strict";');
  const end = lines.findIndex((l) => l.includes("function mkChunker()"));
  if (start < 0 || end < 0 || end <= start) {
    throw new Error(`core slice markers not found (start=${start}, end=${end})`);
  }
  const slice = lines.slice(start, end).join("\n");
  // scan CODE only — comments legitimately use words like "window" as English prose
  const codeOnly = slice.replace(/\/\*[\s\S]*?\*\//g, " ").replace(/\/\/[^\n]*/g, " ");
  const banned = /\b(document|window|performance|setTimeout|setInterval|requestAnimationFrame|localStorage|navigator|fetch)\b|Math\.random|new Date|Date\.now/;
  const hit = codeOnly.match(banned);
  if (hit) throw new Error(`core slice contains banned reference: ${hit[0]}`);
  return slice;
}

const EPILOGUE = `;__exports = {
  IN1, IN2, ROOT, OUT, RCEIL, WCLIP, CHANCE, EVO, MAXN, STRUCT_OPS,
  mkRng, mkGauss,
  mkTask, labelOf, taskScan, taskCrossings, taskMajority, taskCeiling,
  lossf, dLdy, predOf, accOf,
  buildEdges, runCircuit, scratchFor, plastTerm, gradFromTrace, trueGrad, gradFD, cosim,
  initW, train, trainStep, readout, readoutAngle, fitness, density,
  seedPop, mutate, generation, cloneM, mutateStruct, generationStruct,
  agesFor, ageAfter, pickWeighted, protCandidates,
  signsFor, daleProject, daleSignsFrom, nAgesFor, growNeuron, dropNeuron,
  mutateProt, generationProtSteps, generationProt, knockout,
  buildAdj, clusterCircuit, rewireMask, alignClusters,
  getNONLIN: () => NONLIN,   setNONLIN: (v) => { NONLIN = v; },
  getWINIT:  () => WINIT,    setWINIT:  (v) => { WINIT = v; },
  getTASK_KIND: () => TASK_KIND, setTASK_KIND: (v) => { TASK_KIND = v; },
  getTASK_NOISE: () => TASK_NOISE, setTASK_NOISE: (v) => { TASK_NOISE = v; },
  getTASK_WEDGE: () => TASK_WEDGE, setTASK_WEDGE: (v) => { TASK_WEDGE = v; },
};`;

/**
 * Load the pristine core into a fresh vm realm and return its exports.
 * Each call returns an independent realm (independent NONLIN/WINIT/TASK_* globals
 * and scratch buffers), so tests cannot contaminate one another.
 */
export function loadLegacy() {
  const code = coreSlice(pristineSource()) + "\n" + EPILOGUE;
  const sandbox = { __exports: null };
  vm.createContext(sandbox);
  vm.runInContext(code, sandbox, { filename: `${PRISTINE_TAG}:index.html<core>` });
  if (!sandbox.__exports || typeof sandbox.__exports.train !== "function") {
    throw new Error("legacy core loaded but exports are incomplete");
  }
  return sandbox.__exports;
}
