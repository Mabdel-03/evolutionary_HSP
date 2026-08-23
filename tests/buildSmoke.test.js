/* Certifies the single-file build: the core inlined into dist/index.html must be
 * bit-identical in behavior to the modular src/core (and hence to the pristine page,
 * via the replay gate). The dist page keeps the pristine page's script shape —
 * "use strict" .. mkChunker — so the same slice trick used by the legacy oracle
 * extracts the dist core for vm execution. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import vm from "node:vm";
import { buildPage } from "../tools/build-page.mjs";
import { coreSlice } from "./helpers/legacy.js";
import { replayCase, replayGenerationCase } from "./helpers/replay.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const fixture = JSON.parse(readFileSync(join(HERE, "fixtures", "legacy-traces.v1.json"), "utf8"));

const DIST_EPILOGUE = `;__exports = {
  mkRng, mkGauss, mkTask, labelOf, seedPop, signsFor, daleProject, initW, train, fitness,
  generationProt, agesFor, nAgesFor,
  setNONLIN, setTASK_KIND,
};`;

function loadDistCore() {
  const { out } = buildPage();
  const src = readFileSync(out, "utf8");
  const code = coreSlice(src) + "\n" + DIST_EPILOGUE;
  const sandbox = { __exports: null };
  vm.createContext(sandbox);
  vm.runInContext(code, sandbox, { filename: "dist/index.html<core>" });
  assert.ok(sandbox.__exports && typeof sandbox.__exports.train === "function",
    "dist core loaded but exports incomplete");
  return sandbox.__exports;
}

test("dist core replays fixture lifetimes bit-exactly", () => {
  const E = loadDistCore();
  const stride = Math.max(1, Math.floor(fixture.cases.length / 40));
  for (let i = 0; i < fixture.cases.length; i += stride) {
    const row = fixture.cases[i];
    replayCase(E, row, `dist-replay ${JSON.stringify(row.spec)}`);
  }
});

test("dist core replays one full evolution generation case bit-exactly", () => {
  const E = loadDistCore();
  replayGenerationCase(E, fixture.generationCases[0]);
});
