/* The bit-exact legacy replay gate (spec §11.2, invariant 5, integration 42.1).
 *
 * Fixture: tests/fixtures/legacy-traces.v1.json, generated from the pristine
 * `upstream-v3` tag by tools/gen-legacy-traces.mjs. Every case reproduces the live
 * page's stream discipline; per-sample FNV hash chains localize the first divergent
 * sample on any failure.
 *
 * Subtests:
 *  1. fixture self-check — re-derives cases live from the vm-loaded pristine core and
 *     deep-compares against the stored fixture (guards fixture rot / regeneration drift).
 *  2. replay gate — runs the extracted engine (src/core via tests/helpers/extracted.js)
 *     over every fixture case with zero tolerance.
 *  3. generation replay — full generationProt evolution generations, champion losses and
 *     mask hashes bit-exact.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { loadLegacy } from "./helpers/legacy.js";
import { makeEngine } from "./helpers/extracted.js";
import { hashW, rebuildInputs, replayCase, replayGenerationCase } from "./helpers/replay.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const fixture = JSON.parse(readFileSync(join(HERE, "fixtures", "legacy-traces.v1.json"), "utf8"));

/* Step one case sample-by-sample (trainStep), checking yhat + hash chain per sample.
 * Only usable with the vm oracle: the extracted engine deliberately drops trainStep. */
function stepCase(E, row, label) {
  const { spec } = row;
  const { M, task, g } = rebuildInputs(E, spec);
  const W = E.initW(M, spec.N, g);
  assert.equal(hashW(W), row.w0Hash, `${label}: W0 hash`);
  let h = 0x811c9dc5;
  for (let s = 0; s < spec.steps; s++) {
    const x1 = g(), x2 = g(), y = E.labelOf(task, x1, x2);
    const st = E.trainStep(W, M, spec.N, spec.eta, spec.gam, spec.clip, x1, x2, y, false);
    assert.equal(st.yhat, row.yhats[s], `${label}: yhat at sample ${s}`);
    h = hashW(W, h);
    assert.equal(h, row.chain[s], `${label}: W hash chain diverges first at sample ${s}`);
  }
}

test("fixture self-check: pristine core re-derives stored cases bit-exactly", () => {
  assert.equal(fixture.version, 1);
  assert.equal(fixture.cases.length, fixture.caseCount);
  const stride = Math.max(1, Math.floor(fixture.cases.length / 20));
  const picks = [];
  for (let i = 0; i < fixture.cases.length; i += stride) picks.push(fixture.cases[i]);
  for (const row of fixture.cases) if (row.traceRows && !picks.includes(row)) picks.push(row);
  for (const row of picks) {
    stepCase(loadLegacy(), row, `selfcheck ${JSON.stringify(row.spec)}`);
    replayCase(loadLegacy(), row, `selfcheck-train ${JSON.stringify(row.spec)}`);
  }
});

test("traced cases: stored circuit traces match live pristine traces", () => {
  for (const row of fixture.cases) {
    if (!row.traceRows) continue;
    const E = loadLegacy();
    const { spec } = row;
    const { M, task, g } = rebuildInputs(E, spec);
    const W = E.initW(M, spec.N, g);
    for (let s = 0; s < spec.steps; s++) {
      const x1 = g(), x2 = g(), y = E.labelOf(task, x1, x2);
      const st = E.trainStep(W, M, spec.N, spec.eta, spec.gam, spec.clip, x1, x2, y, true);
      const t = row.traceRows[s];
      assert.equal(st.r.yhat, t.yhat);
      assert.deepEqual(Array.from(st.r.first), t.first);
      assert.deepEqual(Array.from(st.r.last), t.last);
      assert.deepEqual(Array.from(st.r.cnt), t.cnt);
      assert.equal(st.r.errTick, t.errTick);
      assert.equal(st.r.outTick, t.outTick);
    }
  }
});

test("replay gate: extracted src/core reproduces all fixture lifetimes bit-exactly", () => {
  for (const row of fixture.cases) {
    replayCase(makeEngine(), row, `replay ${JSON.stringify(row.spec)}`);
  }
});

test("replay gate: full evolution generations bit-exact", () => {
  for (const gc of fixture.generationCases) {
    replayGenerationCase(makeEngine(), gc);
  }
});
