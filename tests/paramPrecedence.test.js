/* Pins the parameter-precedence contract fixed after the adversarial review:
 * ruleParams (per-rule tuned values, the sweep's channel) > positional eta/gam (UI
 * sliders) > rule defaults; snake_case spec keys are normalized; unknown keys throw;
 * trainDispatch must not clobber a caller's opts.ruleParams. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { trainWithRule, trainDispatch } from "../src/plasticity/pipeline.js";
import { RULES } from "../src/plasticity/rules.js";
import { makeEngine } from "./helpers/extracted.js";

const E = makeEngine();

function probeCfg(opts) {
  let seen = null;
  RULES._cfgProbe = {
    id: "_cfgProbe", defaults: { eta: 0.9, gamma: 0.8, decayPolicy: "always" },
    credit(ctx, tr, state, cfg) { seen = { ...cfg }; },
  };
  try {
    const M = [[0, 0], [1, 0]].map(r => r.slice());
    const g = E.mkGauss(E.mkRng(1));
    E.setTASK_KIND("wedge");
    const task = E.mkTask(E.mkRng(2));
    trainWithRule(M, 2, 1, 0.05, 0.01, 5, task, g, { ruleId: "_cfgProbe", ...opts });
  } finally {
    delete RULES._cfgProbe;
  }
  return seen;
}

test("positional eta/gam override defaults but NOT explicit ruleParams", () => {
  const a = probeCfg({});
  assert.equal(a.eta, 0.05);
  assert.equal(a.gamma, 0.01);
  const b = probeCfg({ ruleParams: { eta: 0.2, gamma: 0.3 } });
  assert.equal(b.eta, 0.2);
  assert.equal(b.gamma, 0.3);
});

test("snake_case spec keys are normalized; unknown keys throw", () => {
  const a = probeCfg({ ruleParams: { decay_policy: "never" } });
  assert.equal(a.decayPolicy, "never");
  assert.throws(() => probeCfg({ ruleParams: { not_a_param: 1 } }), /unknown parameter/);
});

test("trainDispatch preserves caller opts.ruleParams when its own is omitted", () => {
  // oja with weight_space magnitude via call-time opts must actually take effect:
  // run one deterministic lifetime each way; the two weight spaces must differ on a
  // signed mask, and the call-time form must equal the dispatch-time form.
  E.setNONLIN("linear"); E.setTASK_KIND("wedge");
  const run = (fn, opts) => {
    const r = E.mkRng(11), g = E.mkGauss(E.mkRng(11 * 7919 + 13));
    const M = E.seedPop(6, 1, 0.6, true, r)[0];
    const task = E.mkTask(r);
    return fn(M, 6, 20, 0.05, 0.005, 5, task, g, opts).W;
  };
  const viaDispatchParam = run(trainDispatch("oja", { weightSpace: "magnitude" }), {});
  const viaCallOpts = run(trainDispatch("oja"), { ruleParams: { weight_space: "magnitude" } });
  const effective = run(trainDispatch("oja"), {});
  assert.deepEqual(viaCallOpts, viaDispatchParam);
  assert.notDeepEqual(viaCallOpts, effective);
});
