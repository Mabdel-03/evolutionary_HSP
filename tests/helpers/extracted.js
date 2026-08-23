/* Assembles the extracted src/core modules into an object with the same API surface as
 * the vm-loaded pristine oracle (tests/helpers/legacy.js), so replay tests can run the
 * same code against both. Node-only test helper — never inlined into the page, so the
 * namespace-import style is fine here.
 */
import * as constants from "../../src/core/constants.js";
import * as nonlin from "../../src/core/nonlin.js";
import * as prng from "../../src/core/prng.js";
import * as tasks from "../../src/core/tasks.js";
import * as loss from "../../src/core/loss.js";
import * as circuit from "../../src/core/circuit.js";
import * as gradient from "../../src/core/gradient.js";
import * as legacy from "../../src/core/legacy.js";
import * as probe from "../../src/core/probe.js";
import * as evolution from "../../src/core/evolution.js";
import * as louvain from "../../src/core/louvain.js";

const api = {
  ...constants,
  NONLINS: nonlin.NONLINS,
  getNONLIN: nonlin.getNONLIN, setNONLIN: nonlin.setNONLIN,
  mkRng: prng.mkRng, mkGauss: prng.mkGauss,
  teacherOut: tasks.teacherOut, taskScan: tasks.taskScan, taskCrossings: tasks.taskCrossings,
  mkTask: tasks.mkTask, labelOf: tasks.labelOf,
  taskMajority: tasks.taskMajority, taskCeiling: tasks.taskCeiling,
  getTASK_KIND: tasks.getTASK_KIND, setTASK_KIND: tasks.setTASK_KIND,
  setTASK_NOISE: tasks.setTASK_NOISE, setTASK_WEDGE: tasks.setTASK_WEDGE,
  predOf: loss.predOf, lossf: loss.lossf, dLdy: loss.dLdy,
  buildEdges: circuit.buildEdges, runCircuit: circuit.runCircuit,
  plastTerm: gradient.plastTerm, gradFromTrace: gradient.gradFromTrace,
  trueGrad: gradient.trueGrad, gradFD: gradient.gradFD, cosim: gradient.cosim,
  initW: legacy.initW, train: legacy.train,
  getWINIT: legacy.getWINIT, setWINIT: legacy.setWINIT,
  readout: probe.readout, readoutAngle: probe.readoutAngle,
  fitness: probe.fitness, accOf: probe.accOf, density: probe.density,
  EVO: evolution.EVO, MAXN: evolution.MAXN, STRUCT_OPS: evolution.STRUCT_OPS,
  seedPop: evolution.seedPop, mutate: evolution.mutate, generation: evolution.generation,
  cloneM: evolution.cloneM, mutateStruct: evolution.mutateStruct,
  generationStruct: evolution.generationStruct, agesFor: evolution.agesFor,
  ageAfter: evolution.ageAfter, pickWeighted: evolution.pickWeighted,
  protCandidates: evolution.protCandidates, signsFor: evolution.signsFor,
  daleProject: evolution.daleProject, daleSignsFrom: evolution.daleSignsFrom,
  nAgesFor: evolution.nAgesFor, growNeuron: evolution.growNeuron,
  dropNeuron: evolution.dropNeuron, mutateProt: evolution.mutateProt,
  generationProtSteps: evolution.generationProtSteps, generationProt: evolution.generationProt,
  knockout: evolution.knockout,
  buildAdj: louvain.buildAdj, clusterCircuit: louvain.clusterCircuit,
  rewireMask: louvain.rewireMask, alignClusters: louvain.alignClusters,
};

/* The extracted modules are singletons; each "engine" is the same instance. Callers set
 * NONLIN/TASK_KIND per case, matching how the fixture generator's fresh realms did. */
export function makeEngine() {
  return api;
}
