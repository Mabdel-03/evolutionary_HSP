/* The single owner of within-lifetime structure (spec §1.5): M_life is a mutable copy of
 * the inherited genome mask; nothing else may write M_life, structural W entries, or the
 * edge list. The genome is never touched (tests deep-freeze it).
 */
import { buildEdges } from "./circuit.js";

function deepCopyMask(M) { return M.map((row) => row.slice()); }

function makeTopology(MGenome, N) {
  const topo = {
    MGenome,                       // reference only; NEVER written
    MLife: deepCopyMask(MGenome),
    edges: null,                   // {n,eI,eJ,eM} row-major, same layout as buildEdges
    inList: null,                  // Array<Int32Array> per receiver: sender indices asc
    outList: null,                 // Array<Int32Array> per sender: receiver indices asc
    edgeIndex: null,               // Int32Array(N*N): i*N+j -> k, -1 absent
    origin: new Uint8Array(N * N), // 0 absent, 1 inherited, 2 exuberant, 3 grown
    birthStep: new Int32Array(N * N).fill(-1),
    version: 0,
    dirty: false,
    N,
  };
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    if (MGenome[i][j] !== 0) { topo.origin[i * N + j] = 1; topo.birthStep[i * N + j] = 0; }
  }
  rebuild(topo);
  return topo;
}

function rebuild(topo) {
  const { MLife, N } = topo;
  topo.edges = buildEdges(MLife, N);
  const inCounts = new Array(N).fill(0), outCounts = new Array(N).fill(0);
  const { n, eI, eJ } = topo.edges;
  for (let k = 0; k < n; k++) { inCounts[eI[k]]++; outCounts[eJ[k]]++; }
  topo.inList = inCounts.map((c) => new Int32Array(c));
  topo.outList = outCounts.map((c) => new Int32Array(c));
  const ii = new Array(N).fill(0), oi = new Array(N).fill(0);
  topo.edgeIndex = new Int32Array(N * N).fill(-1);
  for (let k = 0; k < n; k++) {
    const i = eI[k], j = eJ[k];
    topo.inList[i][ii[i]++] = j;
    topo.outList[j][oi[j]++] = i;
    topo.edgeIndex[i * N + j] = k;
  }
  topo.version++;
  topo.dirty = false;
}

/** Prune edge j->i: zero mask+weight, reset all per-edge state via the provided hook. */
function pruneEdge(topo, i, j, W, resetEdgeState, meta) {
  const { N } = topo;
  if (topo.MLife[i][j] === 0) throw new Error(`pruneEdge(${i},${j}): edge absent`);
  const lostMagnitude = W[i][j];
  const sign = topo.MLife[i][j];
  const origin = topo.origin[i * N + j];
  topo.MLife[i][j] = 0;
  W[i][j] = 0;
  topo.origin[i * N + j] = 0;
  topo.birthStep[i * N + j] = -1;
  if (resetEdgeState) resetEdgeState(i, j);
  topo.dirty = true;
  return { type: meta?.cause === "cap" ? "cap_prune" : "prune", pre: j, post: i, sign,
    magnitude: lostMagnitude, origin, ...meta };
}

/** Grow edge j->i with the given sign and birth weight. */
function growEdge(topo, i, j, sign, w0, W, resetEdgeState, meta) {
  const { N } = topo;
  if (topo.MLife[i][j] !== 0) throw new Error(`growEdge(${i},${j}): edge present`);
  if (i === j && !meta?.allowSelf) throw new Error(`growEdge(${i},${i}): self-loop`);
  topo.MLife[i][j] = sign;
  W[i][j] = w0;
  topo.origin[i * N + j] = meta?.origin ?? 3;
  topo.birthStep[i * N + j] = meta?.step ?? 0;
  if (resetEdgeState) resetEdgeState(i, j);
  topo.dirty = true;
  return { type: meta?.origin === 2 ? "exuberant_init" : "grow", pre: j, post: i, sign,
    magnitude: w0, origin: meta?.origin ?? 3, ...meta };
}

/** Edge counts by origin for spec §22.6 bookkeeping. */
function topoStats(topo) {
  const { N } = topo;
  const live = { inherited: 0, exuberant: 0, grown: 0 };
  for (let i = 0; i < N * N; i++) {
    if (topo.origin[i] === 1) live.inherited++;
    else if (topo.origin[i] === 2) live.exuberant++;
    else if (topo.origin[i] === 3) live.grown++;
  }
  return { live, total: live.inherited + live.exuberant + live.grown };
}

/** Remap a per-edge Float64Array state buffer across a structural rebuild. */
function remapEdgeBuffer(oldBuf, oldEdges, newEdges, N) {
  const oldIndex = new Map();
  for (let k = 0; k < oldEdges.n; k++) oldIndex.set(oldEdges.eI[k] * N + oldEdges.eJ[k], k);
  const out = new Float64Array(newEdges.n);
  for (let k = 0; k < newEdges.n; k++) {
    const key = newEdges.eI[k] * N + newEdges.eJ[k];
    const ok = oldIndex.get(key);
    if (ok !== undefined) out[k] = oldBuf[ok];
  }
  return out;
}

export { makeTopology, rebuild, pruneEdge, growEdge, topoStats, remapEdgeBuffer };
