import { cloneM } from "./evolution.js";

/* ═══════════════════ finding the submodules ═══════════════════
   Once the neuron count is free to grow, a champion stops being readable as a picture:
   sixty neurons and two hundred synapses is a hairball. So the circuit is clustered on
   the fly and drawn module by module.

   Louvain modularity maximisation, on the UNDIRECTED, UNSIGNED projection of the mask.
   Both projections are deliberate. Direction is dropped because two neurons that talk to
   each other belong together whichever way the arrow points; sign is dropped because an
   inhibitory synapse is still a wire — excitation and inhibition are what a module DOES,
   not what makes it one. The drawing keeps both, so nothing is hidden, only regrouped.

   Deterministic: nodes are visited in index order and ties go to the lowest community, so
   the same mask always yields the same partition. That removes the flicker the ALGORITHM
   would otherwise add; it does not remove the flicker the SEARCH adds, because the champion's
   wiring really does change in about four generations out of five, and roughly a quarter of
   neurons legitimately change module when it does. Pause the run to read a partition. */
function buildAdj(M,N){
  const adj=[], deg=new Float64Array(N);
  for(let i=0;i<N;i++) adj.push(new Map());
  let m2=0;                                        // sum of weights, counted twice
  for(let i=0;i<N;i++)for(let j=0;j<N;j++){
    if(i===j || M[i][j]===0) continue;             // self-loops carry no grouping information
    const a=Math.min(i,j), b=Math.max(i,j);
    if(a===i&&b===j&&M[j][i]!==0&&j<i) continue;
    adj[i].set(j,1); adj[j].set(i,1);
  }
  for(let i=0;i<N;i++){ let d=0; for(const w of adj[i].values()) d+=w; deg[i]=d; m2+=d; }
  return {adj,deg,m2};
}
/* Q = (1/2m) Σ_ij [A_ij − k_i k_j / 2m] δ(c_i,c_j) */
function modularity(adj,deg,m2,comm,N){
  if(m2<=0) return 0;
  let q=0;
  for(let i=0;i<N;i++){
    for(const [j,w] of adj[i]) if(comm[i]===comm[j]) q+=w;
    // subtracted below per community, not per pair, to keep this O(E)
  }
  const tot=new Map();
  for(let i=0;i<N;i++) tot.set(comm[i],(tot.get(comm[i])||0)+deg[i]);
  let sub=0;
  for(const t of tot.values()) sub+=t*t;
  return q/m2 - sub/(m2*m2);
}
function clusterCircuit(M,N){
  const {adj,deg,m2}=buildAdj(M,N);
  const comm=new Array(N);
  for(let i=0;i<N;i++) comm[i]=i;
  if(m2<=0) return {comm:comm.map(()=>0), k:1, Q:0, isolated:comm.map(()=>true)};

  /* one level of local moving; repeated until nothing improves */
  const tot=new Float64Array(N);
  for(let i=0;i<N;i++) tot[comm[i]]+=deg[i];
  let moved=true, guard=0;
  while(moved && guard++<40){
    moved=false;
    for(let i=0;i<N;i++){
      const ci=comm[i];
      /* weight from i into each neighbouring community */
      const wTo=new Map();
      for(const [j,w] of adj[i]) wTo.set(comm[j],(wTo.get(comm[j])||0)+w);
      tot[ci]-=deg[i];                              // remove i from its own community
      let best=ci, bestGain=(wTo.get(ci)||0)-tot[ci]*deg[i]/m2;
      /* candidates in ascending community index, so ties resolve identically every run */
      const cands=[...wTo.keys()].sort((a,b)=>a-b);
      for(const c of cands){
        if(c===ci) continue;
        const gain=wTo.get(c)-tot[c]*deg[i]/m2;
        if(gain>bestGain+1e-12){ bestGain=gain; best=c; }
      }
      tot[best]+=deg[i];
      if(best!==ci){ comm[i]=best; moved=true; }
    }
  }
  /* compact labels, ordered by first appearance so colours are stable under relabelling */
  const map=new Map(); let k=0;
  const out=new Array(N);
  for(let i=0;i<N;i++){
    if(!map.has(comm[i])) map.set(comm[i],k++);
    out[i]=map.get(comm[i]);
  }
  const isolated=[]; for(let i=0;i<N;i++) isolated.push(deg[i]===0);
  return {comm:out, k, Q:modularity(adj,deg,m2,out,N), isolated};
}
/* A degree-preserving rewiring of the same mask: the null model a modularity score has to
   beat before "modular" means anything. Any graph has SOME best partition; the question is
   whether this one is more modular than a random graph with the same degrees. */
function rewireMask(M,N,r,swaps){
  const K=cloneM(M);
  const edges=[];
  for(let i=0;i<N;i++)for(let j=0;j<N;j++) if(K[i][j]!==0) edges.push([i,j]);
  if(edges.length<2) return K;
  const n=swaps||edges.length*8;
  for(let s=0;s<n;s++){
    const a=Math.floor(r()*edges.length), b=Math.floor(r()*edges.length);
    if(a===b) continue;
    const [i1,j1]=edges[a], [i2,j2]=edges[b];
    if(i1===i2||j1===j2) continue;
    if(K[i1][j2]!==0||K[i2][j1]!==0) continue;     // keep it simple: no multi-edges
    const v1=K[i1][j1], v2=K[i2][j2];
    K[i1][j1]=0; K[i2][j2]=0; K[i1][j2]=v1; K[i2][j1]=v2;
    edges[a]=[i1,j2]; edges[b]=[i2,j1];
  }
  return K;
}
/* Match a new partition onto the previous one by maximum overlap, so a module keeps its
   colour from generation to generation. Without this the palette reshuffles every time the
   search touches one synapse and the picture reads as noise instead of structure. */
function alignClusters(newComm,oldComm,k,kOld){
  if(!oldComm) return newComm.slice();
  const ov=[];
  for(let a=0;a<k;a++) ov.push(new Float64Array(Math.max(kOld,k)));
  for(let i=0;i<newComm.length&&i<oldComm.length;i++) ov[newComm[i]][oldComm[i]]++;
  const takenOld=new Set(), map=new Array(k).fill(-1);
  const pairs=[];
  for(let a=0;a<k;a++)for(let b=0;b<ov[a].length;b++) if(ov[a][b]>0) pairs.push([ov[a][b],a,b]);
  pairs.sort((p,q)=>q[0]-p[0] || p[1]-q[1] || p[2]-q[2]);
  for(const [,a,b] of pairs){
    if(map[a]!==-1||takenOld.has(b)) continue;
    map[a]=b; takenOld.add(b);
  }
  let next=Math.max(kOld,k);
  for(let a=0;a<k;a++) if(map[a]===-1){ while(takenOld.has(next)) next++; map[a]=next; takenOld.add(next); }
  return newComm.map(c=>map[c]);
}

export { buildAdj, modularity, clusterCircuit, rewireMask, alignClusters };
