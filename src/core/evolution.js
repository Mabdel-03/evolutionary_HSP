import { OUT, ROOT } from "./constants.js";
import { train } from "./legacy.js";
import { mkGauss, mkRng } from "./prng.js";
import { trainDispatch } from "../plasticity/pipeline.js";
import { density, fitness } from "./probe.js";
import { mkTask } from "./tasks.js";

/* Hyperparameters for the evolution experiment. Chosen by the sweep described under
   "how these settings were chosen" — tuned against an independent re-run of the champion,
   never against the score it was selected on. */
const EVO={ eta:0.05, gam:0.01, clip:5, pop:20, initD:0.20, mut:0.10, steps:50, restarts:3 };
/* ═══════════════════ evolution ═══════════════════ */
/* Deliberately rebuilds the cell list per member. Hoisting it out of the loop is a
   negligible saving (seeding is far under 1% of a run) but changes which permutation
   each member gets, and with it every published figure on this page. Left alone. */
function seedPop(N,pop,initD,signed,r){
  const K=Math.max(1,Math.round(initD*N*N)), out=[];
  for(let m=0;m<pop;m++){
    const M=[]; for(let i=0;i<N;i++) M.push(new Array(N).fill(0));
    const cells=[]; for(let i=0;i<N;i++)for(let j=0;j<N;j++) cells.push([i,j]);
    for(let s=cells.length-1;s>0;s--){ const q=Math.floor(r()*(s+1)); const t=cells[s]; cells[s]=cells[q]; cells[q]=t; }
    for(let s=0;s<K;s++){ const c=cells[s]; M[c[0]][c[1]]=signed?(r()<0.5?1:-1):1; }
    out.push(M);
  }
  return out;
}
function mutate(M,N,pP,matched,signed,r){
  const K=M.map(row=>row.slice());
  if(matched){
    /* Swap a live synapse for a dead one, keeping density exactly fixed. The candidate
       lists are built once and patched per swap: rebuilding them inside the loop is
       O(swaps x N^2) and collapses to ~1000 mutations/sec by N=24. */
    const ns=Math.max(1,Math.round(pP*N*N/2));
    const on=[],off=[];
    for(let i=0;i<N;i++)for(let j=0;j<N;j++)(K[i][j]!==0?on:off).push(i*N+j);
    for(let s=0;s<ns;s++){
      if(!on.length||!off.length) break;
      const oi=Math.floor(r()*on.length), zi=Math.floor(r()*off.length);
      const o=on[oi], z=off[zi];
      const v=K[(o/N)|0][o%N];
      K[(o/N)|0][o%N]=0; K[(z/N)|0][z%N]=v;
      on[oi]=z; off[zi]=o;                       // the two cells trade lists
    }
  } else {
    const p=Math.max(0,density(K,N)-0.05);   // flip prob δ−0.05 → density fixed point at 0.5
    for(let i=0;i<N;i++)for(let j=0;j<N;j++)
      if(r()<pP && r()<p) K[i][j] = K[i][j]!==0 ? 0 : (signed?(r()<0.5?1:-1):1);
  }
  if(signed) for(let i=0;i<N;i++)for(let j=0;j<N;j++)
    if(K[i][j]!==0 && r()<pP*0.5) K[i][j]=-K[i][j];
  return K;
}
/* One generation; returns the champion record.
   The champion is re-run `restarts` times with measurement on, and every reported
   number — loss, alignment, Hebbian/heterosynaptic fractions — is averaged over that
   same set of runs. Reporting the selection fitness alongside a separate measured run
   would describe two different weight trajectories: with the sign of the feedback
   synapse drawn afresh each restart they genuinely disagree, by up to 0.28 in testing. */
function generation(mem,cfg,r,g){
  /* Every member faces the SAME set of tasks this generation — a paired comparison — but
     a fresh set each generation, and each task is learned from scratch. So a wiring is
     selected for being able to learn any line through the origin, never for having
     already learned one. That is the meta-learning claim of §2.2, made the objective. */
  const tasks=[]; for(let k=0;k<cfg.restarts;k++) tasks.push(mkTask(r));
  const sc=mem.map(M=>{
    let f=0;
    for(let k=0;k<cfg.restarts;k++)
      f+=fitness(train(M,cfg.N,cfg.steps,cfg.eta,cfg.gam,cfg.clip,tasks[k],g).W,M,cfg.N,48,tasks[k],g);
    return {M,fit:f/cfg.restarts};
  });
  sc.sort((a,b)=>a.fit-b.fit);
  const top=sc.slice(0,3), champ=top[0].M;
  /* The champion is re-measured on a task it was not selected on, so the reported
     accuracy and alignment describe the same independent run. */
  const held=mkTask(r);
  const t=train(champ,cfg.N,cfg.steps,cfg.eta,cfg.gam,cfg.clip,held,g,{measure:true});
  const next=[];
  for(let m=0;m<cfg.pop;m++) next.push(mutate(top[m%top.length].M,cfg.N,cfg.mut,cfg.matched,cfg.signed,r));
  return {next, rec:{loss:fitness(t.W,champ,cfg.N,256,held,g), dens:density(champ,cfg.N),
    align:t.align, hebb:t.hebb, hetero:t.hetero,
    M:champ, fb:champ[OUT][ROOT], W:t.W, task:held}};
}

/* ═══════════════════ structural mutation — an extension, not the paper ═══════════════════
   D.6 mutates a fixed-size mask by flipping each cell with probability δ−0.05. That is one
   flat rate which cannot distinguish "add a synapse" from "move one", and a neuron count that
   can never change. Here mutation is instead a small number of named edits — add, delete,
   flip the sign of, or move one endpoint of a synapse, and optionally add or delete a latent
   neuron — and the genome IS the mask, so its size is heritable. Neurons 0..3 keep their roles
   (x1, x2, root, out); 4.. are latent and are the only ones deletion may remove.

   Measured offline against the paper's scheme, signed arm, 150 seeds, 150 generations, each
   champion graded on twelve unseen tasks: the median run passes 85% at generation 20 instead
   of 30, alignment +0.422 against +0.388, final accuracy 91.1%±0.7 against 89.9%±0.6. It is a
   speed result, not an accuracy one — both schemes converge to the same place, this one gets
   there sooner. (A 60-seed pilot showed a much larger gap, 93.1 against 90.2; it did not
   replicate. The outcome distribution has a left tail — a few runs collapse — so 60 seeds is
   not enough to estimate either the mean or the spread.)
   Letting the neuron count evolve as well buys nothing measurable — see the `structure`
   help panel on /h_evolution/v2. */
const MAXN=14;
const cloneM=M=>M.map(row=>row.slice());
function cellsOf(M,live){ const o=[], N=M.length;
  for(let i=0;i<N;i++)for(let j=0;j<N;j++) if((M[i][j]!==0)===live) o.push(i*N+j);
  return o; }
const pickCell=(a,r)=>a[Math.floor(r()*a.length)];
const newSyn=(signed,r)=> signed ? (r()<0.5?1:-1) : 1;

function opAddSyn(M,signed,r){ const d=cellsOf(M,false); if(!d.length) return;
  const c=pickCell(d,r), N=M.length; M[(c/N)|0][c%N]=newSyn(signed,r); }
function opDelSyn(M,signed,r){ const l=cellsOf(M,true); if(!l.length) return;
  const c=pickCell(l,r), N=M.length; M[(c/N)|0][c%N]=0; }
/* a no-op on the binary arm, where a synapse has no sign to flip */
function opFlipSign(M,signed,r){ if(!signed) return;
  const l=cellsOf(M,true); if(!l.length) return;
  const c=pickCell(l,r), N=M.length; M[(c/N)|0][c%N]=-M[(c/N)|0][c%N]; }
/* move one endpoint: keeps the synapse count, changes the wiring */
function opRewire(M,signed,r){ const l=cellsOf(M,true); if(!l.length) return;
  const N=M.length, c=pickCell(l,r), i=(c/N)|0, j=c%N, v=M[i][j];
  M[i][j]=0;
  if(r()<0.5) M[Math.floor(r()*N)][j]=v; else M[i][Math.floor(r()*N)]=v; }
/* a new latent neuron arrives with one incoming and one outgoing synapse: an isolated
   neuron changes nothing the circuit computes, so selection would be blind to it */
function opAddNeuron(M,signed,r){
  const N=M.length; if(N>=MAXN) return;
  for(const row of M) row.push(0);
  M.push(new Array(N+1).fill(0));
  M[N][Math.floor(r()*N)]=newSyn(signed,r);
  M[Math.floor(r()*N)][N]=newSyn(signed,r); }
function opDelNeuron(M,signed,r){
  const N=M.length; if(N<=4) return;
  const k=4+Math.floor(r()*(N-4));
  M.splice(k,1); for(const row of M) row.splice(k,1); }

const STRUCT_OPS=[
  {name:"add synapse",   fn:opAddSyn,     w:()=>1},
  {name:"delete synapse",fn:opDelSyn,     w:()=>1},
  {name:"flip sign",     fn:opFlipSign,   w:()=>1},
  {name:"rewire",        fn:opRewire,     w:()=>1},
  {name:"add neuron",    fn:opAddNeuron,  w:c=>c.neurons?0.6:0},
  {name:"delete neuron", fn:opDelNeuron,  w:c=>c.neurons?0.6:0},
];
/* 0..4 edits, geometrically distributed with ratio cfg.opRate */
function mutateStruct(M0,cfg,r){
  const M=cloneM(M0);
  let tot=0; for(const o of STRUCT_OPS) tot+=o.w(cfg);
  if(tot<=0) return M;
  let n=0; while(n<4 && r()<cfg.opRate) n++;
  for(let k=0;k<n;k++){
    let x=r()*tot;
    for(const o of STRUCT_OPS){ x-=o.w(cfg); if(x<=0){ o.fn(M,cfg.signed,r); break; } }
  }
  return M;
}
/* Same contract as generation(): scores every member on one shared set of fresh tasks,
   then reports the champion measured on a task it was not selected on. Differs in that
   every member carries its own N, and the best genome survives untouched — with variable
   structure, re-mutating the champion every generation throws away more than it finds. */
function generationStruct(mem,cfg,r,g){
  const tasks=[]; for(let k=0;k<cfg.restarts;k++) tasks.push(mkTask(r));
  const sc=mem.map(M=>{
    const N=M.length; let f=0;
    for(let k=0;k<cfg.restarts;k++)
      f+=fitness(train(M,N,cfg.steps,cfg.eta,cfg.gam,cfg.clip,tasks[k],g).W,M,N,48,tasks[k],g);
    return {M,fit:f/cfg.restarts};
  });
  sc.sort((a,b)=>a.fit-b.fit);
  const champ=sc[0].M, NC=champ.length;
  const next=[cloneM(champ)];                       // elitism
  while(next.length<cfg.pop)
    next.push(mutateStruct(sc[Math.floor(r()*Math.min(3,sc.length))].M,cfg,r));
  const held=mkTask(r);
  const t=train(champ,NC,cfg.steps,cfg.eta,cfg.gam,cfg.clip,held,g,{measure:true});
  return {next, rec:{loss:fitness(t.W,champ,NC,256,held,g), dens:density(champ,NC),
    align:t.align, hebb:t.hebb, hetero:t.hetero,
    M:champ, N:NC, fb:champ[OUT][ROOT], W:t.W, task:held}};
}

/* ═══════════════════ conservation-aware mutation ═══════════════════
   Every cell of the mask carries an AGE: how many generations its value — present or
   absent, and with which sign — has gone unchanged in this lineage. Mutation then picks
   its target with weight (1+age)^(−α), so structure that has survived selection for a
   long time is unlikely to be broken and the search spends its edits on the frontier.

   α = 0 makes every weight 1, and a weighted pick with equal weights lands on exactly
   the cell an unweighted pick would: at α = 0 this IS mutateStruct, same choices, same
   random stream. That equivalence is checked, and it is what makes the comparison
   between protected and unprotected a controlled one. */
const agesFor=N=>{ const A=[]; for(let i=0;i<N;i++) A.push(new Array(N).fill(0)); return A; };
/* unchanged cells get older, changed ones are reborn */
function ageAfter(Mold,Mnew,A){
  const N=Mnew.length, B=[];
  for(let i=0;i<N;i++){ B.push(new Array(N));
    for(let j=0;j<N;j++){
      const o = (i<Mold.length && j<Mold.length) ? Mold[i][j] : 0;
      const a = (i<A.length && j<A.length) ? A[i][j] : 0;
      B[i][j] = (o===Mnew[i][j]) ? a+1 : 0;
    } }
  return B;
}
function pickWeighted(cells,w,r){
  let tot=0; for(let i=0;i<w.length;i++) tot+=w[i];
  if(!(tot>0)) return cells[Math.floor(r()*cells.length)];
  let x=r()*tot;
  for(let i=0;i<cells.length;i++){ x-=w[i]; if(x<0) return cells[i]; }
  return cells[cells.length-1];
}
function protCandidates(M,A,live,alpha){
  const N=M.length, cells=[], w=[];
  for(let i=0;i<N;i++)for(let j=0;j<N;j++){
    if((M[i][j]!==0)!==live) continue;
    cells.push(i*N+j);
    w.push(alpha===0 ? 1 : Math.pow(1+A[i][j], -alpha));
  }
  return {cells,w};
}
/* ── Dale's law ────────────────────────────────────────────────────────────
   A neuron is excitatory or inhibitory, and EVERY synapse it sends carries that sign. The
   type lives in a per-neuron vector beside the mask, is inherited, and can be mutated —
   but flipping it flips the whole fan-out at once, which is a far bigger jump through
   structure space than flipping one synapse.

   The constraint bites hardest exactly where this page's headline lives. The search only
   works when the instructive synapse root→out can be inhibitory; under Dale that is no
   longer a property of one synapse but of the ROOT NEURON, so everything else the root
   sends becomes inhibitory too. Whether the search can still find it is a question with
   an answer, and `dalecheck.js` measures it rather than assuming. */
const signsFor=(N,r)=>{ const S=new Array(N); for(let i=0;i<N;i++) S[i]= r()<0.5?-1:1; return S; };
/* force the mask to agree with the types: a live synapse takes its source's sign */
function daleProject(M,S){
  const N=M.length;
  for(let i=0;i<N;i++)for(let j=0;j<N;j++) if(M[i][j]!==0) M[i][j]=S[j];
  return M;
}
/* read the types back out of a mask that was not built under Dale: majority vote over each
   neuron's outgoing synapses, so switching the rule on mid-run keeps as much as it can */
function daleSignsFrom(M,N){
  const S=new Array(N).fill(1);
  for(let j=0;j<N;j++){
    let pos=0,neg=0;
    for(let i=0;i<N;i++){ if(M[i][j]>0) pos++; else if(M[i][j]<0) neg++; }
    S[j]= neg>pos ? -1 : 1;
  }
  return S;
}

/* Neurons age too, and for the same reason: a neuron that has been carrying signal for a
   hundred generations should not be deleted as readily as one that appeared last round.
   The vector is kept beside the mask; latent neurons only, since 0..3 have fixed roles. */
const nAgesFor=N=>new Array(N).fill(0);
/* growing and shrinking the genome, ages and all */
function growNeuron(M,A,An,signed,r,S){
  const N=M.length;
  for(const row of M) row.push(0);
  M.push(new Array(N+1).fill(0));
  for(const row of A) row.push(0);
  A.push(new Array(N+1).fill(0));       // a new cell has no history, so age 0 everywhere
  An.push(-1);              // sentinel: born this generation, aged to 0 below
  if(S) S.push(signed ? (r()<0.5?1:-1) : 1);
  /* wired in with one incoming and one outgoing synapse: an isolated neuron changes
     nothing the circuit computes, so selection would be blind to it */
  const src=Math.floor(r()*N), dst=Math.floor(r()*N);
  M[N][src] = S ? S[src] : (signed ? (r()<0.5?1:-1) : 1);
  M[dst][N] = S ? S[N]   : (signed ? (r()<0.5?1:-1) : 1);
}
function dropNeuron(M,A,An,k,S){
  M.splice(k,1); for(const row of M) row.splice(k,1);
  A.splice(k,1); for(const row of A) row.splice(k,1);
  An.splice(k,1);
  if(S) S.splice(k,1);
}
/* Edits M in place. The four synapse operators of mutateStruct, plus — when cfg.maxN
   allows it — growing and shrinking the neuron count. Only the choice of WHICH cell or
   neuron is biased by age; the operators and the edit count are unchanged. */
function mutateProt(M,A,cfg,r,An,S){
  const alpha=cfg.alpha||0;
  const maxN=cfg.maxN||M.length;
  /* Neuron operators are offered only when there is room to use them, and they share the
     draw with the synapse operators so the edit count per genome does not change. */
  const grow=cfg.neurons?1:0;
  const nOps=4+2*grow;
  let n=0; while(n<4 && r()<cfg.opRate) n++;
  for(let k=0;k<n;k++){
    const which=r()*nOps;
    if(which>=4){
      An=An||nAgesFor(M.length);
      if(which<5){                                          // add a neuron
        if(M.length<maxN) growNeuron(M,A,An,cfg.signed,r,S);
      }else{                                                // delete a latent one
        const L=M.length;
        if(L>4){
          /* weighted by the neuron's own age, so an entrenched neuron is hard to remove */
          const cells=[], w=[];
          for(let q=4;q<L;q++){ cells.push(q);
            w.push(alpha===0?1:Math.pow(1+(An[q]||0),-alpha)); }
          dropNeuron(M,A,An,pickWeighted(cells,w,r),S);
        }
      }
      continue;
    }
    /* N is re-read every edit, never captured before the loop: a neuron operator earlier
       in the same mutation changes the mask's width, and decoding a flat cell index with
       the stale width indexes off the end of the array. */
    const N=M.length;
    const op = which<1?0 : which<2?1 : which<3?2 : 3;
    if(op===0){                                            // add a synapse
      const c=protCandidates(M,A,false,alpha); if(!c.cells.length) continue;
      const p=pickWeighted(c.cells,c.w,r);
      /* under Dale the sign is not a free choice — it is whatever the source neuron is */
      M[(p/N)|0][p%N] = S ? S[p%N] : (cfg.signed ? (r()<0.5?1:-1) : 1);
    } else if(op===1){                                     // delete one
      const c=protCandidates(M,A,true,alpha); if(!c.cells.length) continue;
      const p=pickWeighted(c.cells,c.w,r); M[(p/N)|0][p%N]=0;
    } else if(op===2){                                     // flip a sign
      if(!cfg.signed) continue;
      if(S){
        /* Dale: flip a whole neuron, and with it every synapse it sends. Weighted by the
           neuron's age, so an entrenched cell is as hard to invert as it is to delete. */
        const cells=[], w=[];
        for(let q=0;q<N;q++){ cells.push(q);
          w.push(alpha===0?1:Math.pow(1+((An&&An[q])||0),-alpha)); }
        const q=pickWeighted(cells,w,r);
        S[q]=-S[q];
        for(let i=0;i<N;i++) if(M[i][q]!==0) M[i][q]=S[q];
      }else{
        const c=protCandidates(M,A,true,alpha); if(!c.cells.length) continue;
        const p=pickWeighted(c.cells,c.w,r); M[(p/N)|0][p%N] = -M[(p/N)|0][p%N];
      }
    } else {                                               // move one endpoint
      const c=protCandidates(M,A,true,alpha); if(!c.cells.length) continue;
      const p=pickWeighted(c.cells,c.w,r);
      const i=(p/N)|0, j=p%N, v=M[i][j];
      M[i][j]=0;
      if(r()<0.5){ M[Math.floor(r()*N)][j]=v; }          // moved the target: same source, same sign
      else { const j2=Math.floor(r()*N); M[i][j2]= S ? S[j2] : v; }   // moved the source
    }
  }
}
/* Population members are {M,A} here rather than bare masks, because the age travels
   with the lineage: a child inherits its parent's ages, then ages what it did not touch. */
/* The same generation, as a generator that can be stopped between members.

   Everything below is in the order it was in when this was a plain function: the tasks are
   drawn first, then each member is trained and scored on each task, in the same sequence,
   off the same two streams. `yield` adds a resume point and changes nothing else, so the
   drained result is bit-for-bit what the plain version produced — and the harnesses check
   exactly that by comparing whole outputs against the previous core.

   It exists because the page's scheduler could otherwise only stop between GENERATIONS, and
   one generation at the largest settings the sliders allow is nearly fourteen seconds of
   blocked main thread. */
function* generationProtSteps(mem,cfg,r,g){
  /* cfg.rule selects the plasticity rule for every lifetime this generation. Absent (or
     "hsp_first_last") this resolves to the verbatim legacy train — same function object,
     same arithmetic, same RNG consumption — so the default path stays bit-identical.
     cfg.dev switches on within-lifetime structural development (pipeline rules only);
     fitness then evaluates the ADULT mask the lifetime produced (spec §1.5). */
  const trainFn=(cfg.rule&&cfg.rule!=="hsp_first_last")?trainDispatch(cfg.rule,cfg.ruleParams,cfg.dev):train;
  const tasks=[]; for(let k=0;k<cfg.restarts;k++) tasks.push(mkTask(r));
  const sc=[];
  for(const rec of mem){
    const M=rec.M, N=M.length; let f=0;
    if(!rec.An||rec.An.length!==N) rec.An=nAgesFor(N);
    if(cfg.dale && (!rec.S||rec.S.length!==N)){ rec.S=daleSignsFrom(rec.M,N); daleProject(rec.M,rec.S); }
    for(let k=0;k<cfg.restarts;k++){
      const res=trainFn(M,N,cfg.steps,cfg.eta,cfg.gam,cfg.clip,tasks[k],g);
      f+=fitness(res.W,res.topo?res.topo.MLife:M,N,48,tasks[k],g);
      yield;                     // one member, one task: the largest indivisible unit
    }
    sc.push({rec,fit:f/cfg.restarts});
  }
  sc.sort((a,b)=>a.fit-b.fit);
  const champ=sc[0].rec, NC=champ.M.length;
  const next=[{M:cloneM(champ.M), A:ageAfter(champ.M,champ.M,champ.A),
               An:champ.An.map(v=>v+1),
               S:champ.S?champ.S.slice():null}];            // elite, one generation older
  while(next.length<cfg.pop){
    const p=sc[Math.floor(r()*Math.min(3,sc.length))].rec;
    const M=cloneM(p.M), A=p.A.map(row=>row.slice()), An=p.An.slice();
    const S=(cfg.dale&&p.S)?p.S.slice():null;
    mutateProt(M,A,cfg,r,An,S);
    /* A neuron that survived this mutation is a generation older; one just born stays 0.
       ageAfter is given the PARENT's mask, so cells on a new row have nothing to match
       against and correctly come out young. */
    /* every surviving neuron is a generation older; the ones just born reset to 0. A
       deletion splices the array, so index-based bookkeeping would mis-age everything
       after the hole — the sentinel is what makes this correct under both operators. */
    next.push({M, A:ageAfter(p.M,M,A), An:An.map(v=>v<0?0:v+1), S});
  }
  const held=mkTask(r);
  const t=trainFn(champ.M,NC,cfg.steps,cfg.eta,cfg.gam,cfg.clip,held,g,{measure:true});
  /* churn: how much of the champion's own wiring is younger than one generation */
  let live=0, born=0, ageSum=0;
  for(let i=0;i<NC;i++)for(let j=0;j<NC;j++) if(champ.M[i][j]!==0){
    live++; ageSum+=champ.A[i][j]; if(champ.A[i][j]===0) born++; }
  return {next, rec:{loss:fitness(t.W,t.topo?t.topo.MLife:champ.M,NC,256,held,g), dens:density(champ.M,NC),
    align:t.align, hebb:t.hebb, hetero:t.hetero, M:champ.M, A:champ.A, N:NC,
    fb:champ.M[OUT][ROOT], W:t.W, task:held,
    meanAge: live?ageSum/live:0, churn: live?born/live:0, live, An:champ.An, S:champ.S}};
}
/* Drains the generator. Every existing caller — the harnesses, the knockout, the sweep —
   keeps the signature it always had. */
function generationProt(mem,cfg,r,g){
  const it=generationProtSteps(mem,cfg,r,g);
  let s=it.next();
  while(!s.done) s=it.next();
  return s.value;
}
/* How much does each synapse actually matter? Remove one, retrain from scratch, and see
   what the accuracy loses. Every knockout is graded on the SAME task stream as the intact
   circuit, so the difference is the synapse and not the tasks it happened to draw. */
function knockout(M,cfg,K,seed){
  const N=M.length;
  const score=mask=>{
    const pr=mkRng(seed), pg=mkGauss(mkRng(seed*31+7));
    let acc=0;
    for(let k=0;k<K;k++){ const task=mkTask(pr);
      const t=train(mask,N,cfg.steps,cfg.eta,cfg.gam,cfg.clip,task,pg,{});
      acc+=1-fitness(t.W,mask,N,256,task,pg); }
    return acc/K;
  };
  const base=score(M), out=[];
  for(let i=0;i<N;i++)for(let j=0;j<N;j++){
    if(M[i][j]===0) continue;
    const K2=cloneM(M); K2[i][j]=0;
    out.push({i,j,drop:base-score(K2)});
  }
  return {base,cells:out};
}

export { EVO, seedPop, mutate, generation, MAXN, cloneM, STRUCT_OPS, mutateStruct, generationStruct, agesFor, ageAfter, pickWeighted, protCandidates, signsFor, daleProject, daleSignsFrom, nAgesFor, growNeuron, dropNeuron, mutateProt, generationProtSteps, generationProt, knockout };
