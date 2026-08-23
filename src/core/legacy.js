import { buildEdges, runCircuit } from "./circuit.js";
import { WCLIP } from "./constants.js";
import { cosim, gradFromTrace, plastTerm } from "./gradient.js";
import { predOf } from "./loss.js";
import { labelOf } from "./tasks.js";

/* Synapses are born with magnitude WINIT·|N(0,1)|; the sign lives in the mask. The scale
   is load-bearing rather than cosmetic: an instructive synapse decays at rate η·e²+γ and
   the total learning it can drive before dying is proportional to its birth weight, so a
   circuit whose feedback starts too small freezes before it has solved anything. */
let WINIT=0.5;
function initW(M,N,g){
  const W=[]; for(let i=0;i<N;i++){ W.push(new Array(N).fill(0));
    for(let j=0;j<N;j++) if(M[i][j]!==0) W[i][j]=WINIT*Math.abs(g()); }
  return W;
}
/* Inner loop. `clip` bounds the Frobenius norm of one update — Appendix D.3 clips update
   norms at 5 for the same reason: without it the Hebbian branch of this rule is positive
   feedback and a bad circuit reaches the weight ceiling in a few dozen steps, which swamps
   every fitness comparison. clip<=0 disables it. */
function train(M,N,steps,eta,gam,clip,task,g,opts){
  opts=opts||{};
  const W=opts.W||initW(M,N,g);
  const curve=opts.curve?[]:null;
  let aS=0,aN=0,hb=0,he=0,mN=0, lAcc=0,lN=0;
  /* Alignment is averaged from 5% of the way in to the end. A short burn-in is skipped
     because the random init dominates; measuring only the tail would miss circuits that
     ascend early and then saturate against the weight clip. */
  const from=opts.measure?Math.floor(steps*0.05):steps+1;
  /* Long inner loops subsample the alignment measurement: past a few hundred samples
     the mean has converged and every extra one only costs time. */
  const every=opts.measure?Math.max(1,Math.floor((steps-from)/400)):1;
  /* The mask is fixed for the whole run, so its edge list is built once here and reused by
     every sample — rebuilding it per sample would hand back the O(N²) it exists to avoid. */
  const E=buildEdges(M,N), eI=E.eI, eJ=E.eJ, eN=E.n;
  for(let s=0;s<steps;s++){
    const x1=g(),x2=g(),y=labelOf(task,x1,x2);
    const measuring = s>=from && (s-from)%every===0;
    const r=runCircuit(W,M,N,x1,x2,y,measuring,E);
    lAcc+=(predOf(r.yhat)===y)?1:0; lN++;          // running accuracy for the curve
    if(curve && (s%Math.max(1,Math.floor(steps/120))===0)){ curve.push({s,l:lAcc/lN}); lAcc=0; lN=0; }
    if(measuring){
      const a=cosim(plastTerm(r,M,N), gradFromTrace(r,W,M,N,y).map(q=>q.map(v=>-v)), N);
      if(a!==null){ aS+=a; aN++; }
      let b=0,e=0;
      for(let i=0;i<N;i++){ if(r.cnt[i]===0) continue;
        if(r.last[i]===r.first[i]) b++; else e++; }
      hb+=b/N; he+=e/N; mN++;
    }
    /* ΔW = η·h^last·h^firstᵀ − γW, rescaled if its norm exceeds the clip. Two passes over
       the mask rather than materialising ΔW: measure the norm, then apply with a factor. */
    let nrm=0;
    for(let k=0;k<eN;k++){ const i=eI[k], j=eJ[k];
      const d=eta*(r.last[i]*r.first[j])-gam*W[i][j]; nrm+=d*d; }
    let scale=1;
    if(!isFinite(nrm)) scale=0;                              // already diverged; skip this step
    else if(clip>0 && nrm>clip*clip) scale=clip/Math.sqrt(nrm);
    for(let k=0;k<eN;k++){ const i=eI[k], j=eJ[k], Wi=W[i];
      Wi[j]+= scale*(eta*(r.last[i]*r.first[j]) - gam*Wi[j]);
      if(!isFinite(Wi[j])) Wi[j]=0;
      if(Wi[j]>WCLIP) Wi[j]=WCLIP; else if(Wi[j]<-WCLIP) Wi[j]=-WCLIP;
    }
  }
  return {W, curve, align:aN?aS/aN:null, hebb:mN?hb/mN:0, hetero:mN?he/mN:0};
}

function getWINIT(){ return WINIT; }
function setWINIT(v){ WINIT = v; }

export { WINIT, initW, train, getWINIT, setWINIT };
