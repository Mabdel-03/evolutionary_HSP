import { runCircuit } from "./circuit.js";
import { OUT } from "./constants.js";
import { dLdy, lossf } from "./loss.js";

/* the plasticity term of the two-signal rule (no decay) */
function plastTerm(r,M,N){
  const D=[];
  for(let i=0;i<N;i++){ D.push(new Array(N).fill(0));
    for(let j=0;j<N;j++){ if(M[i][j]===0) continue;
      D[i][j]=r.last[i]*r.first[j]; } }      // silent neurons carry 0, so this is exact
  return D;
}
/* ── the true gradient — a ruler, never fed back into the circuit ──────────────
   Backprop through the recorded firing trace. ŷ is the output's FIRST firing, at
   tick outTick, and the root only fires at outTick+1, so nothing after outTick can
   influence ŷ and the sweep stops there. The firing pattern is held fixed: it is
   piecewise constant in W almost everywhere, which is also what a finite difference
   measures. Costs one backward sweep instead of 2×(number of synapses) forward
   passes, which is what makes large circuits and long runs affordable.            */
function gradFromTrace(r,W,M,N,y){
  const g=[]; for(let i=0;i<N;i++) g.push(new Array(N).fill(0));
  if(r.outTick<1) return g;               // output never fired ⇒ ŷ≡0, no W dependence
  let dh=new Array(N).fill(0);
  dh[OUT]=dLdy(r.yhat,y);                 // dℓ/dŷ, zero outside the margin
  for(let t=r.outTick;t>=1;t--){
    const cur=r.trace[t], prev=r.trace[t-1].h;
    const dprev=new Array(N).fill(0);
    for(let i=0;i<N;i++){
      let d=dh[i];
      if(d===0) continue;
      if(cur.h[i]===0) continue;          // i did not fire on this tick
      /* φ′ carries both the transfer function's slope and the rate ceiling's zero. It is
         exactly 1 under the linear default, so this is the same arithmetic it always was. */
      d *= cur.slope?cur.slope[i]:(cur.sat[i]?0:1);
      if(d===0) continue;
      for(let j=0;j<N;j++){
        const m=M[i][j];
        if(m===0||prev[j]===0) continue;
        g[i][j]+= d*m*prev[j];
        dprev[j]+= d*m*W[i][j];
      }
    }
    dh=dprev;
  }
  return g;
}
function trueGrad(W,M,N,x1,x2,y){
  return gradFromTrace(runCircuit(W,M,N,x1,x2,y,true),W,M,N,y);
}
/* central differences — kept only to validate gradFromTrace (see selfTest) */
function gradFD(W,M,N,x1,x2,y){
  const g=[], e=1e-5;
  for(let i=0;i<N;i++){ g.push(new Array(N).fill(0));
    for(let j=0;j<N;j++){ if(M[i][j]===0) continue;
      const o=W[i][j];
      W[i][j]=o+e; const lp=lossf(runCircuit(W,M,N,x1,x2,y).yhat,y);
      W[i][j]=o-e; const lm=lossf(runCircuit(W,M,N,x1,x2,y).yhat,y);
      W[i][j]=o; g[i][j]=(lp-lm)/(2*e); } }
  return g;
}
function cosim(A,B,N){ let d=0,na=0,nb=0;
  for(let i=0;i<N;i++)for(let j=0;j<N;j++){ d+=A[i][j]*B[i][j]; na+=A[i][j]*A[i][j]; nb+=B[i][j]*B[i][j]; }
  return (na<1e-18||nb<1e-18)?null:d/Math.sqrt(na*nb);
}

export { plastTerm, gradFromTrace, trueGrad, gradFD, cosim };
