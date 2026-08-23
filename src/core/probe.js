import { buildEdges, runCircuit } from "./circuit.js";
import { predOf } from "./loss.js";
import { labelOf } from "./tasks.js";

/* What the circuit computes as a function of its two inputs. Every activation is linear, so
   below the rate ceiling ŷ = a·x₁ + b·x₂ and two probes recover the whole decision rule —
   the boundary is the line a·x₁ + b·x₂ = 0.

   The probe has to be small. Training regularly drives a weight past 100, and at that scale
   a unit probe is clipped to ±RCEIL and measures the ceiling rather than the circuit: on one
   trained circuit ŷ(1,0) read −50 where the coefficient was −161. So shrink the probe until
   neither reading is saturated, then divide it back out. `saturating` reports whether inputs
   of order 1 — which is what the task actually supplies — are hitting the ceiling.

   Clipping preserves sign, so a saturated circuit still has this line as its boundary when
   OUT fires straight off the inputs. It need not when the path is longer, so a caller that
   draws the line should check it against the circuit's actual predictions. */
function readout(W,M,N){
  /* Never probe along an axis. An axis probe feeds an exact zero into one input, and the
     firing rule gates on `v===0`, so a neuron that fires for every real input can fall silent
     for the probe: on one 8-neuron circuit OUT first fired at tick 3 under (ε,0) and at tick 1
     under every generic input, and the coefficients read off that described a circuit which
     does not exist. Two generic directions, then solve the 2x2 system.
     "Did anything clip" has to look past ŷ itself — a deep circuit can return an unclipped
     output computed through a neuron saturated three ticks back — but only as far as outTick.
     ŷ is OUT's FIRST firing and the root injects dℓ/dŷ one tick later, so everything after
     outTick is downstream of the answer, and that injected error does not scale with the probe:
     a big weight on the feedback path saturates at every ε. Testing the whole trace made the
     loop shrink ε to 1e-40, underflow, and report a circuit with no output at all. */
  const clipped=r=>{
    if(r.outTick<1) return false;
    for(let t=0;t<=r.outTick;t++){ for(const s of r.trace[t].sat) if(s) return true; }
    return false;
  };
  const u1=1, u2=0.6180339887, v1=-0.7, v2=1;
  const det=u1*v2-u2*v1;
  let eps=1;
  /* Floor at 1e-23. WCLIP caps a single weight at 1e4, and a three-tick path can multiply
     those, so the probe may need to be very small indeed before nothing clips; shrinking
     costs nothing because the loop exits the moment it is clip-free, and dividing ε back out
     is exact in floating point. Stopping at 1e-15 left a circuit unreadable. */
  for(let k=0;k<24;k++){
    const ru=runCircuit(W,M,N,eps*u1,eps*u2,1,true),
          rv=runCircuit(W,M,N,eps*v1,eps*v2,1,true);
    if(!isFinite(ru.yhat)||!isFinite(rv.yhat)) break;
    if(!clipped(ru)&&!clipped(rv)){
      const p=ru.yhat/eps, q=rv.yhat/eps;
      return {a:(p*v2-q*u2)/det, b:(q*u1-p*v1)/det, eps, saturating:k>0};
    }
    eps*=0.1;
  }
  return {a:0, b:0, eps, saturating:true};
}
/* Signed angle from the circuit's decision normal to the task's, in degrees: 0 is solved,
   ±180 is a circuit that has learned the task exactly backwards. */
function readoutAngle(rd,task){
  const n=Math.hypot(rd.a,rd.b);
  /* Only an exactly silent output has no direction. A magnitude threshold here would be
     wrong: a circuit whose instructive synapse has decayed to 1e-46 still classifies at 98%,
     because the prediction is a sign and a sign does not care how small the number is. */
  if(!isFinite(n)||n===0) return null;
  const dot=(rd.a*task.w1+rd.b*task.w2)/n, det=(rd.a*task.w2-rd.b*task.w1)/n;
  return Math.atan2(det,dot)*180/Math.PI;
}

/* Fitness is the held-out ERROR RATE on the task, so lower is still better and every
   comparison below reads the same way. Accuracy is 1 − this; chance is 0.5. */
function fitness(W,M,N,batch,task,g){
  let wrong=0;
  const E=buildEdges(M,N);
  for(let k=0;k<batch;k++){ const x1=g(),x2=g(),y=labelOf(task,x1,x2);
    const q=runCircuit(W,M,N,x1,x2,y,false,E).yhat;
    if(!isFinite(q)||predOf(q)!==y) wrong++; }
  return wrong/batch;
}
const accOf=err=>1-err;
const density=(M,N)=>{ let c=0; for(let i=0;i<N;i++)for(let j=0;j<N;j++) if(M[i][j]!==0) c++; return c/(N*N); };

export { readout, readoutAngle, fitness, accOf, density };
