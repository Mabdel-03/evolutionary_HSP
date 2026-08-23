import { buildEdges, runCircuit } from "./circuit.js";
import { WCLIP } from "./constants.js";
import { cosim, gradFromTrace, plastTerm } from "./gradient.js";
import { initW } from "./legacy.js";
import { predOf } from "./loss.js";
import { labelOf } from "./tasks.js";

/* The legacy-wired projected baseline (`hsp_first_last_legacy_projected`).
 *
 * A DELIBERATE near-duplicate of legacy.js's train(): identical arithmetic, identical
 * interleaved-g stream consumption, identical clipping — the ONLY change is the final
 * clamp, which floors W at 0 instead of −WCLIP (spec §3.3's magnitude projection).
 * Its trajectory is therefore bit-identical to the legacy arm up to the first update
 * that would have driven a weight negative, which is exactly what makes it the arm
 * that isolates the W>=0 projection from every other pipeline difference
 * (named streams, component structure). Do not refactor the duplication away: sharing
 * code with legacy.js would put the legacy arm's bit-exactness at the mercy of edits
 * made for this variant. The projectedDivergence test pins both behaviors.
 */
function trainLegacyProjected(M,N,steps,eta,gam,clip,task,g,opts){
  opts=opts||{};
  const W=opts.W||initW(M,N,g);
  const curve=opts.curve?[]:null;
  let aS=0,aN=0,hb=0,he=0,mN=0, lAcc=0,lN=0;
  const from=opts.measure?Math.floor(steps*0.05):steps+1;
  const every=opts.measure?Math.max(1,Math.floor((steps-from)/400)):1;
  const E=buildEdges(M,N), eI=E.eI, eJ=E.eJ, eN=E.n;
  for(let s=0;s<steps;s++){
    const x1=g(),x2=g(),y=labelOf(task,x1,x2);
    const measuring = s>=from && (s-from)%every===0;
    const r=runCircuit(W,M,N,x1,x2,y,measuring,E);
    lAcc+=(predOf(r.yhat)===y)?1:0; lN++;
    if(curve && (s%Math.max(1,Math.floor(steps/120))===0)){ curve.push({s,l:lAcc/lN}); lAcc=0; lN=0; }
    if(measuring){
      const a=cosim(plastTerm(r,M,N), gradFromTrace(r,W,M,N,y).map(q=>q.map(v=>-v)), N);
      if(a!==null){ aS+=a; aN++; }
      let b=0,e=0;
      for(let i=0;i<N;i++){ if(r.cnt[i]===0) continue;
        if(r.last[i]===r.first[i]) b++; else e++; }
      hb+=b/N; he+=e/N; mN++;
    }
    let nrm=0;
    for(let k=0;k<eN;k++){ const i=eI[k], j=eJ[k];
      const d=eta*(r.last[i]*r.first[j])-gam*W[i][j]; nrm+=d*d; }
    let scale=1;
    if(!isFinite(nrm)) scale=0;
    else if(clip>0 && nrm>clip*clip) scale=clip/Math.sqrt(nrm);
    for(let k=0;k<eN;k++){ const i=eI[k], j=eJ[k], Wi=W[i];
      Wi[j]+= scale*(eta*(r.last[i]*r.first[j]) - gam*Wi[j]);
      if(!isFinite(Wi[j])) Wi[j]=0;
      if(Wi[j]>WCLIP) Wi[j]=WCLIP; else if(Wi[j]<0) Wi[j]=0;   // THE one change: floor at 0
    }
  }
  return {W, curve, align:aN?aS/aN:null, hebb:mN?hb/mN:0, hetero:mN?he/mN:0};
}

export { trainLegacyProjected };
