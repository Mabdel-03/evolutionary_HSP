import { IN1, IN2, OUT, RCEIL, ROOT } from "./constants.js";
import { dLdy } from "./loss.js";
import { NONLIN, NONLINS } from "./nonlin.js";

/* Scratch buffers for the untraced (hot) path. Reusing them is safe because every
   caller consumes the result before issuing the next call: fitness reads only yhat,
   and train reads first/last/cnt within the same loop iteration. The traced path
   allocates fresh arrays, so anything the UI keeps a handle on — the editor's trace,
   a champion record — is never aliased by a later run. */
let _scratch=null;
function scratchFor(N){
  if(!_scratch||_scratch.N!==N) _scratch={N,
    first:new Float64Array(N), last:new Float64Array(N), cnt:new Uint8Array(N),
    second:new Float64Array(N), firstTick:new Int32Array(N), secondTick:new Int32Array(N)};
  return _scratch;
}
let _bufN=-1, _bufA=null, _bufH=null, _bufG=null;
function bufsFor(N){
  if(_bufN!==N){ _bufN=N; _bufA=new Float64Array(N); _bufH=new Float64Array(N); _bufG=new Float64Array(N); }
}

/* One forward pass. wantTrace builds the per-tick record the visualisation and the
   gradient need; training and fitness skip it, which is most of the cost of a run.
   A neuron that never fired has cnt 0 and first/last left at 0, so products involving
   it vanish on their own and no null check is needed downstream. */
/* ── the edge list ────────────────────────────────────────────────────────────
   The forward pass used to walk all N² cells of the mask on every one of its 2N+2
   ticks, which is O(N³) per sample and fine at N=4 and hopeless at N=64. These
   circuits are sparse — a hundred synapses in a mask with four thousand cells — so
   walking only the live ones makes the tick O(E) instead of O(N²).

   The list is built in ROW-MAJOR order and accumulated into a[i] in that same order
   starting from zero, so every activation is summed in exactly the sequence the old
   double loop used and the result is bit-identical, not merely close. `bigcheck.js`
   holds it to that against a reference copy of the original.

   Built once per mask by the caller, because a mask does not change across the fifty
   samples of a training run and rebuilding it each time would cost the O(N²) back. */
function buildEdges(M,N){
  let n=0;
  for(let i=0;i<N;i++){ const Mi=M[i]; for(let j=0;j<N;j++) if(Mi[j]!==0) n++; }
  const eI=new Int32Array(n), eJ=new Int32Array(n), eM=new Float64Array(n);
  let k=0;
  for(let i=0;i<N;i++){ const Mi=M[i];
    for(let j=0;j<N;j++){ const m=Mi[j]; if(m!==0){ eI[k]=i; eJ[k]=j; eM[k]=m; k++; } } }
  return {n,eI,eJ,eM};
}
/* opts (optional, 9th arg) — engineering controls, absent on every legacy path:
 *   reservedRoot: true  — spec §29's clearly-labeled control targeting the root-exhaustion
 *     confound (§49): the error injection ALWAYS fires when the derivative is nonzero,
 *     even if the root's two ordinary firings are already spent. The event is recorded as
 *     the root's teaching event (first if the root never fired, else second/last —
 *     overwriting any prior second event, so spikeCount stays <= 2 and the
 *     second == (cnt==2 ? last : 0) invariant holds) and propagates normally next tick. */
function runCircuit(W,M,N,x1,x2,y,wantTrace,edges,opts){
  let first,last,cnt,second,firstTick,secondTick;
  if(wantTrace){ first=new Float64Array(N); last=new Float64Array(N); cnt=new Uint8Array(N);
                 second=new Float64Array(N); firstTick=new Int32Array(N).fill(-1);
                 secondTick=new Int32Array(N).fill(-1); }
  else { const s=scratchFor(N); first=s.first; last=s.last; cnt=s.cnt;
         second=s.second; firstTick=s.firstTick; secondTick=s.secondTick;
         first.fill(0); last.fill(0); cnt.fill(0);
         second.fill(0); firstTick.fill(-1); secondTick.fill(-1); }
  bufsFor(N);
  let h=_bufH, hn=_bufG, a=_bufA;
  h.fill(0);
  const maxT=2*N+2;
  const trace=wantTrace?[]:null;
  h[IN1]=x1; h[IN2]=x2; cnt[IN1]=1; cnt[IN2]=1;
  first[IN1]=last[IN1]=x1; first[IN2]=last[IN2]=x2;
  firstTick[IN1]=0; firstTick[IN2]=0;              // loading the data IS their first firing
  if(wantTrace) trace.push({t:0,h:h.slice(),fired:[IN1,IN2],sat:new Uint8Array(N)});
  let yhat=null, errT=-1, errTick=-1, outTick=-1;
  let rootAtt=false, rootInj=false, rootVal=0, rootTick=-1;
  const E=edges||buildEdges(M,N);
  const eI=E.eI, eJ=E.eJ, eM=E.eM, eN=E.n;
  for(let t=1;t<=maxT;t++){
    a.fill(0);
    for(let k=0;k<eN;k++){ const i=eI[k], j=eJ[k]; a[i]+=eM[k]*W[i][j]*h[j]; }
    hn.fill(0);
    const fired=wantTrace?[]:null;
    const sat=wantTrace?new Uint8Array(N):null;
    /* φ′ at each neuron this tick. Zero for one that did not fire and for one pinned at
       the ceiling, which is what the backward sweep needs in both cases anyway. */
    const slope=wantTrace?new Float64Array(N):null;
    const NL=NONLINS[NONLIN]||NONLINS.linear;
    const lin=NONLIN==="linear";
    let outF=false, nFired=0;
    for(let i=0;i<N;i++){
      let v=a[i];
      if(i===ROOT && t===errT){                    // root injects dℓ/dŷ
        v=dLdy(yhat,y);
        /* rootInjected replicates the two downstream gates exactly: a zero/non-finite
           derivative does not fire (next line), and a root whose two firings are spent
           is skipped (line after). rootVal records the raw dℓ/dŷ, pre-ceiling. */
        rootAtt=true; rootVal=v;
        if(opts&&opts.reservedRoot){
          if(v!==0 && isFinite(v)){
            rootInj=true; rootTick=t;
            let sl=1;
            if(v>RCEIL){ v=RCEIL; sl=0; if(wantTrace) sat[i]=1; }
            else if(v<-RCEIL){ v=-RCEIL; sl=0; if(wantTrace) sat[i]=1; }
            if(wantTrace) slope[i]=sl;
            hn[i]=v; nFired++; if(wantTrace) fired.push(i);
            if(cnt[i]===0){ first[i]=v; firstTick[i]=t; cnt[i]=1; }
            else { second[i]=v; secondTick[i]=t; if(cnt[i]<2) cnt[i]=2; }
            last[i]=v;
          }
          continue;                                // reserved event handled entirely here
        }
        if(v!==0 && isFinite(v) && cnt[ROOT]<2){ rootInj=true; rootTick=t; }
      }
      if(v===0||!isFinite(v)) continue;
      if(cnt[i]>=2) continue;                      // fires at most twice
      /* the two gates above read the neuron's INPUT: a hidden cell that φ rectifies to
         silence has still been driven, and has still spent one of its two firings. What φ
         changes is what it transmits — and therefore what the two-signal rule sees, since
         first/last record the transmitted value. */
      let sl=1;
      if(!lin && i>OUT){ sl=NL.d(v); v=NL.f(v); }
      if(v>RCEIL){ v=RCEIL; sl=0; if(wantTrace) sat[i]=1; }
      else if(v<-RCEIL){ v=-RCEIL; sl=0; if(wantTrace) sat[i]=1; }
      if(wantTrace) slope[i]=sl;
      hn[i]=v; nFired++; if(wantTrace) fired.push(i); if(i===OUT) outF=true;
      if(cnt[i]===0){ first[i]=v; firstTick[i]=t; }
      else if(cnt[i]===1){ second[i]=v; secondTick[i]=t; }
      cnt[i]++; last[i]=v;
    }
    if(yhat===null && outF){ yhat=hn[OUT]; errT=t+1; errTick=t+1; outTick=t; }
    if(nFired===0 && t>errT) break;
    if(wantTrace) trace.push({t,h:hn.slice(),fired,sat,slope});
    const tmp=h; h=hn; hn=tmp;                     // double-buffer, no per-tick allocation
  }
  const outputFired = yhat!==null;                 // before the ŷ=0 overwrite below
  if(yhat===null) yhat=0;
  return {yhat,first,last,cnt,trace,errTick,outTick,
          second,firstTick,secondTick,
          outputFired, outputValue:yhat, outputTick:outTick,
          rootInjectionAttempted:rootAtt, rootInjected:rootInj,
          rootInjectionValue:rootVal, rootInjectionTick:rootTick};
}

export { scratchFor, buildEdges, runCircuit };
