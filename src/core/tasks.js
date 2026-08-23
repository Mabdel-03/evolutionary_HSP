import { mkGauss, mkRng } from "./prng.js";

/* ── the task family ──────────────────────────────────────────────────────
   A task is a binary classification: which side of a line through the origin does
   this point fall on. The circuit is linear in its inputs, so lines through the
   origin are exactly what it can represent — every task in the family is solvable,
   and none is solvable without actually finding the right weights. Each task is a
   different angle, so a circuit is never selected for having learned one problem,
   only for being able to learn any of them.                                      */
/* ── the task family ──────────────────────────────────────────────────────
   Three families, in order of how well a line through the origin can do on them:

     half    which side of a line through the origin. The only family a LINEAR circuit can
             represent, and the one every published number on these pages was measured on,
             so it stays the default. The other three are nonlinear.
     wedge   +1 inside a cone of half-width TASK_WEDGE. Two boundary rays, so no straight
             line separates it — but the best line still scores far above chance, and the
             distance from there to what direction alone can do is exactly what the
             rectification is worth. Ordered first because that partial credit is what
             gives the search a slope to climb.
     nwedge  the same cone with a fixed fraction of labels flipped. The ceiling drops by
             the noise, and the reason it earns a slot is specific: the instructive synapse
             decays as −W(η·e² + γ), so an error that never reaches zero keeps spending it.
     xor     four alternating quadrants — the symmetric limit of the wedge. Every half-plane
             scores EXACTLY chance here, so a population of mostly-linear circuits is
             uniformly worthless and selection has nothing to grip. Kept as the wall at the
             end of the ladder: the architecture can express it (four rectified cells wired
             by hand do it exactly) and the search still does not find it.

   All three are rules on DIRECTION alone, and that is forced rather than chosen: every
   transfer function here is positively homogeneous below the rate ceiling, so ŷ(c·x) has
   the sign of ŷ(x) and the circuit cannot see how far out a point is. Measured over 2,400
   trained-circuit probes under all four choices, not one prediction changed when its input
   was scaled by four.

   The noise is a deterministic hash of the point rather than a fresh coin flip, so a task is
   a fixed function of its input: reproducible, and no caller needs a random source to ask for
   a label. A line through the origin cannot exploit the pattern, so the ceiling is unaffected. */
let TASK_KIND="half", TASK_NOISE=0.15, TASK_WEDGE=Math.PI/3;   // 60°, a 120° cone
/* The teacher network: hidden widths, how many boundary crossings a draw must have before it
   is accepted, and how many draws to try before giving up and taking the last one. */
/* Four hidden layers, six wide, best of 24 candidates by crossing count. Depth is what makes
   a ReLU net fold its input and cross often; width barely moves it. Measured over 300 single
   draws: 8x8 crosses >=6 times in 4% of them and 6x6x6x6 in 7%, and best-of-24 lands at 5.2
   against 6.4 crossings — for 126 weights against 88. Going wider costs more per label than
   it buys: 8x8x8x8 reaches 6.8 crossings for 216 weights and nearly double the draw time. */
let TASK_TEACHER=[6,6,6,6], TASK_TEACHER_BEST=24;
/* How finely the SELECTION test counts crossings. Boundaries here are tens of degrees apart,
   so 96 points resolves them; the difficulty finally reported is measured at full resolution
   by taskCrossings. */
let TASK_TEACHER_PROBE=96;
/* how far from an even split a candidate may be and still count as climbable */
let TASK_TEACHER_SKEW=0.10;
function _taskHash(x,y){
  let h = (Math.imul(Math.round(x*4096)|0, 2654435761) ^ Math.imul(Math.round(y*4096)|0, 1597334677))>>>0;
  h ^= h>>>15; h = Math.imul(h,2246822519); h ^= h>>>13; h = Math.imul(h,3266489917); h ^= h>>>16;
  return (h>>>0)/4294967296;
}
/* One forward pass of the teacher: ReLU on the hidden layers, linear at the output, and the
   output's SIGN is the label. Kept separate from labelOf because mkTask needs it too, to
   count crossings while it is still deciding whether to accept the draw. */
let _tbufA=null, _tbufB=null;
function teacherOut(L,x1,x2){
  /* Every training sample calls this, so the buffers are reused rather than reallocated per
     layer per call: allocation was most of the cost, not the arithmetic. */
  let wide=2; for(const Wl of L) wide=Math.max(wide,Wl.length);
  if(!_tbufA||_tbufA.length<wide){ _tbufA=new Float64Array(wide); _tbufB=new Float64Array(wide); }
  let a=_tbufA, b=_tbufB, n=2;
  a[0]=x1; a[1]=x2;
  for(let l=0;l<L.length;l++){
    const Wl=L[l], last=(l+1===L.length), rows=Wl.length;
    for(let i=0;i<rows;i++){
      const row=Wl[i]; let z=0;
      for(let j=0;j<n;j++) z+=row[j]*a[j];
      b[i]= last ? z : (z>0?z:0);
    }
    const t=a; a=b; b=t; n=rows;
  }
  return a[0];
}
/* How many times the label flips as the direction goes once around the circle.

   For this architecture that is the difficulty, not a curiosity: every transfer here is
   positively homogeneous, so the student's decision boundary is a union of rays and it needs
   roughly one rectified hidden cell per crossing to place them. Two crossings is a half-plane,
   four is the wedge, and a selected teacher can ask for a dozen. */
function taskScan(task,n){
  n=n||2048;
  let prev=labelOf(task,1,0), flips=0, pos=prev>0?1:0;
  for(let i=1;i<=n;i++){
    const a=2*Math.PI*i/n, y=labelOf(task,Math.cos(a),Math.sin(a));
    if(y!==prev) flips++;
    if(y>0) pos++;
    prev=y;
  }
  /* the input is isotropic, so the share of DIRECTIONS labelled +1 is the class balance */
  return {flips, share:pos/(n+1)};
}
function taskCrossings(task,n){ return taskScan(task,n).flips; }
function mkTask(r,kind){
  const k = kind || TASK_KIND;
  const th=2*Math.PI*r();
  const t={th,w1:Math.cos(th),w2:Math.sin(th),kind:k};
  /* the default family consumes exactly one draw, as it always has, so every number
     measured before this existed still reproduces */
  if(k==="nwedge") t.p=TASK_NOISE;
  if(k==="wedge"||k==="nwedge") t.w=TASK_WEDGE;
  if(k==="teacher"){
    /* Gaussian weights off the task's own stream, so a task is still nothing but its seed. */
    const gg=mkGauss(r), widths=[2,...TASK_TEACHER,1];
    const draw=()=>{
      const L=[];
      for(let l=0;l+1<widths.length;l++){
        const rows=widths[l+1], cols=widths[l], Wl=[];
        for(let i=0;i<rows;i++){
          const row=[], sc=Math.sqrt(2/cols);      // He scaling, or depth kills the signal
          for(let j=0;j<cols;j++) row.push(sc*gg());
          Wl.push(row);
        }
        /* the readout gets its common mode stripped — see the note at the top of this file */
        if(l+2===widths.length)
          for(const row of Wl){ let m=0; for(const v of row) m+=v; m/=row.length;
                                for(let j=0;j<row.length;j++) row[j]-=m; }
        L.push(Wl);
      }
      return L;
    };
    /* Best of N candidates: the most crossings among the reasonably balanced ones.

       Not "reject until at least K" — that had a failure tail, with 4 draws in 20 exhausting
       their attempts and falling back to whatever came last. And not crossings alone, which
       selected lopsided boundaries so hard that no straight line beat answering the majority,
       leaving the search nothing to climb. Both requirements, or neither is worth having. */
    t.L=draw();
    if(TASK_TEACHER_BEST>1){
      let bestL=t.L, bestC=-1, evenL=t.L, evenD=1;
      for(let a=0;a<TASK_TEACHER_BEST;a++){
        if(a) t.L=draw();
        const sc=taskScan(t,TASK_TEACHER_PROBE), d=Math.abs(sc.share-0.5);
        if(d<evenD){ evenD=d; evenL=t.L; }              // fallback: the most balanced draw
        if(d<=TASK_TEACHER_SKEW && sc.flips>bestC){ bestC=sc.flips; bestL=t.L; }
      }
      t.L = bestC>=0 ? bestL : evenL;
    }
  }
  return t;
}
const labelOf=(task,x1,x2)=>{
  /* A task literal built by hand carries no kind, and has always meant the half-plane
     family — several callers rely on that, so it stays the default. What is NOT allowed is
     a name nobody recognises: that used to fall through to whichever branch happened to be
     last, quietly running a different task under the right label. */
  const k=task.kind||"half";
  if(k==="half") return (task.w1*x1+task.w2*x2)>=0 ? 1 : -1;
  /* the nonlinear families all live in the task's own rotated frame */
  const u = task.w1*x1 + task.w2*x2;
  const v = -task.w2*x1 + task.w1*x2;
  if(k==="wedge"||k==="nwedge"){
    const y = Math.abs(Math.atan2(v,u))<=task.w ? 1 : -1;
    return (k==="nwedge" && _taskHash(x1,x2)<task.p) ? -y : y;
  }
  if(k==="xor") return (u>=0)===(v>=0) ? 1 : -1;   // four alternating quadrants
  /* the teacher's first layer already carries an arbitrary orientation, so it reads the raw
     input rather than the rotated frame */
  if(k==="teacher") return teacherOut(task.L,x1,x2)>=0 ? 1 : -1;
  /* An unknown name used to fall through to whichever branch was last, which means a typo
     in a family name would have quietly run a DIFFERENT task under the right label. */
  throw new Error("unknown task family: "+k);
};
/* Two ceilings, because the circuit's reach now depends on its transfer function.

     "line"   the best half-plane through the origin — all a LINEAR circuit can express,
              however many neurons it grows.
     "angle"  the best possible function of DIRECTION — what a rectified circuit could reach
              with unlimited hidden cells, since every homogeneous φ makes the answer depend
              on direction alone. Computed by binning the angle and taking the majority label
              in each bin, which is the Bayes rule inside that class.

   The gap between them is what the nonlinearity is worth on this task, and on the xor family
   it is the whole task: no half-plane beats chance there. Reported beside the run so "68%"
   can be read against what is actually on the table. */
/* The share of the larger class. A cone is not a balanced problem — at a 60° half-width
   two points in three are outside it — so "chance" is not 50% for a predictor allowed to
   answer the same thing every time, and a page that only drew 50% would flatter every run
   by seventeen points. The circuit itself cannot answer constantly (its output is the sign
   of a homogeneous function, never a constant), but the reader has no way to know that
   without being shown the number. */
function taskMajority(task,n,seed){
  const g=mkGauss(mkRng(seed||24680));
  let pos=0;
  for(let i=0;i<n;i++) if(labelOf(task,g(),g())>0) pos++;
  return Math.max(pos,n-pos)/n;
}
function taskCeiling(task,n,seed,mode){
  /* Both modes CHOOSE something — an orientation out of 720, or a label per bin — and then
     score it. Scoring the choice on the sample it was chosen from is optimistic, and it is
     worst exactly where the claim matters most: on a family no line can do anything with,
     the best of 720 orientations still beats 50% on any finite sample. So the choice is
     made on the first half and scored on the second. */
  const g=mkGauss(mkRng(seed||13579));
  const xs=new Float64Array(n), ys=new Float64Array(n); const lab=new Int8Array(n);
  for(let i=0;i<n;i++){ const a=g(), b=g(); xs[i]=a; ys[i]=b; lab[i]=labelOf(task,a,b); }
  const h=n>>1;                                  // [0,h) fits, [h,n) scores
  if(mode==="angle"){
    /* The bin count has to follow the sample, not be a constant: 512 bins over the 1,250
       fitting points a quick on-page estimate can afford leaves most of them empty, and an
       empty bin scores half. That alone read 95.8% on a family whose true ceiling is 99.9%.
       Roughly 25 points per bin keeps the majority vote meaningful; the families here have
       at most four boundaries, so even 32 bins resolves them. */
    const B=Math.max(32,Math.min(512,Math.floor(h/25)));
    const pos=new Int32Array(B), tot=new Int32Array(B);
    const binOf=i=>{ let a=Math.atan2(ys[i],xs[i]); if(a<0) a+=2*Math.PI;
                     return Math.min(B-1,(a/(2*Math.PI)*B)|0); };
    for(let i=0;i<h;i++){ const b=binOf(i); tot[b]++; if(lab[i]>0) pos[b]++; }
    let hit=0;
    for(let i=h;i<n;i++){
      const b=binOf(i);
      /* an empty bin has no rule to apply, so it is scored as a coin flip rather than
         silently credited to whichever label happens to be there */
      const say = tot[b]===0 ? 0 : (pos[b]*2>=tot[b] ? 1 : -1);
      hit += say===0 ? 0.5 : (say===lab[i] ? 1 : 0);
    }
    return hit/(n-h);
  }
  let bestT=0, bestHit=-1, bestFlip=false;
  for(let t=0;t<720;t++){
    const th=Math.PI*t/360, c=Math.cos(th), s2=Math.sin(th);
    let hit=0;
    for(let i=0;i<h;i++) if(((c*xs[i]+s2*ys[i])>=0?1:-1)===lab[i]) hit++;
    if(hit>bestHit){ bestHit=hit; bestT=t; bestFlip=false; }
    if(h-hit>bestHit){ bestHit=h-hit; bestT=t; bestFlip=true; }  // the opposite orientation
  }
  const th=Math.PI*bestT/360, c=Math.cos(th), s2=Math.sin(th);
  let hit=0;
  for(let i=h;i<n;i++){
    let p=(c*xs[i]+s2*ys[i])>=0?1:-1; if(bestFlip) p=-p;
    if(p===lab[i]) hit++;
  }
  return hit/(n-h);
}

function getTASK_KIND(){ return TASK_KIND; }
function setTASK_KIND(v){ TASK_KIND = v; }
function setTASK_NOISE(v){ TASK_NOISE = v; }
function setTASK_WEDGE(v){ TASK_WEDGE = v; }

export { TASK_KIND, TASK_NOISE, TASK_WEDGE, TASK_TEACHER, TASK_TEACHER_BEST, TASK_TEACHER_PROBE, TASK_TEACHER_SKEW, teacherOut, taskScan, taskCrossings, mkTask, labelOf, taskMajority, taskCeiling, getTASK_KIND, setTASK_KIND, setTASK_NOISE, setTASK_WEDGE };
