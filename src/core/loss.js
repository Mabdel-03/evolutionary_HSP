const predOf=q=> q>0 ? 1 : -1;                  // a silent output (ŷ=0) predicts −1
/* Squared hinge: ℓ = ½·max(0, 1 − y·ŷ)². The root fires dℓ/dŷ, exactly as it fired ŷ−y
   before — inside the margin that IS ŷ−y, and outside it the error is zero.
   The margin matters more than it looks. The instructive synapse's own update works out
   to ΔW = −W(η·e² + γ), so it decays at a rate set by the error and is sustained only by
   the error going away. A plain squared loss on a ±1 target has an irreducible error
   (E[e²] ≈ 0.363 at the optimum), which burns the synapse out within a few dozen samples
   and freezes the circuit wherever it happened to be. With a margin the error really does
   reach zero once the task is solved, and the synapse survives to solve it. */
const lossf=(q,y)=> (y*q<1) ? 0.5*(q-y)*(q-y) : 0;
const dLdy =(q,y)=> (y*q<1) ? (q-y) : 0;

export { predOf, lossf, dLdy };
