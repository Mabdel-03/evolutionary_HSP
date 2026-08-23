import { RCEIL } from "./constants.js";

/* ── the transfer function ────────────────────────────────────────────────────
   φ is applied to HIDDEN neurons only — the four role neurons stay linear, and not for
   convenience: the output's sign is the prediction, the root injects dℓ/dŷ whose sign is
   the error signal, and the inputs are the data. So on a four-neuron circuit every choice
   below is the same circuit, and φ only starts to matter once evolution grows a hidden
   population. The rate ceiling still applies afterwards: saturation is physical.

   The default stays linear, which is the model every published number on these pages was
   measured under. A page that wants another one sets NONLIN itself. */
let NONLIN="linear";
const NONLINS={
  linear:{f:v=>v,                        d:_=>1,
          lab:"linear",  note:"a saturating linear unit — the model in the paper"},
  relu  :{f:v=>v>0?v:0,                  d:v=>v>0?1:0,
          lab:"ReLU",    note:"a hidden cell that is driven negative transmits nothing"},
  leaky :{f:v=>v>0?v:0.1*v,              d:v=>v>0?1:0.1,
          lab:"leaky",   note:"ReLU with a 0.1 slope below zero, so no cell is ever fully dark"},
  tanh  :{f:v=>RCEIL*Math.tanh(v/RCEIL), d:v=>{const t=Math.tanh(v/RCEIL);return 1-t*t;},
          lab:"tanh",    note:"the same ceiling, approached smoothly instead of by clipping"}
};

function getNONLIN(){ return NONLIN; }
function setNONLIN(v){ NONLIN = v; }

export { NONLIN, NONLINS, getNONLIN, setNONLIN };
