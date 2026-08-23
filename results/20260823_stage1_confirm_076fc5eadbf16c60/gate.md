# Gate stage1-rank — 20260823_stage1_confirm_076fc5eadbf16c60

| arm | Δacc vs baseline | sig | 95% CI | CI>0 |
|---|---|---|---|---|
| hsp_late_minus_early | 1.58pp | 1.01 | [-1.37, 4.65] | no |
| hsp_error_gated | 0.12pp | 0.12 | [-1.84, 1.98] | no |
| hsp_late_only | 0.00pp | 0.00 | [0.00, 0.00] | no |
| stdp_pair | -1.04pp | -1.00 | [-3.19, 0.87] | no |
| hebbian | -1.20pp | -1.07 | [-3.51, 0.90] | no |
| bcm | -1.28pp | -1.20 | [-3.52, 0.69] | no |
| oja | -1.32pp | -1.26 | [-3.47, 0.62] | no |
| eligibility_three_factor | -1.37pp | -1.22 | [-3.66, 0.75] | no |

- C7 hsp_late_only graduates regardless of rank (pre-registered: the 11-arm sweep requires it).

Top rules (FALLBACK: no CI-qualified winners — largest point estimates): hsp_late_minus_early, hsp_error_gated, hsp_late_only

## Amendment: the exact-zero C7 delta is real, and is itself a finding

`hsp_late_only` equals the C6-formula baseline bit-exactly on all 120 paired lifetimes.
Instrumentation shows why: at density 0.5 with ReLU, every neuron that fires once was
rectified to a zero transmission (first==0), so its one-event Hebbian credit is zero in
both rules; every neuron transmitting a nonzero first value is immediately re-driven and
fires twice. The one-firing Hebbian component that spec §12.1 asks about is a null set in
dense circuits — it can only matter in sparse topologies (e.g. Mode II evolved champions,
which reach density ≈ 0.39). The Mode II screen is therefore the discriminating test for
C6 vs C7.
