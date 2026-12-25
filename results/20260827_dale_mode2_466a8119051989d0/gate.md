# Gate dale-mode2 — 20260827_dale_mode2_466a8119051989d0

Verdict: **PASS**

- [PASS] structural Dale holds for every Dale champion: 11 arms clean
- [PASS] every Dale champion carries a logged type vector: all logged
- [PASS] free-sign champions really do contain mixed-sign columns: hsp_first_last 16/16, hsp_first_last_legacy_projected 12/16
- [PASS] the published free-sign cells reproduce (73.7% / 60.3%): 73.7% / 60.3%

## Sign-freedom decomposition (spec §59.6)

| | genome free | genome Dale | Dale cost |
|---|---|---|---|
| W signed (flips allowed) | 73.7% | 72.1% | -1.56pp |
| W >= 0 (no flips) | 60.3% | 62.1% | +1.79pp |
| **flip freedom** | +13.34pp | +9.99pp | |

- Interaction (flip freedom under Dale minus under free signs): **-3.35pp**
- **P1** predicted this to be positive: NOT supported.

Only the (genome Dale, W >= 0) cell is Dale's law. The (genome Dale, W signed)
cell has a column-uniform genome but a rule that inverts effective signs within the
lifetime, so its circuit is not Dale-compliant.

## Dale league table (paired vs the Dale pipeline baseline)

Read `Δ vs frozen` alongside `Δ`. The pipeline baseline runs at whatever config the
Mode I screen selected, and Mode I is a floor-effect regime whose choices need not be
good ones under co-evolution — that is this project's own published lesson. `frozen`
carries no learning-rate choice at all, so it is the one anchor no tuning decision can
move.

| arm | final acc | Δ | sig | 95% CI | CI>0 | Δ vs frozen | dens | exc | inh root | teacher | of which inh | inv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hsp_first_last | 73.7% | +14.56pp | 4.94 | [8.65, 19.92] | YES | +17.00pp*  | 30% | 49% | — | 94% | 27% | 0.00 |
| hsp_first_last__dale | 72.1% | +13.01pp | 4.48 | [7.46, 18.55] | YES | +15.45pp*  | 19% | 47% | 56% | 81% | 54% | 0.06 |
| oracle_gradient__dale | 70.0% | +10.86pp | 5.58 | [7.12, 14.50] | YES | +13.29pp*  | 31% | 49% | 69% | 63% | 70% | 1.06 |
| hsp_first_last_effective__dale | 64.6% | +5.47pp | 3.37 | [2.42, 8.63] | YES | +7.91pp*  | 23% | 42% | 75% | 69% | 91% | 0.19 |
| hsp_error_gated_effective__dale | 64.4% | +5.25pp | 2.90 | [1.81, 8.64] | YES | +7.69pp*  | 26% | 43% | 88% | 75% | 100% | 0.19 |
| hsp_first_last_legacy_projected__dale | 62.1% | +3.02pp | 2.22 | [0.48, 5.69] | YES | +5.45pp*  | 17% | 47% | 38% | 69% | 18% | 0.00 |
| hsp_first_last_legacy_projected | 60.3% | +1.23pp | 1.10 | [-0.94, 3.35] | no | +3.66pp*  | 18% | 50% | — | 38% | 67% | 0.25 |
| hsp_first_last_projected__dale | 59.1% | baseline | — | — | — | +2.44pp*  | 12% | 45% | 38% | 13% | 50% | 0.06 |
| hsp_error_gated__dale | 58.1% | -1.03pp | -0.94 | [-3.05, 1.11] | no | +1.41pp  | 19% | 39% | 69% | 44% | 86% | 0.25 |
| hsp_dale_typed__dale | 57.8% | -1.27pp | -1.11 | [-3.38, 0.91] | no | +1.17pp  | 14% | 57% | 44% | 6% | 100% | 0.13 |
| inhibitory_homeostatic__dale | 57.7% | -1.44pp | -1.42 | [-3.29, 0.52] | no | +0.99pp  | 17% | 52% | 44% | 25% | 75% | 0.31 |
| hsp_late_only__dale | 56.7% | -2.43pp | -1.73 | [-5.26, 0.15] | no | +0.01pp  | 12% | 39% | 69% | 25% | 100% | 0.19 |
| frozen__dale | 56.7% | -2.44pp | -2.26 | [-4.52, -0.45] | no | floor  | 17% | 46% | 56% | 19% | 67% | 0.19 |

A `*` on the frozen delta marks a bootstrap CI clear of zero.

`exc` is the excitatory share of a champion's live synapses. `inh root` is the share of
champions whose ROOT NEURON evolved inhibitory, which under Dale commits its entire
fan-out. `teacher` is the share of champions that evolved the instructive synapse
OUT<-ROOT at all, and `of which inh` how many of those made it inhibitory: together they
say whether a rule lets evolution build a teaching circuit under Dale. `inv` is the mean
count of disynaptic sign inverters input -> latent -> OUT (§59.7 P4).
