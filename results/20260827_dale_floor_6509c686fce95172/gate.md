# Gate dale-mode2 — 20260827_dale_floor_6509c686fce95172

Verdict: **PASS**

- [PASS] structural Dale holds for every Dale champion: 9 arms clean
- [PASS] every Dale champion carries a logged type vector: all logged
- [INFO] no free-sign reference arm in this run: provenance check skipped

## Sign-freedom decomposition (spec §59.6)

| | genome free | genome Dale | Dale cost |
|---|---|---|---|
| W signed (flips allowed) | — | — | — |
| W >= 0 (no flips) | — | — | — |
| **flip freedom** | NaNpp | — | |

## Dale league table (paired vs the Dale pipeline baseline)

Read `Δ vs frozen` alongside `Δ`. The pipeline baseline runs at whatever config the
Mode I screen selected, and Mode I is a floor-effect regime whose choices need not be
good ones under co-evolution — that is this project's own published lesson. `frozen`
carries no learning-rate choice at all, so it is the one anchor no tuning decision can
move.

| arm | final acc | Δ | sig | 95% CI | CI>0 | Δ vs frozen | dens | exc | inh root | teacher | of which inh | inv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hsp_first_last_effective__dale | 64.6% | +2.45pp | 1.27 | [-0.87, 6.55] | no | —  | 23% | 42% | 75% | 69% | 91% | 0.19 |
| hsp_first_last_projected__dale | 62.1% | baseline | — | — | — | —  | 17% | 47% | 38% | 69% | 18% | 0.00 |
| hsp_error_gated__dale | 61.3% | -0.79pp | -0.57 | [-3.59, 1.72] | no | —  | 19% | 55% | 56% | 56% | 67% | 0.06 |
| hsp_first_last_effective__dale_sf3 | 59.3% | -2.84pp | -1.79 | [-5.93, 0.15] | no | —  | 14% | 37% | 44% | 13% | 100% | 0.13 |
| hsp_first_last_effective__dale_sf2 | 59.0% | -3.11pp | -2.03 | [-6.25, -0.39] | no | —  | 16% | 57% | 56% | 31% | 80% | 0.13 |
| hsp_first_last_projected__dale_sf2 | 59.0% | -3.12pp | -1.78 | [-6.79, -0.18] | no | —  | 13% | 50% | 38% | 25% | 50% | 0.06 |
| hsp_first_last_projected__dale_sf3 | 58.1% | -4.06pp | -2.92 | [-6.85, -1.52] | no | —  | 14% | 61% | 63% | 13% | 50% | 0.19 |
| hsp_error_gated__dale_sf3 | 57.3% | -4.83pp | -1.91 | [-9.90, -0.11] | no | —  | 17% | 57% | 56% | 25% | 25% | 0.13 |
| hsp_error_gated__dale_sf2 | 56.2% | -5.94pp | -2.95 | [-10.10, -2.34] | no | —  | 16% | 46% | 63% | 19% | 67% | 0.25 |

A `*` on the frozen delta marks a bootstrap CI clear of zero.

`exc` is the excitatory share of a champion's live synapses. `inh root` is the share of
champions whose ROOT NEURON evolved inhibitory, which under Dale commits its entire
fan-out. `teacher` is the share of champions that evolved the instructive synapse
OUT<-ROOT at all, and `of which inh` how many of those made it inhibitory: together they
say whether a rule lets evolution build a teaching circuit under Dale. `inv` is the mean
count of disynaptic sign inverters input -> latent -> OUT (§59.7 P4).
