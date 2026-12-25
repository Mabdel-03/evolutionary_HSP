# Gate dale-mode2 — 20260827_dale_ei80_4bb35a438e9becae

Verdict: **PASS**

- [PASS] structural Dale holds for every Dale champion: 10 arms clean
- [PASS] every Dale champion carries a logged type vector: all logged
- [INFO] no free-sign reference arm in this run: provenance check skipped

## Sign-freedom decomposition (spec §59.6)

| | genome free | genome Dale | Dale cost |
|---|---|---|---|
| W signed (flips allowed) | — | 72.1% | NaNpp |
| W >= 0 (no flips) | — | 62.1% | NaNpp |
| **flip freedom** | NaNpp | +9.99pp | |

## Dale league table (paired vs the Dale pipeline baseline)

Read `Δ vs frozen` alongside `Δ`. The pipeline baseline runs at whatever config the
Mode I screen selected, and Mode I is a floor-effect regime whose choices need not be
good ones under co-evolution — that is this project's own published lesson. `frozen`
carries no learning-rate choice at all, so it is the one anchor no tuning decision can
move.

| arm | final acc | Δ | sig | 95% CI | CI>0 | Δ vs frozen | dens | exc | inh root | teacher | of which inh | inv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hsp_first_last__dale_e80 | 75.1% | +13.00pp | 4.83 | [7.78, 17.92] | YES | +18.45pp*  | 22% | 49% | 56% | 94% | 53% | 0.00 |
| hsp_first_last__dale | 72.1% | +9.99pp | 3.44 | [4.46, 15.56] | YES | +15.45pp*  | 19% | 47% | 56% | 81% | 54% | 0.06 |
| hsp_first_last_effective__dale | 64.6% | +2.45pp | 1.27 | [-0.87, 6.55] | no | +7.91pp*  | 23% | 42% | 75% | 69% | 91% | 0.19 |
| hsp_first_last_effective__dale_e80 | 62.9% | +0.74pp | 0.39 | [-2.76, 4.57] | no | +6.19pp*  | 20% | 47% | 94% | 75% | 100% | 0.25 |
| hsp_first_last_legacy_projected__dale | 62.1% | +0.00pp | 0.00 | [0.00, 0.00] | no | +5.45pp*  | 17% | 47% | 38% | 69% | 18% | 0.00 |
| hsp_first_last_projected__dale | 62.1% | baseline | — | — | — | +5.45pp*  | 17% | 47% | 38% | 69% | 18% | 0.00 |
| hsp_first_last_legacy_projected__dale_e80 | 61.5% | -0.59pp | -0.37 | [-3.55, 2.49] | no | +4.87pp*  | 19% | 47% | 56% | 19% | 100% | 0.38 |
| hsp_first_last_projected__dale_e80 | 61.5% | -0.59pp | -0.37 | [-3.55, 2.49] | no | +4.87pp*  | 19% | 47% | 56% | 19% | 100% | 0.38 |
| frozen__dale_e80 | 57.5% | -4.61pp | -2.48 | [-8.23, -1.10] | no | +0.84pp  | 14% | 50% | 19% | 13% | 50% | 0.06 |
| frozen__dale | 56.7% | -5.45pp | -4.14 | [-8.10, -2.98] | no | floor  | 17% | 46% | 56% | 19% | 67% | 0.19 |

A `*` on the frozen delta marks a bootstrap CI clear of zero.

`exc` is the excitatory share of a champion's live synapses. `inh root` is the share of
champions whose ROOT NEURON evolved inhibitory, which under Dale commits its entire
fan-out. `teacher` is the share of champions that evolved the instructive synapse
OUT<-ROOT at all, and `of which inh` how many of those made it inhibitory: together they
say whether a rule lets evolution build a teaching circuit under Dale. `inv` is the mean
count of disynaptic sign inverters input -> latent -> OUT (§59.7 P4).
