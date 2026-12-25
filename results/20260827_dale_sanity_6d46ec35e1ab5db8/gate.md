# Gate dale0 — 20260827_dale_sanity_6d46ec35e1ab5db8

Verdict: **PASS**

- [PASS] at least one Dale arm and one free-sign arm present: 12 Dale, 6 free-sign
- [PASS] structural Dale: every Dale arm's genomes are column-uniform with types logged: 12 arms clean
- [PASS] plastic Dale: no pipeline arm under Dale leaves W < 0: all >= 0
- [PASS] free-sign arms actually contain mixed-sign columns: 6/6 arms have mixed columns
- [PASS] the exact-legacy arm under Dale still inverts effective signs: min W = -47.329309377472164
- [PASS] no diverged lifetimes: 0 diverged

## Dale cost per rule (paired, same masks and streams)

| rule | free-sign | Dale | Δ | sig | 95% CI | exc frac |
|---|---|---|---|---|---|---|
| frozen__dale | 52.9% | 56.0% | 3.09pp | 0.85 | [-4.03, 10.00] | 47% |
| hsp_error_gated__dale | 50.5% | 53.3% | — | — | — | 47% |
| hsp_first_last__dale | 49.2% | 52.6% | 3.47pp | 1.10 | [-2.71, 9.62] | 47% |
| hsp_first_last_legacy_projected__dale | 49.9% | 53.2% | — | — | — | 47% |
| hsp_first_last_projected__dale | 49.9% | 53.2% | 3.23pp | 1.03 | [-2.88, 9.44] | 47% |
| hsp_first_last_projected__dale_e80 | 49.9% | 48.8% | -1.15pp | -0.37 | [-7.15, 5.00] | 75% |
| hsp_first_last_projected__dale_maj | 49.9% | 48.5% | -1.46pp | -0.52 | [-6.98, 3.96] | 60% |
| oracle_gradient__dale | 54.7% | 57.2% | — | — | — | 47% |

## Arms

| arm | final acc | AULC | align | inj rate | clip rate |
|---|---|---|---|---|---|
| frozen__dale | 56.0% | 55.4 | — | 76% | — |
| frozen | 52.9% | 51.8 | — | 76% | — |
| hsp_dale_typed__dale | 53.2% | 53.9 | -0.018 | 74% | 4% |
| hsp_error_gated__dale | 53.3% | 53.6 | -0.012 | 72% | 0% |
| hsp_error_gated | 50.5% | 51.1 | -0.007 | 70% | 3% |
| hsp_error_gated_effective__dale | 55.0% | 54.9 | 0.017 | 75% | 1% |
| hsp_first_last__dale | 52.6% | 52.8 | -0.016 | — | — |
| hsp_first_last | 49.2% | 50.1 | -0.005 | — | — |
| hsp_first_last_effective__dale | 58.5% | 56.5 | 0.010 | 76% | 6% |
| hsp_first_last_legacy_projected__dale | 53.2% | 53.9 | -0.018 | — | — |
| hsp_first_last_legacy_projected | 49.9% | 50.7 | -0.007 | — | — |
| hsp_first_last_projected__dale | 53.2% | 53.9 | -0.018 | 74% | 4% |
| hsp_first_last_projected__dale_e80 | 48.8% | 50.2 | -0.011 | 71% | 12% |
| hsp_first_last_projected__dale_maj | 48.5% | 48.5 | -0.006 | 70% | 4% |
| hsp_first_last_projected | 49.9% | 50.7 | -0.007 | 74% | 6% |
| inhibitory_homeostatic__dale | 56.0% | 55.4 | -0.007 | 60% | 5% |
| oracle_gradient__dale | 57.2% | 56.1 | 1.000 | 74% | — |
| oracle_gradient | 54.7% | 53.2 | 1.000 | 75% | — |
