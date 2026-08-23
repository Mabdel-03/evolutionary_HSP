# Gate stage0 — 20260823_stage0_sanity_92ad96ead25ea68b

Verdict: **PASS**

- [PASS] oracle beats frozen (direct paired, sig >= 3, CI > 0): md=+4.93pp sig=3.32 CI[2.33, 8.09]pp n=60
- [PASS] random_norm_matched <= projected baseline (sig(md>0) < 2): md=+0.17pp sig=0.11 CI[-3.16, 3.19]pp n=60
- [PASS] root-injection success > 50% of samples (else promote reserved-injection control): rate=77.3%
- [INFO] projection effect (legacy_projected vs legacy): md=+1.67pp sig=1.05 CI[-1.22, 5.03]pp n=60
- [INFO] pipeline+streams effect (pipeline_projected vs legacy): md=+1.67pp sig=1.05 CI[-1.22, 5.03]pp n=60
- [INFO] reserved-injection vs projected: md=-0.07pp sig=-0.29 CI[-0.56, 0.38]pp n=60
- [PASS] no diverged lifetimes: 0 diverged

## Arms

| arm | final acc | AULC | align | inj rate | clip rate |
|---|---|---|---|---|---|
| frozen | 43.1% | 42.8 | — | 76% | — |
| hebbian | 43.0% | 42.6 | -0.032 | 76% | — |
| hsp_first_last | 41.9% | 42.8 | -0.015 | — | — |
| hsp_first_last_legacy_projected | 43.6% | 43.0 | -0.014 | — | — |
| hsp_first_last_projected | 43.6% | 43.0 | -0.014 | 77% | 4% |
| hsp_first_last_reserved_injection | 43.5% | 43.1 | -0.015 | 94% | 4% |
| oracle_gradient | 48.0% | 45.2 | 1.000 | 76% | — |
| random_norm_matched | 43.8% | 43.3 | 0.003 | 75% | — |
