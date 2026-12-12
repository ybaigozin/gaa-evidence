# KFS / NSV proxy test, v1.1

Data: `KFS8---PublicUse-101413---STATA.dta` (4928 firms). Seed 42; 5-fold CV x 20 repeats; 2000 firm-level bootstrap draws. Python 3.13.18, pandas 3.0.5, scikit-learn 1.9.1, statsmodels 0.15.0.

ZRF is the historical name of the archival proxy; as implemented it is an early financial/operational stagnation index and does not measure retention.

ΔAUC cells: mean paired fold difference [firm-level bootstrap 95% CI] (Nadeau-Bengio corrected p).

## 1. March reproduction (V, March's exact CV call)

| Model | March | Re-run |
|---|---|---|
| M1_TRi | 0.560 | 0.560 |
| M3_full | 0.595 | 0.595 |
| M4_no_TRi | 0.582 | 0.582 |
| M5_no_ZRF | 0.560 | 0.560 |

High-TRi cells: 0.393 vs 0.331, p = 0.011 (March: 0.393 vs 0.331, p = 0.011).

## 2. Main result

| Model | V (full prep) | C (full prep, v1.0) | C (in-fold, v1.1) |
|---|---|---|---|
| M1_TRi | 0.561 | 0.547 | 0.547 |
| M2_TRi_TRe | 0.564 | 0.557 | 0.557 |
| M3_full | 0.596 | 0.641 | 0.641 |
| M4_no_TRi | 0.581 | 0.637 | 0.638 |
| M5_no_ZRF | 0.563 | 0.558 | 0.558 |
| M6_ZRF | 0.580 | 0.638 | 0.638 |
| B0_lag_profit | 0.636 | 0.667 | 0.667 |
| B0_plus_NSV | 0.644 | 0.669 | 0.669 |

N: V 3232, C 3666. Viable rate: V 0.324, C 0.367.

| Comparison | V | C (in-fold) |
|---|---|---|
| M3_full - M1_TRi | +0.035 [+0.018, +0.055] (p 0.0034) | +0.094 [+0.074, +0.118] (p 7.3e-14) |
| M3_full - M5_no_ZRF | +0.034 [+0.017, +0.050] (p 0.0012) | +0.083 [+0.062, +0.104] (p 3.3e-13) |
| M3_full - M4_no_TRi | +0.015 [+0.004, +0.028] (p 0.019) | +0.003 [-0.001, +0.008] (p 0.12) |
| M3_full - B0_lag_profit | -0.040 [-0.061, -0.017] (p 0.00037) | -0.026 [-0.036, -0.013] (p 0.00012) |
| B0_plus_NSV - B0_lag_profit | +0.008 [+0.002, +0.017] (p 0.036) | +0.002 [-0.001, +0.007] (p 0.38) |

## 3. Sensitivity analyses (C, in-fold)

| Analysis | N | B0 | M3 full | B0+NSV | B0+NSV − B0 | M3 − B0 |
|---|---|---|---|---|---|---|
| Main | 3666 | 0.667 | 0.641 | 0.669 | +0.002 [-0.001, +0.007] (p 0.38) | -0.026 [-0.036, -0.013] (p 0.00012) |
| Exclude ambiguous operating firms (<2 P/L answers, w5-7) | 3548 | 0.671 | 0.644 | 0.672 | +0.002 [-0.001, +0.007] (p 0.36) | -0.027 [-0.039, -0.015] (p 5.9e-05) |
| Survey-weighted (wave-7 longitudinal weight) | 2548 | 0.675 | 0.643 | 0.675 | -0.000 [-0.004, +0.005] (p 0.94) | -0.032 [-0.049, -0.014] (p 0.00023) |
| Survival-only outcome | 3666 | 0.594 | 0.584 | 0.600 | +0.006 [+0.000, +0.016] (p 0.17) | -0.010 [-0.022, +0.006] (p 0.2) |

## 4. Coefficients (standardised logit, full model)

| Construct | V β (p) | C β (p) | C β, baseline weight | C β, longitudinal weight |
|---|---|---|---|---|
| TRi | +0.188 (1.9e-06) | +0.127 (0.00039) | +0.130 | +0.087 |
| TRe | +0.097 (0.013) | +0.040 (0.28) | +0.033 | +0.076 |
| FRi | -0.002 (0.95) | -0.031 (0.38) | -0.025 | +0.004 |
| ZRF | -0.264 (8.9e-12) | -0.498 (2.4e-39) | -0.502 | -0.518 |

## 5. The TRi x ZRF claim

| | V | C |
|---|---|---|
| March's test (ZRF effect within High-TRi), p | 0.011 | 1.7e-22 |
| ZRF gap within High-TRi (pp) | +6.2 | +22.4 |
| ZRF gap within Low-TRi (pp) | +11.1 | +19.8 |
| 2x2 interaction term (log-odds) | +0.285 | -0.057 |
| 2x2 interaction p | 0.063 | 0.69 |
| Continuous TRi x ZRF β (adjusted) | -0.005 | -0.013 |
| Continuous TRi x ZRF p | 0.9 | 0.72 |

## 6. Ablation: one fix at a time on V (full prep)

| Fix | N | M3 CV AUC | B0+NSV − B0 | TRi β | FRi β | ZRF β | TRi×ZRF p |
|---|---|---|---|---|---|---|---|
| none | 3232 | 0.596 | +0.008 | +0.188 | -0.002 | -0.264 | 0.9 |
| edu | 3232 | 0.593 | +0.006 | +0.171 | +0.001 | -0.263 | 0.49 |
| workexp | 3232 | 0.595 | +0.007 | +0.180 | -0.003 | -0.265 | 0.93 |
| emp | 3221 | 0.588 | +0.007 | +0.189 | -0.007 | -0.217 | 0.92 |
| z2 | 3232 | 0.636 | +0.010 | +0.174 | +0.020 | -0.462 | 0.68 |
| status10 | 3232 | 0.599 | +0.008 | +0.171 | +0.011 | -0.314 | 0.91 |
| frame | 3676 | 0.596 | +0.002 | +0.154 | -0.056 | -0.283 | 0.083 |
| all | 3666 | 0.641 | +0.002 | +0.127 | -0.031 | -0.498 | 0.72 |
