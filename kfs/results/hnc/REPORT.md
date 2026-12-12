# KFS: H-NC (additive vs non-compensatory aggregation) and friction trial

Question: does a weakest-link (minimum) aggregation of the sign-aligned NSV branches predict firm viability better than their average, and does FRi carry information beyond the traction branches?

Data: Kauffman Firm Survey public-use file (4,928 firms started in 2004, waves 2004–2011); the file is not redistributed here. Sample, outcome definitions and constructs are those of the v1.1 analysis, unchanged. CV: repeated stratified 5-fold x 20, seed 42; firm-level bootstrap, 2,000 draws, on out-of-fold predictions. Libraries: pandas 3.0.5, scikit-learn 1.9.1, statsmodels 0.15.0.

ΔAUC = mean paired fold difference [bootstrap 95% CI]. Positive = first model better.

## Reproduction gate (v1.1)

N 3666; full NSV model AUC 0.641; baseline B0 0.667; difference -0.026 [-0.036, -0.013]. Target 3,666; 0.641; 0.667; −0.026. Passed.

## Main result

| Model | CV AUC | Brier |
|---|---|---|
| M_add | 0.610 | 0.2248 |
| M_nc | 0.597 | 0.2267 |
| M_soft | 0.603 | 0.2260 |
| M_D | 0.587 | 0.2263 |
| B0 | 0.667 | 0.2144 |
| B0_add | 0.667 | 0.2145 |
| B0_nc | 0.667 | 0.2145 |
| M_free | 0.640 | 0.2201 |
| F_TR | 0.557 | 0.2306 |
| F_TR_FRi | 0.558 | 0.2304 |
| F_TR_FRi_ZRF | 0.641 | 0.2197 |

Models: M_add = mean of branches; M_nc = minimum; M_soft = soft minimum (τ 0.5); M_D = count of branches below −1; B0 = lagged profit share and revenue level; M_free = four branches plus pairwise products (exploratory); F_TR = TRi + TRe; F_TR_FRi adds FRi; F_TR_FRi_ZRF adds FRi and ZRF.

| Comparison | ΔAUC [95% CI] | ΔBrier [95% CI] |
|---|---|---|
| M_nc - M_add | -0.013 [-0.026, -0.002] | +0.0019 [+0.0003, +0.0035] |
| M_soft - M_add | -0.006 [-0.016, +0.003] | +0.0012 [-0.0001, +0.0025] |
| M_soft_t025 - M_add | -0.010 [-0.022, +0.001] | +0.0016 [+0.0002, +0.0031] |
| M_soft_t1 - M_add | -0.001 [-0.008, +0.005] | +0.0005 [-0.0005, +0.0014] |
| M_D - M_add | -0.023 [-0.062, -0.031] | +0.0015 [-0.0004, +0.0034] |
| M_D_thr05 - M_add | -0.022 [-0.044, -0.019] | +0.0023 [+0.0006, +0.0038] |
| M_D_thr15 - M_add | -0.051 [-0.094, -0.055] | +0.0040 [+0.0017, +0.0061] |
| B0_nc - B0 | -0.000 [-0.001, +0.003] | +0.0000 [-0.0004, +0.0004] |
| B0_add - B0 | +0.000 [-0.000, +0.003] | +0.0000 [-0.0003, +0.0003] |
| B0_nc - B0_add | -0.000 [-0.002, +0.001] | -0.0000 [-0.0003, +0.0003] |
| M_free - M_add | +0.030 [+0.016, +0.044] | -0.0047 [-0.0073, -0.0025] |
| F_TR_FRi - F_TR | +0.001 [-0.005, +0.009] | -0.0002 [-0.0008, +0.0003] |
| F_TR_FRi_ZRF - F_TR | +0.084 [+0.061, +0.105] | -0.0109 [-0.0140, -0.0078] |

Mechanism (σ_b tertiles from training folds): ΔAUC(nc − add) low tertile -0.004, high tertile -0.021; high − low -0.017 [-0.046, +0.004].
Branch giving the minimum (first repeat): {'TRi': 0.2681, 'TRe': 0.2411, 'FRi': 0.245, 'ZRF': 0.2458}.

For the count models (M_D) the fold-mean point estimate and the out-of-fold bootstrap interval can disagree because the count has many ties; both are worse than M_add in every variant.

## Pre-declared sensitivity analyses

| Analysis | N | nc − add | B0+nc − B0 | high − low (mechanism) | FRi over TR | FRi+ZRF over TR |
|---|---|---|---|---|---|---|
| main | 3666 | -0.013 [-0.026, -0.002] | -0.000 [-0.001, +0.003] | -0.017 [-0.046, +0.004] | +0.001 [-0.005, +0.009] | +0.084 [+0.061, +0.105] |
| survival_only | 3666 | -0.003 [-0.017, +0.007] | +0.002 [-0.001, +0.007] | -0.037 [-0.064, -0.015] | +0.000 [-0.004, +0.005] | +0.031 [+0.016, +0.050] |
| excl_ambiguous | 3548 | -0.013 [-0.027, -0.002] | -0.000 [-0.001, +0.002] | -0.020 [-0.050, +0.003] | +0.002 [-0.006, +0.010] | +0.086 [+0.064, +0.108] |
| weighted_long | 2548 | -0.024 [-0.045, -0.009] | -0.001 [-0.001, -0.000] | -0.023 [-0.065, +0.006] | -0.001 [-0.007, +0.007] | +0.093 [+0.065, +0.125] |
| no_ZRF | 3666 | -0.002 [-0.014, +0.010] | -0.000 [-0.000, +0.002] | +0.008 [-0.014, +0.028] | +0.001 [-0.005, +0.009] | — |
| no_FRi | 3666 | -0.011 [-0.024, -0.001] | +0.001 [-0.000, +0.005] | -0.033 [-0.058, -0.014] | — | — |

τ and D-threshold variants (τ 0.25 and 1.0; thresholds −0.5 and −1.5) are in the main comparison table.

## Criteria and verdict

| Criterion | Met |
|---|---|
| Primary: ΔAUC(nc − add) ≥ 0.010 | no |
| Primary: lower 95% CI bound > 0 | no |
| Primary: same sign, survival-only outcome | yes |
| Primary: same sign, excluding ambiguous firms | yes |
| Primary: Brier of nc not worse than add | no |
| Secondary (mechanism): high − low σ_b tertile, lower CI bound > 0 | no |
| Secondary (increment): B0 + nc over B0, lower CI bound > 0 | no |
| Practical equivalence: 95% CI of ΔAUC(nc − add) within ±0.010 | no |
| Friction trial: FRi over TRi+TRe, lower CI bound > 0 | no |
| Friction trial (secondary): FRi+ZRF over TRi+TRe, lower CI bound > 0 | yes |

**Verdict.** The primary H-NC criterion is not met: the minimum aggregation is worse than the average, with the same sign in every sensitivity analysis. Under the plan's decision rule the additive form stays, the result is recorded as negative, and τ, thresholds and branch sets are not re-tuned. The mechanism runs opposite to the prediction. Neither form adds to the lagged-profit baseline. FRi adds nothing beyond TRi + TRe; adding FRi and ZRF together helps only through ZRF, an early-loss index that the profit baseline already captures.

## Deviations from the plan

- The analysis plan was fixed on 2026-10-24 but not registered on OSF before the run.
- The friction-trial rule was fixed on 2026-12-10, before this run but after v1.1 had shown FRi null.
- Library versions differ from the October 2026 v1.1 run; the reproduction gate matched at the reported precision.
- Mechanism bootstrap uses each firm's modal tertile across repeats (implementation choice).
