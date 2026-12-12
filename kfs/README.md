# Kauffman Firm Survey: NSV proxy tests

**Evidence class:** real external data. **Verdict:** negative.

Three analyses on the same sample and constructs:

| Analysis | Question | Result |
| --- | --- | --- |
| v1.1 (Oct 2026) | Do four archival NSV proxies predict which firms are viable at the end of the panel, and do they beat a lagged-profit baseline (B0)? | No. Full NSV model CV AUC 0.641 vs B0 0.667; difference −0.026 [−0.036, −0.013]. NSV added to B0: +0.002 [−0.001, +0.007]. The TRi × ZRF interaction reported in March 2026 does not survive the coding fixes (continuous term p = 0.72). |
| H-NC (Dec 2026) | Does a weakest-link (minimum) aggregation of the branches predict better than their average? | No. Minimum minus average: −0.013 [−0.026, −0.002], same sign in every sensitivity analysis; the predicted mechanism runs the other way. |
| Friction trial (Dec 2026) | Does FRi add information beyond TRi + TRe? | No. +0.001 [−0.005, +0.009]. FRi + ZRF together help only through ZRF, an early-loss index that B0 already captures. |

Intervals are firm-level bootstrap 95% CIs (2,000 draws) on repeated 5-fold × 20 cross-validation, seed 42.

## What this does and does not test

It tests one set of proxies built after the fact from survey items, against one outcome definition. It does not test GAA as a whole, and it does not test NSV as an observer's live accounting of episodes. Within that scope the result is clear: these proxies carry no information about viability beyond lagged profit.

## Data

Kauffman Firm Survey (KFS) public-use file, release `KFS8---PublicUse-101413---STATA.dta` (4,928 firms started in 2004, followed to 2011). The file is distributed by the Ewing Marion Kauffman Foundation under its own terms and is **not** included here. Obtain it from the Kauffman Foundation or ICPSR and place it anywhere on disk.

## Reproduce

```bash
pip install -r requirements.txt
python3 kfs_nsv_reproduce.py --data /path/to/KFS8---PublicUse-101413---STATA.dta --out out/v1.1
python3 run_hnc.py           --data /path/to/KFS8---PublicUse-101413---STATA.dta --out out/hnc
```

The first script takes about 11 minutes and the second about 15 on two CPU cores. `run_hnc.py` first re-runs the v1.1 corrected analysis as a gate and stops if it does not reproduce N = 3,666, AUC 0.641 and B0 0.667.

The published results in `results/` were produced by these scripts, unchanged, on 11 December 2026. A second run of the H-NC analysis gave byte-identical results.

## Files

| File | Content |
| --- | --- |
| `kfs_nsv_reproduce.py` | v1.1: the March 2026 specification (labelled `V`, internally "v2b") re-run verbatim, the corrected specification (`C`), sensitivity analyses, coefficients, interaction tests and a one-fix-at-a-time ablation |
| `kfs_hnc.py` | H-NC and friction-trial models, metrics, mechanism test and unit tests |
| `run_hnc.py` | Driver: reproduction gate, main analysis, pre-declared sensitivity analyses, criteria and report |
| `results/v1.1/` | `results.md` (report) and `results.json` |
| `results/hnc/` | `REPORT.md` (report with criteria and verdict), `hnc_results_main.json`, `hnc_results_sensitivity.json` |

## History

- **March 2026 (v1.0 and earlier):** reported CV AUC 0.595 for the full model and a TRi × ZRF effect (p = 0.011). Both depended on coding errors and on preparing features with the held-out rows; `kfs_nsv_reproduce.py` documents each error and its effect in the ablation table.
- **October 2026 (v1.1):** corrected coding, in-fold preparation, lagged-profit baseline, bootstrap CIs. Verdict negative.
- **December 2026:** H-NC and friction trial on the v1.1 sample. Verdict negative.

## Deviations from plan

- The H-NC analysis plan was fixed on 24 October 2026 but not registered on OSF before the run.
- The friction-trial rule was fixed on 10 December 2026, before the run but after v1.1 had shown FRi null.
- Library versions differ from the October 2026 run; the reproduction gate matched at the reported precision.
- `ZRF` is the historical name of the archival proxy. As implemented it is an early financial and operational stagnation index; it does not measure retention.
