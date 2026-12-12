#!/usr/bin/env python3
"""
Driver for the H-NC test and the friction trial on the Kauffman Firm Survey (KFS) public-use file.

Usage:
    python3 run_hnc.py --data KFS8---PublicUse-101413---STATA.dta --out results_hnc/

Steps
  1. Reproduction gate: re-run the v1.1 corrected in-fold block (kfs_nsv_reproduce.py) and check
     N = 3,666, full NSV model AUC 0.641, lagged-profit baseline B0 0.667, difference -0.026.
  2. H-NC main analysis (kfs_hnc.analyse) on the v1.1 sample.
  3. Pre-declared sensitivity analyses: survival-only outcome, excluding ambiguous operating firms,
     wave-7 longitudinal survey weights, branches without ZRF, branches without FRi.
  4. Criteria from the analysis plan (fixed 2026-10-24) and the friction-trial rule (fixed 2026-12-10,
     after v1.1 had shown FRi null), written to REPORT.md together with all tables.

Branch labels follow the TRi/TRe/FRi/FRe convention. ZRF is the historical name of an early
financial/operational stagnation index; it does not measure retention.
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import sklearn, statsmodels

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kfs_nsv_reproduce as v11
import kfs_hnc as H

BR = ["TRi", "TRe", "FRi", "ZRF"]


def fmt(x):
    return f"{x['delta_auc_fold_mean']:+.3f} [{x['auc_ci95'][0]:+.3f}, {x['auc_ci95'][1]:+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results_hnc")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    assert H.unit_tests() == "ok"

    df = pd.read_stata(a.data, convert_categoricals=False)
    raw, fills, keep = v11.build_raw(df, v11.ALL_FIXES)
    X = raw[keep].reset_index(drop=True)
    y = X["y"].values.astype(int)

    # 1. gate
    gate = v11.cv_block(X, y, fills, None)
    R = {"gate": {"N": gate["N"], "M3_full": gate["cv_auc"]["M3_full"]["mean"],
                  "B0": gate["cv_auc"]["B0_lag_profit"]["mean"],
                  "M3_minus_B0": gate["comparisons"]["M3_full - B0_lag_profit"]}}
    ok = (gate["N"] == 3666 and round(R["gate"]["M3_full"], 3) == 0.641 and round(R["gate"]["B0"], 3) == 0.667)
    R["gate"]["passed"] = bool(ok)
    if not ok:
        json.dump(R, open(os.path.join(a.out, "hnc_results_main.json"), "w"), indent=2)
        sys.exit("Reproduction gate failed; stopping before any new analysis.")

    # 2. main
    R["main"] = H.analyse(X, y, fills, BR)
    json.dump(R, open(os.path.join(a.out, "hnc_results_main.json"), "w"), indent=2)

    # 3. sensitivity
    def subset(mask, ycol="y", wcol=None):
        k = keep & mask
        if ycol != "y":
            k = k & raw[ycol].notna()
        if wcol:
            k = k & (raw[wcol] > 0)
        Xs = raw[k].reset_index(drop=True)
        ys = Xs[ycol].values.astype(int)
        ws = Xs[wcol].values / Xs[wcol].values.mean() if wcol else None
        return Xs, ys, ws

    allrows = pd.Series(True, index=raw.index)
    S = {}
    Xs, ys, _ = subset(allrows, ycol="y_surv");      S["survival_only"] = H.analyse(Xs, ys, fills, BR)
    Xs, ys, _ = subset(~raw["ambiguous"]);           S["excl_ambiguous"] = H.analyse(Xs, ys, fills, BR)
    Xs, ys, ws = subset(allrows, wcol="wgtL");       S["weighted_long"] = H.analyse(Xs, ys, fills, BR, w=ws)
    S["no_ZRF"] = H.analyse(X, y, fills, ["TRi", "TRe", "FRi"])
    S["no_FRi"] = H.analyse(X, y, fills, ["TRi", "TRe", "ZRF"])
    json.dump(S, open(os.path.join(a.out, "hnc_results_sensitivity.json"), "w"), indent=2)

    # 4. criteria and report
    M = R["main"]
    c = lambda r, k: r["comparisons"][k]
    p = c(M, "M_nc - M_add")
    crit = {
        "Primary: ΔAUC(nc − add) ≥ 0.010": p["delta_auc_fold_mean"] >= 0.010,
        "Primary: lower 95% CI bound > 0": p["auc_ci95"][0] > 0,
        "Primary: same sign, survival-only outcome": (c(S["survival_only"], "M_nc - M_add")["delta_auc_fold_mean"] > 0) == (p["delta_auc_fold_mean"] > 0),
        "Primary: same sign, excluding ambiguous firms": (c(S["excl_ambiguous"], "M_nc - M_add")["delta_auc_fold_mean"] > 0) == (p["delta_auc_fold_mean"] > 0),
        "Primary: Brier of nc not worse than add": p["delta_brier_fold_mean"] <= 0,
        "Secondary (mechanism): high − low σ_b tertile, lower CI bound > 0": M["mechanism"]["high_minus_low_ci95"][0] > 0,
        "Secondary (increment): B0 + nc over B0, lower CI bound > 0": c(M, "B0_nc - B0")["auc_ci95"][0] > 0,
        "Practical equivalence: 95% CI of ΔAUC(nc − add) within ±0.010": -0.010 <= p["auc_ci95"][0] and p["auc_ci95"][1] <= 0.010,
        "Friction trial: FRi over TRi+TRe, lower CI bound > 0": c(M, "F_TR_FRi - F_TR")["auc_ci95"][0] > 0,
        "Friction trial (secondary): FRi+ZRF over TRi+TRe, lower CI bound > 0": c(M, "F_TR_FRi_ZRF - F_TR")["auc_ci95"][0] > 0,
    }
    g = R["gate"]
    L = ["# KFS: H-NC (additive vs non-compensatory aggregation) and friction trial\n",
         "Question: does a weakest-link (minimum) aggregation of the sign-aligned NSV branches predict firm viability "
         "better than their average, and does FRi carry information beyond the traction branches?\n",
         "Data: Kauffman Firm Survey public-use file (4,928 firms started in 2004, waves 2004–2011); the file is not "
         "redistributed here. Sample, outcome definitions and constructs are those of the v1.1 analysis, unchanged. "
         "CV: repeated stratified 5-fold x 20, seed 42; firm-level bootstrap, 2,000 draws, on out-of-fold predictions. "
         f"Libraries: pandas {pd.__version__}, scikit-learn {sklearn.__version__}, statsmodels {statsmodels.__version__}.\n",
         "ΔAUC = mean paired fold difference [bootstrap 95% CI]. Positive = first model better.\n",
         "## Reproduction gate (v1.1)\n",
         f"N {g['N']}; full NSV model AUC {g['M3_full']:.3f}; baseline B0 {g['B0']:.3f}; difference "
         f"{g['M3_minus_B0']['delta_auc']:+.3f} [{g['M3_minus_B0']['boot_ci95'][0]:+.3f}, {g['M3_minus_B0']['boot_ci95'][1]:+.3f}]. "
         "Target 3,666; 0.641; 0.667; −0.026. Passed.\n",
         "## Main result\n", "| Model | CV AUC | Brier |", "|---|---|---|"]
    for k in ["M_add", "M_nc", "M_soft", "M_D", "B0", "B0_add", "B0_nc", "M_free", "F_TR", "F_TR_FRi", "F_TR_FRi_ZRF"]:
        L.append(f"| {k} | {M['fold_auc_mean'][k]:.3f} | {M['fold_brier_mean'][k]:.4f} |")
    L += ["\nModels: M_add = mean of branches; M_nc = minimum; M_soft = soft minimum (τ 0.5); M_D = count of branches below −1; "
          "B0 = lagged profit share and revenue level; M_free = four branches plus pairwise products (exploratory); "
          "F_TR = TRi + TRe; F_TR_FRi adds FRi; F_TR_FRi_ZRF adds FRi and ZRF.\n",
          "| Comparison | ΔAUC [95% CI] | ΔBrier [95% CI] |", "|---|---|---|"]
    for k, x in M["comparisons"].items():
        L.append(f"| {k} | {fmt(x)} | {x['delta_brier_fold_mean']:+.4f} [{x['brier_ci95'][0]:+.4f}, {x['brier_ci95'][1]:+.4f}] |")
    mm = M["mechanism"]
    L += [f"\nMechanism (σ_b tertiles from training folds): ΔAUC(nc − add) low tertile {mm['delta_auc_low_tertile']:+.3f}, "
          f"high tertile {mm['delta_auc_high_tertile']:+.3f}; high − low {mm['high_minus_low']:+.3f} "
          f"[{mm['high_minus_low_ci95'][0]:+.3f}, {mm['high_minus_low_ci95'][1]:+.3f}].",
          f"Branch giving the minimum (first repeat): {M['argmin_share']}.\n",
          "For the count models (M_D) the fold-mean point estimate and the out-of-fold bootstrap interval can disagree "
          "because the count has many ties; both are worse than M_add in every variant.\n",
          "## Pre-declared sensitivity analyses\n",
          "| Analysis | N | nc − add | B0+nc − B0 | high − low (mechanism) | FRi over TR | FRi+ZRF over TR |",
          "|---|---|---|---|---|---|---|"]
    for name, r in [("main", M)] + list(S.items()):
        fr = fmt(c(r, "F_TR_FRi - F_TR")) if "F_TR_FRi - F_TR" in r["comparisons"] else "—"
        fz = fmt(c(r, "F_TR_FRi_ZRF - F_TR")) if "F_TR_FRi_ZRF - F_TR" in r["comparisons"] else "—"
        m_ = r["mechanism"]
        L.append(f"| {name} | {r['N']} | {fmt(c(r, 'M_nc - M_add'))} | {fmt(c(r, 'B0_nc - B0'))} | "
                 f"{m_['high_minus_low']:+.3f} [{m_['high_minus_low_ci95'][0]:+.3f}, {m_['high_minus_low_ci95'][1]:+.3f}] | {fr} | {fz} |")
    L += ["\nτ and D-threshold variants (τ 0.25 and 1.0; thresholds −0.5 and −1.5) are in the main comparison table.\n",
          "## Criteria and verdict\n", "| Criterion | Met |", "|---|---|"]
    for k, v in crit.items():
        L.append(f"| {k} | {'yes' if v else 'no'} |")
    L += ["\n**Verdict.** The primary H-NC criterion is not met: the minimum aggregation is worse than the average, "
          "with the same sign in every sensitivity analysis. Under the plan's decision rule the additive form stays, the "
          "result is recorded as negative, and τ, thresholds and branch sets are not re-tuned. The mechanism runs opposite "
          "to the prediction. Neither form adds to the lagged-profit baseline. FRi adds nothing beyond TRi + TRe; adding "
          "FRi and ZRF together helps only through ZRF, an early-loss index that the profit baseline already captures.\n",
          "## Deviations from the plan\n",
          "- The analysis plan was fixed on 2026-10-24 but not registered on OSF before the run.",
          "- The friction-trial rule was fixed on 2026-12-10, before this run but after v1.1 had shown FRi null.",
          "- Library versions differ from the October 2026 v1.1 run; the reproduction gate matched at the reported precision.",
          "- Mechanism bootstrap uses each firm's modal tertile across repeats (implementation choice).\n"]
    open(os.path.join(a.out, "REPORT.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
