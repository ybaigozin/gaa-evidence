#!/usr/bin/env python3
"""
KFS / NSV proxy test, v1.1 — reproducible re-run and audit of the March 2026 "v2b" specification.

Usage:
    python3 kfs_nsv_reproduce.py --data KFS8---PublicUse-101413---STATA.dta --out results/

Construct labels follow the TRi/TRe/FRi/FRe convention (FRe is not proxied in KFS).
"ZRF" is kept as the historical name of the archival proxy. As implemented here it is better
described as an early financial/operational stagnation index; it does not measure retention.

Specifications
  V      v2b exactly as run in March 2026 (same constructs, same coding bugs).
  C      all coding fixes below. Construct weights are NOT re-tuned.
Feature-preparation modes
  full   construct z-scores and fill values computed once on all 4,928 firms (as in March and v1.0).
  infold construct z-scores and fill values fitted on the training folds only (v1.1 default for C).

Coding fixes (labels used in the ablation table)
  edu       g9_education codes 8-10 (graduate levels) were unmapped and imputed to the median.
  workexp   g2_work_exp '40+' became NaN and then 0 years.
  emp       employee-count parsing: str.replace('', '0') garbled strings and turned blank
            (non-response) into 0 employees, which counted as "stagnation" in ZRF-Z4.
  z2        ZRF-Z2 ("expenses >= revenue") compared ranged bin codes; same bin counted as
            no margin (~52% of firm-waves that reported a profit). Fixed to f23 == 2 (loss).
  status10  final_status_code 10 (completed interview; phone mode per the KFS manual) was coded
            "not active", so those firms could never be viable. 10 and 30 are both operating.
  frame     cohort = firms not closed by wave 2; closed (460/463) in waves 3-7 -> 0; interviewed
            at wave 6/7 -> profit rule (>= 2 profitable waves of 5-7); alive but never
            re-interviewed -> excluded. (March dropped firms closed in waves 3-5 and coded
            wave-7 non-respondents as failures.) 460 always transitions to 463 and reports a
            closure year, so it is treated as closed.

v1.1 changes vs v1.0
  - construct preparation fitted inside CV folds (no held-out rows in z-scores or fill values)
  - pre-declared sensitivity: exclude operating firms with < 2 profit/loss answers in waves 5-7
  - survey-weighted CV using the wave-7 longitudinal weight (wgt_final_f7_long_7)
  - firm-level bootstrap 95% CIs on AUC differences (out-of-fold predictions averaged over repeats)

Recovered on 2026-12-10 verbatim from the 2026-10-20 session (HTML entities decoded only).
"""
import argparse, json, os, platform
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, t as tdist
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")

VERSION = "1.1"
SEED = 42
N_SPLITS, N_REPEATS = 5, 20
N_BOOT = 2000
CLOSED = {460.0, 463.0}
INTERVIEWED = {10.0, 30.0}
CONSTRUCTS = ["TRi", "TRe", "FRi", "ZRF"]
ALL_FIXES = ("edu", "workexp", "emp", "z2", "status10", "frame")
TRI_W = {"ti_ed": .55, "ti_ca": .25, "ti_wk": .20}
TRE_C = ["te_sls", "te_web", "te_emp", "te_sfn", "te_cdv"]
FRI_C = ["fi_dbt", "fi_exr", "fi_sol", "fi_pfl"]
COMPONENTS = list(TRI_W) + TRE_C + FRI_C
B0_COLS = ["B_profit_share", "B_rev_level"]

MODELS = {
    "M1_TRi":        ["TRi"],
    "M2_TRi_TRe":    ["TRi", "TRe"],
    "M3_full":       CONSTRUCTS,
    "M4_no_TRi":     ["TRe", "FRi", "ZRF"],
    "M5_no_ZRF":     ["TRi", "TRe", "FRi"],
    "M6_ZRF":        ["ZRF"],
    "B0_lag_profit": B0_COLS,
    "B0_plus_NSV":   B0_COLS + CONSTRUCTS,
}
COMPARISONS = [("M3_full", "M1_TRi"), ("M3_full", "M5_no_ZRF"), ("M3_full", "M4_no_TRi"),
               ("M3_full", "B0_lag_profit"), ("B0_plus_NSV", "B0_lag_profit")]


# ---------------------------------------------------------------- parsing helpers
def num_fixed(s):
    """Correct parser for KFS string-coded counts: '' -> NaN, '40+' -> 40."""
    return pd.to_numeric(s.astype(str).str.strip().str.replace("+", "", regex=False)
                         .replace({"": np.nan, "nan": np.nan}), errors="coerce")

def _emp_buggy(v):
    try:
        return float(str(v).replace("25+", "25").replace("", "0") or "0")   # March parser, verbatim
    except Exception:
        return np.nan


# ---------------------------------------------------------------- raw build (no fitted parameters)
def build_raw(df, fixes=()):
    """Row-level components, ZRF, baseline, outcomes and weights for all firms.
    Nothing here uses statistics computed across firms; those live in NSVFeatures."""
    fx = set(fixes)
    d = pd.DataFrame(index=df.index)
    S = {w: df[f"final_status_code_{w}"] for w in range(8)}

    # outcome
    lpc = sum((df[f"f23_profit_or_loss_{w}"] == 1).astype(int) for w in (5, 6, 7))
    n_pl = sum(df[f"f23_profit_or_loss_{w}"].isin([1.0, 2.0]).astype(int) for w in (5, 6, 7))
    ambiguous = pd.Series(False, index=df.index)
    if "frame" in fx:
        eligible = S[2].notna()
        for w in (0, 1, 2):
            eligible &= ~S[w].isin(CLOSED)
        closed_late = pd.concat([S[w].isin(CLOSED) for w in range(3, 8)], axis=1).any(axis=1)
        operating = (S[7].isin(INTERVIEWED) | S[6].isin(INTERVIEWED)) & ~closed_late
        y = pd.Series(np.nan, index=df.index)
        y[operating] = (lpc[operating] >= 2).astype(float)
        y[closed_late] = 0.0
        y[~eligible] = np.nan
        surv = pd.Series(np.nan, index=df.index)
        surv[operating] = 1.0
        surv[closed_late] = 0.0
        surv[~eligible] = np.nan
        ambiguous = operating & eligible & (n_pl < 2)
    else:
        last = S[7].where(S[7].notna(), S[6])
        active = INTERVIEWED if "status10" in fx else {30.0}
        la = pd.Series(np.where(last.isna(), np.nan, last.isin(active).astype(float)), index=df.index)
        y = pd.Series(np.where((lpc >= 2) & (la == 1), 1.0, np.where(la.isna(), np.nan, 0.0)), index=df.index)
        surv = la
    d["y"], d["y_surv"], d["ambiguous"] = y, surv, ambiguous

    # TRi components (capability proxy)
    edu = df["g9_education_owner_01_0"]
    d["ti_ed"] = edu / 10.0 if "edu" in fx else edu.map({1.: .1, 2.: .2, 3.: .4, 4.: .55, 5.: .65, 6.: .8, 7.: .95})
    d["ti_ca"] = df["d2_comp_advantage_0"].map({1.: 1, 0.: 0})
    if "workexp" in fx:
        wk = num_fixed(df["g2_work_exp_owner_01_0"])
    else:
        wk = pd.to_numeric(df["g2_work_exp_owner_01_0"].replace("", np.nan).replace("11+", 11), errors="coerce")
    d["ti_wk"] = wk.clip(0, 30) / 30.

    # TRe components (externalization proxy)
    d["te_sls"] = df["d6_have_sales_0"].map({1.: 1, 0.: 0})
    d["te_web"] = df["website_0"].map({1.: 1, 0.: 0})
    d["te_emp"] = pd.to_numeric(df["c5_num_employees_0"].replace("25+", 25).replace("", np.nan), errors="coerce").gt(0).astype(float)
    d["te_sfn"] = pd.to_numeric(df["e1_b_num_sales_0"].replace("5+", 5).replace("", np.nan), errors="coerce").gt(0).astype(float)
    d["te_cdv"] = ((df["d7_perc_sales_bus_0"].fillna(0) > 0).astype(int) + (df["d7_perc_sales_govt_0"].fillna(0) > 0).astype(int)
                   + (df["d7_perc_sales_indiv_0"].fillna(0) > 0).astype(int)) / 3.

    # FRi components (operating drag proxy)
    d["fi_dbt"] = pd.to_numeric(df["tot_debt_r_0"], errors="coerce")
    rev0 = pd.to_numeric(df["tot_revenue_r_0"], errors="coerce").replace(0, np.nan)
    d["fi_exr"] = (pd.to_numeric(df["tot_expenses_r_0"], errors="coerce") / rev0.clip(1, 9)).clip(0, 5)
    d["fi_sol"] = (df["c2_owners_0"] == 1).astype(float)
    d["fi_pfl"] = df["g1a_emp_owner_01_0"].map({0.: 1, 1.: 0})

    # ZRF: row-level mean of 0/1 (or share) parts over waves 0-2; no cross-firm statistics
    rev = {w: df[f"tot_revenue_r_{w}"] for w in (0, 1, 2)}
    exp_ = {w: df[f"tot_expenses_r_{w}"] for w in (0, 1, 2)}
    pl = {w: df[f"f23_profit_or_loss_{w}"] for w in (0, 1, 2)}
    hrs0 = df["total_hours_owner_01_r_0"]
    if "emp" in fx:
        e0, e2 = num_fixed(df["c5_num_employees_0"]), num_fixed(df["c5_num_employees_2"])
    else:
        e0, e2 = df["c5_num_employees_0"].map(_emp_buggy), df["c5_num_employees_2"].map(_emp_buggy)
    ssum = pd.Series(0.0, index=df.index); scnt = pd.Series(0.0, index=df.index)
    obs = sum(rev[w].notna().astype(int) for w in (0, 1, 2))
    zeros = sum((rev[w] == 0).astype(int) for w in (0, 1, 2))
    m = obs > 0; ssum[m] += zeros[m] / obs[m]; scnt[m] += 1                       # Z1 zero revenue
    for w in (0, 1, 2):                                                           # Z2 no margin
        if "z2" in fx:
            m = (rev[w] > 0) & pl[w].isin([1.0, 2.0]); ssum[m] += (pl[w][m] == 2.0).astype(float)
        else:
            m = (rev[w] > 0) & exp_[w].notna(); ssum[m] += (exp_[w][m] >= rev[w][m]).astype(float)
        scnt[m] += 1
    m = rev[0].notna() & rev[2].notna() & (rev[0] > 0)                            # Z3 revenue stagnation
    ssum[m] += (rev[2][m] <= rev[0][m]).astype(float); scnt[m] += 1
    m = hrs0.notna() & (hrs0 >= 4) & e0.notna() & e2.notna()                     # Z4 employee stagnation
    ssum[m] += (e2[m] <= e0[m]).astype(float); scnt[m] += 1
    d["ZRF"] = np.where(scnt > 0, ssum / scnt.replace(0, np.nan), np.nan)

    # B0 lagged-profitability baseline (NaN imputed inside the pipeline)
    ans = sum(pl[w].isin([1.0, 2.0]).astype(int) for w in (0, 1, 2))
    prof = sum((pl[w] == 1.0).astype(int) for w in (0, 1, 2))
    d["B_profit_share"] = np.where(ans > 0, prof / ans.replace(0, np.nan), np.nan)
    d["B_rev_level"] = pd.concat([rev[w] for w in (0, 1, 2)], axis=1).mean(axis=1)

    d["wgt0"] = df["wgt_final_0"]
    d["wgtL"] = df["wgt_final_f7_long_7"]

    fills = {"ti_ed": "median", "ti_ca": 0.5, "ti_wk": "median" if "workexp" in fx else 0.0,
             "te_sls": 0.5, "te_web": 0.5, "te_emp": 0.5, "te_sfn": 0.5, "te_cdv": 0.5,
             "fi_dbt": 0.0, "fi_exr": "median", "fi_sol": 0.5, "fi_pfl": 0.5}
    keep = d["y"].notna() & d["ZRF"].notna()
    return d, fills, keep


# ---------------------------------------------------------------- construct transformer
def fit_params(X, fills):
    p = {}
    for c in COMPONENTS:
        f = X[c].median() if fills[c] == "median" else fills[c]
        s = X[c].fillna(f)
        p[c] = (f, s.mean(), s.std())
    return p

def compose(X, p):
    zc = {c: (X[c].fillna(p[c][0]) - p[c][1]) / (p[c][2] + 1e-8) for c in COMPONENTS}
    out = pd.DataFrame(index=X.index)
    out["TRi"] = sum(w * zc[c] for c, w in TRI_W.items())
    out["TRe"] = sum(zc[c] for c in TRE_C) / len(TRE_C)
    out["FRi"] = sum(zc[c] for c in FRI_C) / len(FRI_C)
    out["ZRF"] = X["ZRF"]
    for c in B0_COLS:
        out[c] = X[c]
    return out

class NSVFeatures(BaseEstimator, TransformerMixin):
    """Builds TRi/TRe/FRi from raw components. frozen=None -> fitted on the training rows."""
    def __init__(self, use, fills, frozen=None):
        self.use, self.fills, self.frozen = use, fills, frozen
    def fit(self, X, y=None):
        self.p_ = self.frozen if self.frozen is not None else fit_params(X, self.fills)
        return self
    def transform(self, X):
        return compose(X, self.p_)[self.use].values

def make_model(use, fills, frozen):
    return make_pipeline(NSVFeatures(use, fills, frozen), SimpleImputer(strategy="median"),
                         StandardScaler(), LogisticRegression(max_iter=1000))


# ---------------------------------------------------------------- evaluation
def repeated_cv(X, y, fills, frozen, w=None):
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    scores = {k: [] for k in MODELS}
    oof = {k: np.zeros(len(y)) for k in MODELS}
    for tr, te in rskf.split(X, y):
        for k, use in MODELS.items():
            mdl = make_model(use, fills, frozen)
            kw = {} if w is None else {"logisticregression__sample_weight": w[tr]}
            p = mdl.fit(X.iloc[tr], y[tr], **kw).predict_proba(X.iloc[te])[:, 1]
            scores[k].append(roc_auc_score(y[te], p, sample_weight=None if w is None else w[te]))
            oof[k][te] += p / N_REPEATS
    return {k: np.array(v) for k, v in scores.items()}, oof

def nb_test(a, b, n):
    """Nadeau-Bengio corrected repeated k-fold t-test for paired fold-score differences."""
    diff = a - b; k = len(diff)
    n_te = n / N_SPLITS; n_tr = n - n_te
    var = diff.var(ddof=1)
    t = diff.mean() / np.sqrt((1 / k + n_te / n_tr) * var) if var > 0 else np.inf
    return float(diff.mean()), float(2 * tdist.sf(abs(t), df=k - 1))

def boot_ci(y, pa, pb, w=None, seed=SEED):
    """Firm-level bootstrap 95% CI for AUC(pa) - AUC(pb) on out-of-fold predictions."""
    rng = np.random.default_rng(seed)
    n = len(y); out = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        sw = None if w is None else w[i]
        out.append(roc_auc_score(y[i], pa[i], sample_weight=sw) - roc_auc_score(y[i], pb[i], sample_weight=sw))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

def cv_block(X, y, fills, frozen, w=None):
    sc, oof = repeated_cv(X, y, fills, frozen, w)
    res = {"N": int(len(y)), "base_rate": float(np.average(y, weights=w)),
           "cv_auc": {k: {"mean": float(v.mean()), "fold_p2.5": float(np.percentile(v, 2.5)),
                          "fold_p97.5": float(np.percentile(v, 97.5))} for k, v in sc.items()},
           "comparisons": {}}
    for a, b in COMPARISONS:
        dm, p = nb_test(sc[a], sc[b], len(y))
        lo, hi = boot_ci(y, oof[a], oof[b], w)
        res["comparisons"][f"{a} - {b}"] = {"delta_auc": dm, "p_nb": p, "boot_ci95": [lo, hi]}
    return res

def inference_frame(raw, fills, keep):
    """Constructs with full-sample preparation, for coefficient and interaction inference only."""
    p = fit_params(raw, fills)
    return compose(raw, p)[keep].join(raw.loc[keep, ["y", "wgt0", "wgtL"]]).reset_index(drop=True), p

def coefs(d, wcol=None):
    X = sm.add_constant(StandardScaler().fit_transform(d[CONSTRUCTS].values))
    y = d["y"].values
    if wcol:
        m = d[wcol].values > 0
        w = d[wcol].values[m]; w = w / w.mean()
        r = sm.GLM(y[m], X[m], family=sm.families.Binomial(), var_weights=w).fit()
    else:
        r = sm.Logit(y, X).fit(disp=0)
    return {c: float(b) for c, b in zip(CONSTRUCTS, r.params[1:])}, {c: float(p) for c, p in zip(CONSTRUCTS, r.pvalues[1:])}

def interaction(d):
    out = {}; y = d["y"].values
    Z = pd.DataFrame(StandardScaler().fit_transform(d[CONSTRUCTS]), columns=CONSTRUCTS)
    Z["TRi_x_ZRF"] = Z["TRi"] * Z["ZRF"]
    r = sm.Logit(y, sm.add_constant(Z)).fit(disp=0)
    out["continuous_beta"], out["continuous_p"] = float(r.params["TRi_x_ZRF"]), float(r.pvalues["TRi_x_ZRF"])
    hiT = (d["TRi"] > d["TRi"].median()).astype(float); hiZ = (d["ZRF"] > d["ZRF"].median()).astype(float)
    r2 = sm.Logit(y, sm.add_constant(pd.DataFrame({"hiTRi": hiT, "hiZRF": hiZ, "x": hiT * hiZ}))).fit(disp=0)
    out["split_logodds"], out["split_p"] = float(r2.params["x"]), float(r2.pvalues["x"])
    cell = lambda tm, zm: d.loc[tm & zm, "y"]
    hh, hl = cell(hiT == 1, hiZ == 1), cell(hiT == 1, hiZ == 0)
    lh, ll = cell(hiT == 0, hiZ == 1), cell(hiT == 0, hiZ == 0)
    out["cells"] = {"HiTRi_LoZRF": float(hl.mean()), "HiTRi_HiZRF": float(hh.mean()),
                    "LoTRi_LoZRF": float(ll.mean()), "LoTRi_HiZRF": float(lh.mean())}
    out["gap_pp_HiTRi"] = 100 * (hl.mean() - hh.mean()); out["gap_pp_LoTRi"] = 100 * (ll.mean() - lh.mean())
    out["march_simple_effect_p"] = float(mannwhitneyu(hl, hh, alternative="two-sided")[1])
    return out

def march_single_cv(d):
    """March's exact CV call: scaler fit on all rows, one 5-fold split, seed 42."""
    y = d["y"].values.astype(int); out = {}
    for k in ("M1_TRi", "M3_full", "M4_no_TRi", "M5_no_ZRF"):
        X = StandardScaler().fit_transform(d[MODELS[k]].values)
        out[k] = float(cross_val_score(LogisticRegression(max_iter=500, random_state=42), X, y,
                                       cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="roc_auc").mean())
    return out


# ---------------------------------------------------------------- report
def fmt_cmp(c):
    lo, hi = c["boot_ci95"]
    return f"{c['delta_auc']:+.3f} [{lo:+.3f}, {hi:+.3f}] (p {c['p_nb']:.2g})"

def report(R):
    m = R["meta"]; L = []
    L += [f"# KFS / NSV proxy test, v{VERSION}\n",
          f"Data: `{m['data_file']}` ({m['rows']} firms). Seed {SEED}; {N_SPLITS}-fold CV x {N_REPEATS} repeats; "
          f"{N_BOOT} firm-level bootstrap draws. Python {m['python']}, pandas {m['pandas']}, "
          f"scikit-learn {m['sklearn']}, statsmodels {m['statsmodels']}.\n",
          "ZRF is the historical name of the archival proxy; as implemented it is an early financial/operational "
          "stagnation index and does not measure retention.\n",
          "ΔAUC cells: mean paired fold difference [firm-level bootstrap 95% CI] (Nadeau-Bengio corrected p).\n"]

    L += ["## 1. March reproduction (V, March's exact CV call)\n", "| Model | March | Re-run |", "|---|---|---|"]
    for k, rep in (("M1_TRi", .560), ("M3_full", .595), ("M4_no_TRi", .582), ("M5_no_ZRF", .560)):
        L.append(f"| {k} | {rep:.3f} | {R['V_march_cv'][k]:.3f} |")
    iv = R["V_inference"]["interaction"]
    L.append(f"\nHigh-TRi cells: {iv['cells']['HiTRi_LoZRF']:.3f} vs {iv['cells']['HiTRi_HiZRF']:.3f}, "
             f"p = {iv['march_simple_effect_p']:.3f} (March: 0.393 vs 0.331, p = 0.011).\n")

    L += ["## 2. Main result\n",
          "| Model | V (full prep) | C (full prep, v1.0) | C (in-fold, v1.1) |", "|---|---|---|---|"]
    for k in MODELS:
        L.append(f"| {k} | {R['V']['cv_auc'][k]['mean']:.3f} | {R['C_full']['cv_auc'][k]['mean']:.3f} | {R['C']['cv_auc'][k]['mean']:.3f} |")
    L += [f"\nN: V {R['V']['N']}, C {R['C']['N']}. Viable rate: V {R['V']['base_rate']:.3f}, C {R['C']['base_rate']:.3f}.\n",
          "| Comparison | V | C (in-fold) |", "|---|---|---|"]
    for k in R["C"]["comparisons"]:
        L.append(f"| {k} | {fmt_cmp(R['V']['comparisons'][k])} | {fmt_cmp(R['C']['comparisons'][k])} |")

    L += ["\n## 3. Sensitivity analyses (C, in-fold)\n",
          "| Analysis | N | B0 | M3 full | B0+NSV | B0+NSV − B0 | M3 − B0 |", "|---|---|---|---|---|---|---|"]
    for lab, key in (("Main", "C"), ("Exclude ambiguous operating firms (<2 P/L answers, w5-7)", "C_excl_ambiguous"),
                     ("Survey-weighted (wave-7 longitudinal weight)", "C_weighted_long"),
                     ("Survival-only outcome", "C_survival")):
        b = R[key]; a = b["cv_auc"]
        L.append(f"| {lab} | {b['N']} | {a['B0_lag_profit']['mean']:.3f} | {a['M3_full']['mean']:.3f} | "
                 f"{a['B0_plus_NSV']['mean']:.3f} | {fmt_cmp(b['comparisons']['B0_plus_NSV - B0_lag_profit'])} | "
                 f"{fmt_cmp(b['comparisons']['M3_full - B0_lag_profit'])} |")

    L += ["\n## 4. Coefficients (standardised logit, full model)\n",
          "| Construct | V β (p) | C β (p) | C β, baseline weight | C β, longitudinal weight |", "|---|---|---|---|---|"]
    V, C = R["V_inference"], R["C_inference"]
    for c in CONSTRUCTS:
        L.append(f"| {c} | {V['coef'][c]:+.3f} ({V['coef_p'][c]:.2g}) | {C['coef'][c]:+.3f} ({C['coef_p'][c]:.2g}) | "
                 f"{C['coef_w0'][c]:+.3f} | {C['coef_wL'][c]:+.3f} |")

    L += ["\n## 5. The TRi x ZRF claim\n", "| | V | C |", "|---|---|---|"]
    for k, lab, f in (("march_simple_effect_p", "March's test (ZRF effect within High-TRi), p", ".2g"),
                      ("gap_pp_HiTRi", "ZRF gap within High-TRi (pp)", "+.1f"),
                      ("gap_pp_LoTRi", "ZRF gap within Low-TRi (pp)", "+.1f"),
                      ("split_logodds", "2x2 interaction term (log-odds)", "+.3f"),
                      ("split_p", "2x2 interaction p", ".2g"),
                      ("continuous_beta", "Continuous TRi x ZRF β (adjusted)", "+.3f"),
                      ("continuous_p", "Continuous TRi x ZRF p", ".2g")):
        L.append(f"| {lab} | {format(V['interaction'][k], f)} | {format(C['interaction'][k], f)} |")

    L += ["\n## 6. Ablation: one fix at a time on V (full prep)\n",
          "| Fix | N | M3 CV AUC | B0+NSV − B0 | TRi β | FRi β | ZRF β | TRi×ZRF p |", "|---|---|---|---|---|---|---|---|"]
    for k, a in R["ablation"].items():
        L.append(f"| {k} | {a['N']} | {a['M3']:.3f} | {a['inc']:+.3f} | {a['coef']['TRi']:+.3f} | {a['coef']['FRi']:+.3f} | "
                 f"{a['coef']['ZRF']:+.3f} | {a['int_p']:.2g} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    np.random.seed(SEED)
    df = pd.read_stata(a.data, convert_categoricals=False)
    R = {}

    def run(fixes, mode, subset=None, ycol="y", wcol=None):
        raw, fills, keep = build_raw(df, fixes)
        if subset is not None:
            keep = keep & subset(raw)
        if ycol != "y":
            keep = keep & raw[ycol].notna()
        if wcol:
            keep = keep & (raw[wcol] > 0)
        frozen = fit_params(raw, fills) if mode == "full" else None
        X = raw[keep].reset_index(drop=True)
        y = X[ycol].values.astype(int)
        w = X[wcol].values / X[wcol].values.mean() if wcol else None
        return cv_block(X, y, fills, frozen, w)

    # V: verbatim
    rawV, fillsV, keepV = build_raw(df, ())
    dV, _ = inference_frame(rawV, fillsV, keepV)
    R["V_march_cv"] = march_single_cv(dV)
    R["V"] = run((), "full")
    cfV, pV = coefs(dV)
    R["V_inference"] = {"coef": cfV, "coef_p": pV, "interaction": interaction(dV)}

    # C: corrected
    R["C_full"] = run(ALL_FIXES, "full")
    R["C"] = run(ALL_FIXES, "infold")
    R["C_excl_ambiguous"] = run(ALL_FIXES, "infold", subset=lambda r: ~r["ambiguous"])
    R["C_weighted_long"] = run(ALL_FIXES, "infold", wcol="wgtL")
    R["C_survival"] = run(ALL_FIXES, "infold", ycol="y_surv")
    rawC, fillsC, keepC = build_raw(df, ALL_FIXES)
    dC, _ = inference_frame(rawC, fillsC, keepC)
    cfC, pC = coefs(dC)
    R["C_inference"] = {"coef": cfC, "coef_p": pC, "coef_w0": coefs(dC, "wgt0")[0],
                        "coef_wL": coefs(dC, "wgtL")[0], "interaction": interaction(dC),
                        "n_ambiguous": int((rawC["ambiguous"] & keepC).sum()),
                        "n_zero_long_weight": int(((rawC["wgtL"] <= 0) & keepC).sum())}

    # Ablation (full prep, as in v1.0)
    R["ablation"] = {}
    for f in ("none",) + ALL_FIXES + ("all",):
        fx = () if f == "none" else (ALL_FIXES if f == "all" else (f,))
        raw, fills, keep = build_raw(df, fx)
        X = raw[keep].reset_index(drop=True); y = X["y"].values.astype(int)
        sc, _ = repeated_cv(X, y, fills, fit_params(raw, fills))
        dd, _ = inference_frame(raw, fills, keep)
        R["ablation"][f] = {"N": int(len(y)), "M3": float(sc["M3_full"].mean()),
                            "inc": float((sc["B0_plus_NSV"] - sc["B0_lag_profit"]).mean()),
                            "coef": coefs(dd)[0], "int_p": interaction(dd)["continuous_p"]}

    import sklearn, statsmodels
    R["meta"] = {"version": VERSION, "data_file": os.path.basename(a.data), "rows": int(len(df)),
                 "python": platform.python_version(), "pandas": pd.__version__,
                 "sklearn": sklearn.__version__, "statsmodels": statsmodels.__version__}
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(R, fh, indent=2)
    rep = report(R)
    with open(os.path.join(a.out, "results.md"), "w") as fh:
        fh.write(rep)
    print(rep)


if __name__ == "__main__":
    main()
