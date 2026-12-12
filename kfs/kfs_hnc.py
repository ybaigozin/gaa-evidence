"""
H-NC test (plan v0.1, 2026-10-24): additive vs non-compensatory aggregation of the KFS NSV branches,
plus the friction trial (does FRi add information beyond the traction branches?).

Reuses the v1.1 data build and in-fold construct preparation (kfs_nsv_reproduce.py) unchanged.
Branches are sign-aligned so that higher always means "better":
    b = (+z(TRi), +z(TRe), -z(FRi), -z(ZRF)),  z fitted on the training part of each fold.
Indices:
    S_add = mean(b);  S_nc = min(b);  S_soft = -tau * log(sum(exp(-b/tau)));  D = #(b < thr)
    sigma_b = SD of b across branches (population SD, ddof=0)
Each index model is one logistic regression on one index (intercept + one slope), as in the plan.
CV: repeated stratified 5-fold x 20, seed 42 (identical folds to v1.1); OOF averaged over repeats.
Intervals: firm-level bootstrap, 2000 draws, on OOF predictions.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
import statsmodels.api as sm
import kfs_nsv_reproduce as v11

SEED, N_SPLITS, N_REPEATS, N_BOOT = v11.SEED, v11.N_SPLITS, v11.N_REPEATS, v11.N_BOOT
SIGN = {"TRi": +1, "TRe": +1, "FRi": -1, "ZRF": -1}
TAU, D_THR = 0.5, -1.0


# ------------------------------------------------------------------ indices
def s_add(B):  return B.mean(axis=1)
def s_nc(B):   return B.min(axis=1)
def s_soft(B, tau=TAU):
    m = B.min(axis=1, keepdims=True)                       # stable log-sum-exp
    return (m[:, 0] - tau * np.log(np.exp(-(B - m) / tau).sum(axis=1)))
def d_count(B, thr=D_THR): return (B < thr).sum(axis=1).astype(float)
def sigma_b(B): return B.std(axis=1, ddof=0)


def unit_tests():
    rng = np.random.default_rng(0)
    B = rng.normal(size=(1000, 4))
    assert np.all(s_nc(B) <= s_add(B) + 1e-12), "S_nc must be <= S_add"
    E = np.repeat(rng.normal(size=(50, 1)), 4, axis=1)
    assert np.allclose(s_nc(E), s_add(E)), "equal branches -> S_nc == S_add"
    assert np.all(s_soft(B) <= s_nc(B) + 1e-12), "soft-min <= min"
    am = np.argmin(np.array([[0, 1, 2, 3], [3, -1, 0, 0]]), axis=1)
    assert list(am) == [0, 1], "argmin counting"
    return "ok"


# ------------------------------------------------------------------ fold features
def branch_frame(Xtr, Xte, fills, branches):
    """Fit v1.1 construct params + construct-level z on Xtr; return sign-aligned b for tr and te."""
    p = v11.fit_params(Xtr, fills)
    Ctr, Cte = v11.compose(Xtr, p), v11.compose(Xte, p)
    mu = {k: Ctr[k].mean() for k in branches}
    sd = {k: Ctr[k].std() for k in branches}
    Btr = np.column_stack([SIGN[k] * (Ctr[k] - mu[k]) / (sd[k] + 1e-8) for k in branches])
    Bte = np.column_stack([SIGN[k] * (Cte[k] - mu[k]) / (sd[k] + 1e-8) for k in branches])
    return Ctr, Cte, Btr, Bte


def design(C, B, branches):
    """All model inputs for one set of rows."""
    out = {
        "M_add":   s_add(B)[:, None],
        "M_nc":    s_nc(B)[:, None],
        "M_soft":  s_soft(B, 0.5)[:, None],
        "M_soft_t025": s_soft(B, 0.25)[:, None],
        "M_soft_t1":   s_soft(B, 1.0)[:, None],
        "M_D":     d_count(B, -1.0)[:, None],
        "M_D_thr05":   d_count(B, -0.5)[:, None],
        "M_D_thr15":   d_count(B, -1.5)[:, None],
    }
    B0 = C[v11.B0_COLS].values
    out["B0"] = B0
    out["B0_add"] = np.column_stack([B0, s_add(B)])
    out["B0_nc"] = np.column_stack([B0, s_nc(B)])
    pairs = [B[:, i] * B[:, j] for i in range(B.shape[1]) for j in range(i + 1, B.shape[1])]
    out["M_free"] = np.column_stack([B] + pairs)
    # friction trial (raw constructs, as in v1.1 models)
    tr = [k for k in ("TRi", "TRe")]
    out["F_TR"] = C[tr].values
    if "FRi" in branches:
        out["F_TR_FRi"] = C[tr + ["FRi"]].values
    if "FRi" in branches and "ZRF" in branches:
        out["F_TR_FRi_ZRF"] = C[tr + ["FRi", "ZRF"]].values
    return out


def fit_predict(Xtr, ytr, Xte, wtr=None):
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
    kw = {} if wtr is None else {"logisticregression__sample_weight": wtr}
    return m.fit(Xtr, ytr, **kw).predict_proba(Xte)[:, 1]


def _auc(y, p, w=None):
    return roc_auc_score(y, p, sample_weight=w) if y.min() != y.max() else np.nan


# ------------------------------------------------------------------ main CV
def run_cv(X, y, fills, branches, w=None):
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    names = None
    fold_auc, fold_brier = {}, {}
    oof, terc = {}, np.zeros((N_REPEATS, len(y)), dtype=int)
    fold_terc = {"low": [], "high": []}          # per-fold ΔAUC(nc - add) within test tertiles
    argmin_counts = np.zeros(len(branches))
    sig_full = np.zeros(len(y))
    for f, (tr, te) in enumerate(rskf.split(X, y)):
        rep = f // N_SPLITS
        Ctr, Cte, Btr, Bte = branch_frame(X.iloc[tr], X.iloc[te], fills, branches)
        Dtr, Dte = design(Ctr, Btr, branches), design(Cte, Bte, branches)
        if names is None:
            names = list(Dtr)
            fold_auc = {k: [] for k in names}; fold_brier = {k: [] for k in names}
            oof = {k: np.zeros(len(y)) for k in names}
        wtr = None if w is None else w[tr]
        wte = None if w is None else w[te]
        preds = {}
        for k in names:
            p = fit_predict(Dtr[k], y[tr], Dte[k], wtr)
            preds[k] = p
            fold_auc[k].append(_auc(y[te], p, wte))
            fold_brier[k].append(brier_score_loss(y[te], p, sample_weight=wte))
            oof[k][te] += p / N_REPEATS
        # mechanism: tertiles of sigma_b, cut points from the training rows
        q1, q2 = np.quantile(sigma_b(Btr), [1 / 3, 2 / 3])
        st = sigma_b(Bte)
        t = np.where(st <= q1, 0, np.where(st <= q2, 1, 2))
        terc[rep, te] = t
        sig_full[te] += st / N_REPEATS
        for lab, code in (("low", 0), ("high", 2)):
            m = t == code
            ww = None if wte is None else wte[m]
            fold_terc[lab].append(_auc(y[te][m], preds["M_nc"][m], ww) - _auc(y[te][m], preds["M_add"][m], ww))
        if rep == 0:
            np.add.at(argmin_counts, np.argmin(Bte, axis=1), 1)
    # modal tertile across repeats for the OOF-based bootstrap
    terc_mode = np.array([np.bincount(terc[:, i], minlength=3).argmax() for i in range(len(y))])
    return {"names": names, "fold_auc": {k: np.array(v) for k, v in fold_auc.items()},
            "fold_brier": {k: np.array(v) for k, v in fold_brier.items()}, "oof": oof,
            "terc_mode": terc_mode, "fold_terc": {k: np.array(v) for k, v in fold_terc.items()},
            "argmin_share": dict(zip(branches, (argmin_counts / argmin_counts.sum()).round(4).tolist())),
            "sigma_mean": float(sig_full.mean())}


# ------------------------------------------------------------------ metrics and bootstrap
def calib_slope(y, p, w=None):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    Xc = sm.add_constant(lp)
    if w is None:
        r = sm.Logit(y, Xc).fit(disp=0)
    else:
        r = sm.GLM(y, Xc, family=sm.families.Binomial(), var_weights=w / w.mean()).fit()
    return float(r.params[1])


def oof_metrics(y, oof, w=None):
    return {k: {"auc": float(roc_auc_score(y, p, sample_weight=w)),
                "brier": float(brier_score_loss(y, p, sample_weight=w)),
                "logloss": float(log_loss(y, p, sample_weight=w)),
                "calib_slope": calib_slope(y, p, w)} for k, p in oof.items()}


def boot(y, oof, pairs, terc_mode, w=None, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    res = {f"{a} - {b}": {"auc": [], "brier": []} for a, b in pairs}
    mech = []
    lo_idx, hi_idx = np.where(terc_mode == 0)[0], np.where(terc_mode == 2)[0]
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        sw = None if w is None else w[i]
        for a, b in pairs:
            k = f"{a} - {b}"
            res[k]["auc"].append(roc_auc_score(y[i], oof[a][i], sample_weight=sw) - roc_auc_score(y[i], oof[b][i], sample_weight=sw))
            res[k]["brier"].append(brier_score_loss(y[i], oof[a][i], sample_weight=sw) - brier_score_loss(y[i], oof[b][i], sample_weight=sw))
        # mechanism: resample within each tertile separately
        il, ih = rng.choice(lo_idx, len(lo_idx)), rng.choice(hi_idx, len(hi_idx))
        def d(idx):
            ww = None if w is None else w[idx]
            if y[idx].min() == y[idx].max():
                return np.nan
            return roc_auc_score(y[idx], oof["M_nc"][idx], sample_weight=ww) - roc_auc_score(y[idx], oof["M_add"][idx], sample_weight=ww)
        mech.append(d(ih) - d(il))
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    out = {k: {"auc_ci95": ci(v["auc"]), "brier_ci95": ci(v["brier"])} for k, v in res.items()}
    out["mechanism_high_minus_low"] = {"ci95": ci(mech)}
    return out


PAIRS = [("M_nc", "M_add"), ("M_soft", "M_add"), ("M_soft_t025", "M_add"), ("M_soft_t1", "M_add"),
         ("M_D", "M_add"), ("M_D_thr05", "M_add"), ("M_D_thr15", "M_add"),
         ("B0_nc", "B0"), ("B0_add", "B0"), ("B0_nc", "B0_add"), ("M_free", "M_add"),
         ("F_TR_FRi", "F_TR"), ("F_TR_FRi_ZRF", "F_TR")]


def analyse(X, y, fills, branches, w=None):
    cv = run_cv(X, y, fills, branches, w)
    pairs = [(a, b) for a, b in PAIRS if a in cv["names"] and b in cv["names"]]
    bs = boot(y, cv["oof"], pairs, cv["terc_mode"], w)
    out = {"N": int(len(y)), "base_rate": float(np.average(y, weights=w)), "branches": branches,
           "argmin_share": cv["argmin_share"],
           "fold_auc_mean": {k: float(np.nanmean(v)) for k, v in cv["fold_auc"].items()},
           "fold_brier_mean": {k: float(np.nanmean(v)) for k, v in cv["fold_brier"].items()},
           "oof": oof_metrics(y, cv["oof"], w), "comparisons": {}}
    for a, b in pairs:
        k = f"{a} - {b}"
        out["comparisons"][k] = {
            "delta_auc_fold_mean": float(np.nanmean(cv["fold_auc"][a] - cv["fold_auc"][b])),
            "delta_auc_oof": out["oof"][a]["auc"] - out["oof"][b]["auc"],
            "auc_ci95": bs[k]["auc_ci95"],
            "delta_brier_fold_mean": float(np.nanmean(cv["fold_brier"][a] - cv["fold_brier"][b])),
            "brier_ci95": bs[k]["brier_ci95"]}
    ft = cv["fold_terc"]
    out["mechanism"] = {"delta_auc_low_tertile": float(np.nanmean(ft["low"])),
                        "delta_auc_high_tertile": float(np.nanmean(ft["high"])),
                        "high_minus_low": float(np.nanmean(ft["high"] - ft["low"])),
                        "high_minus_low_ci95": bs["mechanism_high_minus_low"]["ci95"]}
    return out
