"""Train / select / evaluate all configuration-selection methods.

usage: python scripts/experiment.py [--kernels reduce,transpose,...] [--fast]

Protocol
  * Model selection uses ONLY the training workloads: 5-fold GroupKFold (groups = workloads, so no
    workload appears in both a training and a validation fold). Selection metric = mean log slowdown
    of the chosen configuration relative to the best measured configuration of that workload.
  * The selected hyper-parameters are refit on all training workloads and applied once to the
    held-out test workloads (test_in / test_stride / test_ood), which were generated with
    different random seeds and include strides and sizes never seen in training.
  * Every configuration was measured on every test workload, so the latency of the configuration a
    method picks is a *measured* latency, not a predicted one.
"""
import os

# sklearn's HistGradientBoosting is ~40x slower with default OpenMP threading on this machine;
# use one thread per model and parallelise across CV folds with joblib instead.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import pickle
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from features import KERNELS, ROOT, TEST_SPLITS, default_cid, load, make_features

warnings.filterwarnings("ignore")
RES = os.path.join(ROOT, "results")
MODELS = os.path.join(ROOT, "models")

HP = {
    "ridge": [dict(alpha=a) for a in (0.1, 1.0, 10.0, 100.0)],
    "ridge_poly": [dict(alpha=a) for a in (1.0, 10.0, 100.0)],
    "hgb": [dict(learning_rate=lr, max_leaf_nodes=l, max_iter=it, min_samples_leaf=msl)
            for lr, l, it, msl in [(0.1, 31, 300, 20), (0.05, 63, 600, 20), (0.1, 63, 300, 50), (0.05, 31, 800, 20)]],
    "mlp": [dict(hidden_layer_sizes=(128, 128), alpha=a) for a in (1e-4, 1e-2)],
}
# (model, feature set, target).  ridge-raw-abs = proposal baseline, hgb-raw-abs = proposal approach.
VARIANTS = [("ridge", "raw", "abs"), ("ridge", "raw", "rel"), ("ridge", "eng", "abs"), ("ridge", "eng", "rel"),
            ("ridge_poly", "eng", "abs"), ("ridge_poly", "eng", "rel"),
            ("hgb", "raw", "abs"), ("hgb", "raw", "rel"), ("hgb", "eng", "abs"), ("hgb", "eng", "rel"),
            ("mlp", "eng", "abs"), ("mlp", "eng", "rel")]


def vname(v):
    return "-".join(v)


def build(model, hp):
    if model == "ridge":
        return make_pipeline(StandardScaler(), Ridge(**hp))
    if model == "ridge_poly":
        return make_pipeline(StandardScaler(), PolynomialFeatures(2), StandardScaler(), Ridge(**hp))
    if model == "hgb":
        return HistGradientBoostingRegressor(random_state=0, **hp)
    if model == "mlp":
        return make_pipeline(StandardScaler(), MLPRegressor(max_iter=200, early_stopping=True, random_state=0,
                                                            batch_size=512, **hp))
    raise ValueError(model)


def target(df, t):
    return df.log_lat.values if t == "abs" else df.log_rel.values


def choose(df, pred):
    """Index of the predicted-fastest configuration for every workload."""
    tmp = pd.DataFrame({"wid": df.wid.values, "pred": pred}, index=df.index)
    return tmp.groupby("wid").pred.idxmin()


def mean_log_slow(df, pred):
    idx = choose(df, pred)
    return float(np.mean(np.log(df.loc[idx, "lat"].values / df.loc[idx, "lat_best"].values)))


def _fit_eval(model, hp, Xtr, ytr, dval, Xval):
    m = build(model, hp).fit(Xtr, ytr)
    return mean_log_slow(dval, m.predict(Xval))


def cv_select(df, X, variant, n_jobs):
    model, _, tgt = variant
    y = target(df, tgt)
    folds = list(GroupKFold(n_splits=5).split(X, y, groups=df.wid.values))
    jobs = [(hi, fi) for hi in range(len(HP[model])) for fi in range(len(folds))]
    scores = Parallel(n_jobs=n_jobs)(
        delayed(_fit_eval)(model, HP[model][hi], X.iloc[folds[fi][0]], y[folds[fi][0]],
                           df.iloc[folds[fi][1]], X.iloc[folds[fi][1]]) for hi, fi in jobs)
    s = np.array(scores).reshape(len(HP[model]), len(folds))
    best = int(np.argmin(s.mean(1)))
    return HP[model][best], s.mean(1)[best], s.std(1)[best], s


# ---------------------------------------------------------------- non-ML references / baselines
def best_static_cid(train):
    t = train.assign(ls=np.log(train.lat / train.lat_best))
    nw = t.wid.nunique()
    agg = t.groupby("cid").ls.agg(["mean", "size"])
    agg = agg[agg["size"] == nw]
    return int(agg["mean"].idxmin())


def workload_vec(df, kernel):
    w = df.drop_duplicates("wid").set_index("wid")
    cols = [np.log2(w.a.astype(float)), np.log2(w.b.astype(float))]
    if kernel == "matmul":
        cols.append(np.log2(w.c.astype(float)))
    return pd.DataFrame(np.vstack(cols).T, index=w.index)


def nn_lookup_choice(train, test, kernel):
    """Non-learned lookup table: use the best configuration of the nearest training workload."""
    wtr, wte = workload_vec(train, kernel), workload_vec(test, kernel)
    mu, sd = wtr.mean(), wtr.std() + 1e-9
    A, B = ((wtr - mu) / sd).values, ((wte - mu) / sd).values
    nn = np.argmin(((B[:, None, :] - A[None, :, :]) ** 2).sum(-1), axis=1)
    best_tr = train.loc[train.groupby("wid").lat.idxmin()].set_index("wid").cid
    return dict(zip(wte.index, best_tr.loc[wtr.index[nn]].values))


# ---------------------------------------------------------------- evaluation records
def records_from_choice(test, chosen_cid, method, kernel, pred=None):
    """chosen_cid: dict wid -> cid (fallback to default if not measured)."""
    d = default_cid(kernel)
    g = test.set_index(["wid", "cid"])
    rows = []
    for wid, sub in test.groupby("wid"):
        c = chosen_cid[wid]
        if (wid, c) not in g.index:
            c = d
        r = g.loc[(wid, c)]
        rows.append(dict(kernel=kernel, wid=wid, split=sub.split.iloc[0], method=method, cid=c, lat=r.lat,
                         lat_best=r.lat_best, lat_default=r.lat_default))
    out = pd.DataFrame(rows)
    if pred is not None:
        sp = test.assign(pred=pred).groupby("wid").apply(
            lambda s: stats.spearmanr(s.pred, s.lat)[0] if len(s) > 2 else np.nan)
        out["spearman"] = out.wid.map(sp)
    return out


def random_records(test, kernel):
    rows = []
    for wid, s in test.groupby("wid"):
        rows.append(dict(kernel=kernel, wid=wid, split=s.split.iloc[0], method="random", cid=-1,
                         lat=float(np.exp(np.mean(np.log(s.lat)))), lat_best=s.lat_best.iloc[0],
                         lat_default=s.lat_default.iloc[0],
                         within5_override=float(np.mean(s.lat <= 1.05 * s.lat_best)),
                         within10_override=float(np.mean(s.lat <= 1.10 * s.lat_best)),
                         top1_override=float(1.0 / len(s))))
    return pd.DataFrame(rows)


def finalize(pw):
    pw = pw.copy()
    pw["log_slow"] = np.log(pw.lat / pw.lat_best)
    pw["log_speedup"] = np.log(pw.lat_default / pw.lat)
    pw["within5"] = (pw.lat <= 1.05 * pw.lat_best).astype(float)
    pw["within10"] = (pw.lat <= 1.10 * pw.lat_best).astype(float)
    pw["top1"] = (pw.lat <= pw.lat_best * (1 + 1e-12)).astype(float)
    for k in ("within5", "within10", "top1"):
        o = f"{k}_override"
        if o in pw:
            pw[k] = np.where(pw[o].notna(), pw[o], pw[k])
    return pw.drop(columns=[c for c in pw.columns if c.endswith("_override")])


def bootstrap_ci(x, f, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    bs = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def summarize(pw):
    rows = []
    for (kernel, method), g0 in pw.groupby(["kernel", "method"]):
        for split in ["all"] + TEST_SPLITS:
            g = g0 if split == "all" else g0[g0.split == split]
            if g.empty:
                continue
            r = dict(kernel=kernel, method=method, split=split, n=len(g),
                     geomean_speedup=np.exp(g.log_speedup.mean()),
                     pct_of_oracle=100 * np.exp(-g.log_slow.mean()),
                     within5=100 * g.within5.mean(), within10=100 * g.within10.mean(), top1=100 * g.top1.mean(),
                     worst_slowdown=np.exp(g.log_slow.max()))
            if "spearman" in g and g.spearman.notna().any():
                r["spearman"] = g.spearman.mean()
            if split == "all":
                lo, hi = bootstrap_ci(g.log_speedup.values, np.mean)
                r["speedup_ci_lo"], r["speedup_ci_hi"] = np.exp(lo), np.exp(hi)
                lo, hi = bootstrap_ci(g.within5.values, np.mean)
                r["within5_ci_lo"], r["within5_ci_hi"] = 100 * lo, 100 * hi
            rows.append(r)
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired_tests(pw, final_by_kernel):
    rows = []
    groups = [(k, pw[pw.kernel == k], final_by_kernel[k]) for k in final_by_kernel]
    groups.append(("ALL", pw, "selected"))
    for kernel, g, final in groups:
        others = [m for m in g.method.unique() if m not in (final, "oracle", "selected")]
        g = g.assign(uid=g.kernel + "_" + g.wid.astype(str))
        piv = g.pivot(index="uid", columns="method", values="log_slow")
        res = []
        for m in others:
            d = piv[m] - piv[final]  # >0 means final is better (lower slowdown)
            if np.allclose(d, 0):
                p = 1.0
            else:
                p = stats.wilcoxon(piv[final], piv[m], zero_method="zsplit").pvalue
            res.append(dict(kernel=kernel, final=final, other=m, n=len(d),
                            mean_log_slow_final=piv[final].mean(), mean_log_slow_other=piv[m].mean(),
                            final_better_frac=float((d > 1e-9).mean()), final_worse_frac=float((d < -1e-9).mean()),
                            p_wilcoxon=p))
        ph = holm([r["p_wilcoxon"] for r in res])
        for r, a in zip(res, ph):
            r["p_holm"] = a
            r["significant_0.05"] = bool(a < 0.05)
        rows += res
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def run_kernel(kernel, args):
    train = load(kernel, ["train"])
    test = load(kernel, TEST_SPLITS)
    rerun = load(kernel, TEST_SPLITS, tag="_rerun")
    if train is None or test is None:
        print(f"[{kernel}] missing data, skipped")
        return None
    print(f"[{kernel}] train: {train.wid.nunique()} workloads x {train.cid.nunique()} configs = {len(train)} rows; "
          f"test: {test.wid.nunique()} workloads, {len(test)} rows", flush=True)
    feats = {f: (make_features(train, kernel, f == "eng"), make_features(test, kernel, f == "eng"))
             for f in ("raw", "eng")}
    cv_rows, per_w, fitted, hps = [], [], {}, {}
    variants = VARIANTS if not args.fast else [v for v in VARIANTS if v[0] in ("ridge", "hgb")]
    for v in variants:
        model, f, tgt = v
        Xtr, Xte = feats[f]
        hp, mean, std, _ = cv_select(train, Xtr, v, args.jobs)
        m = build(model, hp).fit(Xtr, target(train, tgt))
        pred = m.predict(Xte)
        idx = choose(test, pred)
        chosen = dict(zip(test.loc[idx, "wid"], test.loc[idx, "cid"]))
        per_w.append(records_from_choice(test, chosen, vname(v), kernel, pred))
        fitted[vname(v)] = (m, f, tgt)
        hps[vname(v)] = hp
        rmse = float(np.sqrt(np.mean((pred - target(test, tgt)) ** 2)))
        cv_rows.append(dict(kernel=kernel, variant=vname(v), hp=str(hp), cv_mean_log_slow=mean, cv_std=std,
                            cv_pct_of_oracle=100 * np.exp(-mean), test_rmse_target=rmse))
        print(f"[{kernel}] {vname(v):24s} cv %oracle={100*np.exp(-mean):6.2f}  hp={hp}", flush=True)
    cv = pd.DataFrame(cv_rows)
    final = cv.sort_values("cv_mean_log_slow").variant.iloc[0]  # chosen by validation only
    # references and non-ML baselines
    d = default_cid(kernel)
    per_w.append(records_from_choice(test, {w: d for w in test.wid.unique()}, "default", kernel))
    bs = best_static_cid(train)
    per_w.append(records_from_choice(test, {w: bs for w in test.wid.unique()}, "best-static", kernel))
    per_w.append(records_from_choice(test, nn_lookup_choice(train, test, kernel), "nn-lookup", kernel))
    oc = test.loc[test.groupby("wid").lat.idxmin()]
    per_w.append(records_from_choice(test, dict(zip(oc.wid, oc.cid)), "oracle", kernel))
    per_w.append(random_records(test, kernel))
    pw = pd.concat(per_w, ignore_index=True)

    # robustness: evaluate every method's pick on the independent re-measurement
    rr = None
    if rerun is not None:
        rl = rerun.set_index(["wid", "cid"]).lat
        rb = rerun.groupby("wid").lat.min()
        sub = pw[pw.method != "random"].copy()
        sub["lat_rerun"] = [rl.get((w, c), np.nan) for w, c in zip(sub.wid, sub.cid)]
        sub["best_rerun"] = sub.wid.map(rb)
        sub["log_slow_rerun"] = np.log(sub.lat_rerun / sub.best_rerun)
        rr = sub.dropna(subset=["lat_rerun"])

    # learning curve (final variant vs proposal baseline vs lookup baselines)
    lc = []
    fm, ff, ft = fitted[final]
    base_v = "ridge-raw-abs"
    rng = np.random.default_rng(0)
    wids = train.wid.unique()
    for frac in (0.05, 0.1, 0.2, 0.4, 0.7, 1.0):
        for seed in range(3 if frac < 1 else 1):
            keep = rng.choice(wids, max(3, int(round(frac * len(wids)))), replace=False)
            sub = train[train.wid.isin(keep)]
            for name in (final, base_v):
                mdl, f, tgt = fitted[name]
                model_name = name.split("-")[0]
                hp = hps[name]
                m = build(model_name, hp).fit(make_features(sub, kernel, f == "eng"), target(sub, tgt))
                lc.append(dict(kernel=kernel, method=name, frac=frac, n_train=len(keep), seed=seed,
                               mean_log_slow=mean_log_slow(test, m.predict(feats[f][1]))))
            bsc = best_static_cid(sub)
            r = finalize(records_from_choice(test, {w: bsc for w in test.wid.unique()}, "best-static", kernel))
            lc.append(dict(kernel=kernel, method="best-static", frac=frac, n_train=len(keep), seed=seed,
                           mean_log_slow=r.log_slow.mean()))
            r = finalize(records_from_choice(test, nn_lookup_choice(sub, test, kernel), "nn-lookup", kernel))
            lc.append(dict(kernel=kernel, method="nn-lookup", frac=frac, n_train=len(keep), seed=seed,
                           mean_log_slow=r.log_slow.mean()))

    # measurement-budget curve (post-hoc analysis, added after the main test evaluation).
    # Budget = fraction f of all (training workload, config) measurements. Two ways to spend it:
    #   * "partial sweeps": a random fraction f of configs on every training workload (default always measured).
    #     The model trains on these rows; the lookup can only reuse the best *measured* config of the nearest workload.
    #   * "full sweeps": all configs on a random fraction f of the training workloads -> lookup ("nn-lookup-full").
    bud, bud_pw = [], []
    wids_all = train.wid.unique()

    def per_w_slow(pred_or_choice, name, frac, seed):
        if isinstance(pred_or_choice, dict):
            r = finalize(records_from_choice(test, pred_or_choice, name, kernel))
            ls = r.set_index("wid").log_slow
        else:
            idx = choose(test, pred_or_choice)
            ls = pd.Series(np.log(test.loc[idx, "lat"].values / test.loc[idx, "lat_best"].values),
                           index=test.loc[idx, "wid"].values)
        bud.append(dict(kernel=kernel, method=name, cfg_frac=frac, seed=seed, mean_log_slow=float(ls.mean())))
        bud_pw.append(pd.DataFrame(dict(kernel=kernel, method=name, cfg_frac=frac, seed=seed, wid=ls.index,
                                        log_slow=ls.values)))

    for frac in (0.05, 0.1, 0.25, 0.5, 1.0):
        for seed in range(3 if frac < 1 else 1):
            r_ = np.random.default_rng(100 + seed)
            sub = train[(r_.random(len(train)) < frac) | (train.cid == d)] if frac < 1 else train
            sub = sub.copy()
            sub["lat_best"] = sub.groupby("wid").lat.transform("min")  # best among measured
            m = build(final.split("-")[0], hps[final]).fit(make_features(sub, kernel, ff == "eng"), target(sub, ft))
            per_w_slow(m.predict(feats[ff][1]), "model-partial", frac, seed)
            per_w_slow(nn_lookup_choice(sub, test, kernel), "nn-lookup-partial", frac, seed)
            t_ = sub.assign(ls=np.log(sub.lat / sub.lat_best)).groupby("cid").ls.mean()
            bsc = int(t_.idxmin())
            per_w_slow({w: bsc for w in test.wid.unique()}, "best-static-partial", frac, seed)
            keep = np.random.default_rng(200 + seed).choice(wids_all, max(2, int(round(frac * len(wids_all)))),
                                                           replace=False)
            per_w_slow(nn_lookup_choice(train[train.wid.isin(keep)], test, kernel), "nn-lookup-full", frac, seed)
            mf = build(final.split("-")[0], hps[final])
            subf = train[train.wid.isin(keep)]
            mf.fit(make_features(subf, kernel, ff == "eng"), target(subf, ft))
            per_w_slow(mf.predict(feats[ff][1]), "model-full", frac, seed)

    # permutation importance of the final model on (a sample of) the test rows
    Xte = feats[ff][1]
    samp = np.random.default_rng(0).choice(len(Xte), min(len(Xte), 15000), replace=False)
    pi = permutation_importance(fm, Xte.iloc[samp], target(test, ft)[samp], n_repeats=3, random_state=0, n_jobs=args.jobs)
    imp = pd.DataFrame(dict(kernel=kernel, feature=Xte.columns, importance=pi.importances_mean)).sort_values(
        "importance", ascending=False)

    os.makedirs(MODELS, exist_ok=True)
    with open(os.path.join(MODELS, f"{kernel}.pkl"), "wb") as fh:
        pickle.dump(dict(model=fm, features=ff, target=ft, variant=final, default_cid=d, best_static_cid=bs), fh)
    # predictions of the final model for qualitative examples
    preds = test[["wid", "cid", "split", "a", "b", "c", "lat", "lat_best", "lat_default"]].copy()
    preds["pred_final"] = fm.predict(feats[ff][1])
    mb, fb, tb = fitted[base_v]
    preds["pred_baseline"] = mb.predict(feats[fb][1])
    preds["kernel"] = kernel
    return dict(cv=cv, pw=pw, rr=rr, lc=pd.DataFrame(lc), imp=imp, final=final, preds=preds, bud=pd.DataFrame(bud),
                bud_pw=pd.concat(bud_pw, ignore_index=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default=",".join(KERNELS))
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=RES)
    args = ap.parse_args()
    RES = args.out
    os.makedirs(RES, exist_ok=True)
    outs = {k: run_kernel(k, args) for k in args.kernels.split(",")}
    outs = {k: v for k, v in outs.items() if v is not None}
    pw = pd.concat([o["pw"] for o in outs.values()], ignore_index=True)
    # "selected" = each kernel's validation-selected variant (lets us pool the final approach across kernels)
    sel = pd.concat([o["pw"][o["pw"].method == o["final"]] for o in outs.values()]).assign(method="selected")
    pw = finalize(pd.concat([pw, sel], ignore_index=True))
    # pooled across kernels: per-workload records keep their kernel; "all-kernels" pooled summary
    pooled = pw.copy()
    pooled["kernel"] = "ALL"
    final_by_kernel = {k: o["final"] for k, o in outs.items()}
    summ = summarize(pd.concat([pw, pooled]))
    summ.to_csv(os.path.join(RES, "summary.csv"), index=False)
    pw.to_csv(os.path.join(RES, "per_workload.csv"), index=False)
    pd.concat([o["cv"] for o in outs.values()]).to_csv(os.path.join(RES, "cv_scores.csv"), index=False)
    pd.concat([o["lc"] for o in outs.values()]).to_csv(os.path.join(RES, "learning_curve.csv"), index=False)
    pd.concat([o["bud"] for o in outs.values()]).to_csv(os.path.join(RES, "budget_curve.csv"), index=False)
    bp = pd.concat([o["bud_pw"] for o in outs.values()], ignore_index=True)
    bp.to_csv(os.path.join(RES, "budget_per_workload.csv"), index=False)
    # paired tests at small budgets: per-workload log slowdown averaged over the 3 seeds
    btests = []
    for (k, f), g in bp[bp.cfg_frac < 1].groupby(["kernel", "cfg_frac"]):
        avg = g.groupby(["method", "wid"]).log_slow.mean().unstack(0)
        for other in ("nn-lookup-partial", "nn-lookup-full", "best-static-partial"):
            a, b = avg["model-partial"], avg[other]
            p = 1.0 if np.allclose(a, b) else stats.wilcoxon(a, b, zero_method="zsplit").pvalue
            btests.append(dict(kernel=k, cfg_frac=f, a="model-partial", b=other, pct_oracle_a=100 * np.exp(-a.mean()),
                               pct_oracle_b=100 * np.exp(-b.mean()), p_wilcoxon=p))
    bt = pd.DataFrame(btests)
    bt["p_holm"] = holm(bt.p_wilcoxon.values)
    bt.to_csv(os.path.join(RES, "budget_significance.csv"), index=False)
    pd.concat([o["imp"] for o in outs.values()]).to_csv(os.path.join(RES, "importance.csv"), index=False)
    pd.concat([o["preds"] for o in outs.values()]).to_csv(os.path.join(RES, "test_predictions.csv"), index=False)
    rrs = [o["rr"] for o in outs.values() if o["rr"] is not None]
    if rrs:
        rr = pd.concat(rrs)
        rsum = rr.groupby(["kernel", "method"]).agg(
            n=("wid", "size"), pct_of_oracle_rerun=("log_slow_rerun", lambda x: 100 * np.exp(-x.mean())),
            within5_rerun=("log_slow_rerun", lambda x: 100 * np.mean(x <= np.log(1.05)))).reset_index()
        rsum.to_csv(os.path.join(RES, "rerun_summary.csv"), index=False)
    sig = paired_tests(pw, final_by_kernel)
    # fixed comparisons named in the proposal: proposed (hgb) vs baseline (ridge), both raw-abs and best variants
    extra = []
    for k in outs:
        g = pw[pw.kernel == k].pivot(index="wid", columns="method", values="log_slow")
        for a, b in [("hgb-raw-abs", "ridge-raw-abs"), ("hgb-eng-rel", "hgb-raw-abs"), ("hgb-eng-rel", "hgb-eng-abs"),
                     ("hgb-raw-rel", "hgb-raw-abs"), ("ridge-raw-rel", "ridge-raw-abs")]:
            if a in g and b in g:
                p = 1.0 if np.allclose(g[a], g[b]) else stats.wilcoxon(g[a], g[b], zero_method="zsplit").pvalue
                extra.append(dict(kernel=k, a=a, b=b, mean_log_slow_a=g[a].mean(), mean_log_slow_b=g[b].mean(), p_wilcoxon=p))
    ex = pd.DataFrame(extra)
    if not ex.empty:
        ex["p_holm"] = holm(ex.p_wilcoxon.values)
    sig.to_csv(os.path.join(RES, "significance_final_vs_others.csv"), index=False)
    ex.to_csv(os.path.join(RES, "significance_design_choices.csv"), index=False)
    with open(os.path.join(RES, "final_variants.txt"), "w") as fh:
        for k, v in final_by_kernel.items():
            fh.write(f"{k}\t{v}\n")
    show = summ[summ.split == "all"][["kernel", "method", "n", "geomean_speedup", "pct_of_oracle", "within5", "top1"]]
    print(show.round(2).to_string(index=False))
    print("final variants:", final_by_kernel)
