"""Figures + markdown tables for the report (reads results/*.csv)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from features import KERNELS, ROOT, STRAT_NAMES, configs, config_label, load

RES = os.environ.get("KT_RES", os.path.join(ROOT, "results"))
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

# validated categorical palette (fixed order) + text/grid tokens
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GRAY, INK, INK2, GRID = "#9b9a94", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300,
    "axes.titlesize": 10, "axes.titlecolor": INK,
})

summ = pd.read_csv(os.path.join(RES, "summary.csv"))
pw = pd.read_csv(os.path.join(RES, "per_workload.csv"))
cv = pd.read_csv(os.path.join(RES, "cv_scores.csv"))
lc = pd.read_csv(os.path.join(RES, "learning_curve.csv"))
final = dict(l.strip().split("\t") for l in open(os.path.join(RES, "final_variants.txt")))
kernels = [k for k in KERNELS if k in final]

PRETTY = {"default": "Default config", "random": "Random config", "best-static": "Best static config",
          "nn-lookup": "Nearest-workload lookup", "ridge-raw-abs": "Ridge (proposal baseline)",
          "hgb-raw-abs": "GBDT (proposal)", "oracle": "Exhaustive search (oracle)",
          "selected": "Selected ML model (per kernel)"}


def pretty(m, kernel=None):
    if kernel and m == final.get(kernel):
        return f"Selected: {m}"
    return PRETTY.get(m, m)


# ---------------------------------------------------------------- 1. speedup over default per kernel
def fig_speedup():
    panels = ["ALL"] + kernels
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.3 * nrow), sharey=False)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(panels):]:
        ax.axis("off")
    for ax, k in zip(axes, panels):
        methods = ["random", "default", "best-static", "nn-lookup", "ridge-raw-abs", "hgb-raw-abs"]
        methods += [final[k]] if k != "ALL" else ["selected"]
        methods += ["oracle"]
        s = summ[(summ.kernel == k) & (summ.split == "all")].set_index("method")
        methods = [m for m in methods if m in s.index]
        y = np.arange(len(methods))[::-1]
        vals = s.loc[methods, "geomean_speedup"].values
        lo = vals - s.loc[methods, "speedup_ci_lo"].values
        hi = s.loc[methods, "speedup_ci_hi"].values - vals
        cols = [GRAY if m in ("oracle", "default", "random") else (C[1] if m in ("best-static", "nn-lookup") else C[0])
                for m in methods]
        ax.barh(y, vals, color=cols, height=0.62, xerr=[lo, hi], error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
        for yi, v, h in zip(y, vals, hi):
            ax.text(v + h + 0.03 * max(vals), yi, f"{v:.2f}x", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels([pretty(m, k if k != "ALL" else None) for m in methods], fontsize=8.5)
        ax.axvline(1.0, color=INK2, lw=0.8)
        ax.set_title("All kernels (pooled)" if k == "ALL" else k)
        ax.set_xlabel("speedup vs default (geo-mean)")
        ax.set_xlim(0, max(vals + hi) * 1.3)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "speedup_vs_default.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 2. CDF of slowdown vs oracle
def fig_cdf():
    fig, axes = plt.subplots(1, len(kernels), figsize=(3.2 * len(kernels), 3.0), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), kernels):
        methods = ["default", "best-static", "nn-lookup", "ridge-raw-abs", final[k]]
        for i, m in enumerate(dict.fromkeys(methods)):
            x = np.sort(np.exp(pw[(pw.kernel == k) & (pw.method == m)].log_slow.values))
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=C[i], lw=1.6, label=pretty(m, k))
        ax.axvline(1.05, color=GRAY, lw=0.8, ls="--")
        ax.axhline(0.8, color=GRAY, lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(1.0, None)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}x" if f"{v:g}"[0] in "25" else ""))
        ax.set_title(k)
        ax.set_xlabel("slowdown vs best config (log)")
    np.atleast_1d(axes)[0].set_ylabel("fraction of test workloads")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, ["Default config", "Best static config", "Nearest-workload lookup", "Ridge (proposal baseline)",
                   "Selected ML model"], loc="lower center", ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, "slowdown_cdf.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 3. learning curves
def fig_learning():
    fig, axes = plt.subplots(1, len(kernels), figsize=(3.2 * len(kernels), 3.0), sharey=False)
    for ax, k in zip(np.atleast_1d(axes), kernels):
        g = lc[lc.kernel == k]
        order = [final[k], "ridge-raw-abs", "nn-lookup", "best-static"]
        for i, m in enumerate(dict.fromkeys(order)):
            s = g[g.method == m].groupby("n_train").mean_log_slow.agg(["mean", "std"]).reset_index()
            pct = 100 * np.exp(-s["mean"])
            ax.plot(s.n_train, pct, marker="o", ms=4, lw=1.6, color=C[i],
                    label="Selected ML model" if m == final[k] else pretty(m))
        ax.set_xscale("log")
        ax.set_title(k)
        ax.set_xlabel("# training workloads")
    for ax in axes[::2]:
        ax.set_ylabel("% of oracle performance (test)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIG, "learning_curve.png"))
    plt.close(fig)


def fig_budget():
    bd = pd.read_csv(os.path.join(RES, "budget_curve.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.6), sharey=False)
    axes = axes.ravel()
    for ax, k in zip(axes, kernels):
        g = bd[bd.kernel == k]
        labels = {"model-partial": "ML model (partial sweeps)", "nn-lookup-partial": "Lookup (partial sweeps)",
                  "nn-lookup-full": "Lookup (full sweeps, fewer workloads)", "best-static-partial": "Best static config"}
        for i, m in enumerate(labels):
            s = g[g.method == m].groupby("cfg_frac").mean_log_slow.mean()
            ax.plot(100 * s.index, 100 * np.exp(-s.values), marker="o", ms=4, lw=1.6, color=C[i],
                    ls="--" if m == "nn-lookup-full" else "-", label=labels[m])
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 25, 50, 100], ["5", "10", "25", "50", "100"])
        ax.set_title(k)
        ax.set_xlabel("measurement budget (% of full sweep)")
    for ax in axes[::2]:
        ax.set_ylabel("% of oracle performance (test)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIG, "budget_curve.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 4. design-choice heatmap (validation)
def fig_variants():
    piv = cv.pivot(index="variant", columns="kernel", values="cv_pct_of_oracle")[kernels]
    order = [v for v in ["ridge-raw-abs", "ridge-raw-rel", "ridge-eng-abs", "ridge-eng-rel", "ridge_poly-eng-abs",
                         "ridge_poly-eng-rel", "hgb-raw-abs", "hgb-raw-rel", "hgb-eng-abs", "hgb-eng-rel",
                         "mlp-eng-abs", "mlp-eng-rel"] if v in piv.index]
    piv = piv.loc[order]
    fig, ax = plt.subplots(figsize=(1.3 * len(kernels) + 2.2, 0.32 * len(order) + 1.0))
    im = ax.imshow(piv.values, cmap="Blues", vmin=max(50, np.nanmin(piv.values) - 2), vmax=100, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.5 * (100 + max(50, np.nanmin(piv.values) - 2)) + 10 else INK)
    ax.set_xticks(range(len(kernels)), kernels)
    ax.set_yticks(range(len(order)), order)
    ax.grid(False)
    ax.set_title("Validation (5-fold grouped CV): % of oracle performance")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "design_choices_cv.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 5. softmax landscape (why ML)
def fig_landscape():
    k = "softmax" if "softmax" in kernels else kernels[0]
    tr = load(k, ["train"])
    best = tr.loc[tr.groupby("wid").lat.idxmin()]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))
    ax = axes[0]
    names = STRAT_NAMES[k]
    for s in range(len(names)):
        b = best[best.strat == s]
        ax.scatter(b.b, b.a, s=14, color=C[s], label=f"{names[s]} ({len(b)})", edgecolor="white", lw=0.4)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("cols" if k != "reduce" else "stride")
    ax.set_ylabel("rows" if k != "reduce" else "n")
    ax.set_title(f"{k}: fastest strategy per training workload")
    ax.legend(fontsize=7.5, loc="upper right")
    ax = axes[1]
    sp = best.lat_default / best.lat
    ax.hist(sp, bins=np.logspace(0, np.log10(max(sp.max(), 1.01) * 1.05), 30), color=C[0], edgecolor="white", lw=0.5)
    ax.set_xscale("log")
    ax.set_xlabel("best / default speedup")
    ax.set_ylabel("# training workloads")
    ax.set_title(f"{k}: headroom over the default config")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"landscape_{k}.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 6. input/output examples
def fig_examples():
    pr = pd.read_csv(os.path.join(RES, "test_predictions.csv"))
    k = "softmax" if "softmax" in kernels else kernels[0]
    p = pr[pr.kernel == k]
    w = p.drop_duplicates("wid")
    # choose 3 contrasting workloads: skinny-wide, square-ish, tall-narrow
    ratio = np.log2(w.a / w.b)
    picks = [w.loc[ratio.idxmin()].wid, w.loc[(ratio - 0).abs().idxmin()].wid, w.loc[ratio.idxmax()].wid]
    cfg = configs(k).set_index("cid")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=False)
    for ax, wid in zip(axes, picks):
        s = p[p.wid == wid].copy()
        s["meas"] = s.lat / s.lat_default
        s["pred"] = np.exp(s.pred_final - s.pred_final[s.cid == configs(k).query("is_default==1").cid.iloc[0]].iloc[0]) \
            if final[k].endswith("abs") else np.exp(s.pred_final)
        ax.scatter(s.meas, s.pred, s=14, color=C[0], edgecolor="white", lw=0.4)
        lim = [min(s.meas.min(), s.pred.min()) * 0.8, max(s.meas.max(), s.pred.max()) * 1.2]
        ax.plot(lim, lim, color=GRAY, lw=0.8, ls="--")
        best = s.loc[s.lat.idxmin()]
        pick = s.loc[s.pred_final.idxmin()]
        ax.scatter([pick.meas], [pick.pred], s=60, facecolor="none", edgecolor=C[1], lw=1.6, label="model's pick")
        ax.scatter([best.meas], [best.pred], marker="x", s=40, color=INK, lw=1.2, label="true best")
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("measured latency / default")
        ax.set_title(f"rows={best.a}, cols={best.b}\npick: {config_label(k, cfg.loc[int(pick.cid)])}", fontsize=8)
        ax.text(0.03, 0.97, f"pick is {pick.lat / best.lat:.3f}x best\n{best.lat_default / pick.lat:.2f}x faster than default",
                transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
    axes[0].set_ylabel("predicted latency / default")
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"examples_{k}.png"))
    plt.close(fig)


# ---------------------------------------------------------------- tables
def tables():
    lines = []
    cols = ["method", "n", "geomean_speedup", "speedup_ci_lo", "speedup_ci_hi", "pct_of_oracle", "within5", "within10",
            "top1", "worst_slowdown"]
    for k in kernels + ["ALL"]:
        s = summ[(summ.kernel == k) & (summ.split == "all")][cols].copy()
        order = ["oracle", "default", "random", "best-static", "nn-lookup"] + sorted(
            m for m in s.method if m not in ("oracle", "default", "random", "best-static", "nn-lookup"))
        s = s.set_index("method").loc[[m for m in order if m in set(s.method)]].reset_index()
        lines.append(f"\n### {k}\n")
        lines.append("| method | n | geo-mean speedup vs default [95% CI] | % of oracle | within 5% | within 10% | top-1 | worst slowdown |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in s.itertuples():
            star = " **(selected)**" if k in final and r.method == final[k] else ""
            lines.append(f"| {r.method}{star} | {r.n} | {r.geomean_speedup:.3f} [{r.speedup_ci_lo:.3f}, {r.speedup_ci_hi:.3f}] | "
                         f"{r.pct_of_oracle:.1f} | {r.within5:.1f}% | {r.within10:.1f}% | {r.top1:.1f}% | {r.worst_slowdown:.2f}x |")
    # by split for the selected model + baselines
    lines.append("\n### By test subset (% of oracle performance / % within 5% of best)\n")
    lines.append("| kernel | subset | n | default | best-static | nn-lookup | ridge-raw-abs | selected |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for k in kernels:
        for sp in ["test_in", "test_stride", "test_ood"]:
            s = summ[(summ.kernel == k) & (summ.split == sp)].set_index("method")
            if s.empty:
                continue
            cell = lambda m: f"{s.loc[m, 'pct_of_oracle']:.1f} / {s.loc[m, 'within5']:.0f}%" if m in s.index else "-"
            lines.append(f"| {k} | {sp} | {int(s.n.iloc[0])} | {cell('default')} | {cell('best-static')} | "
                         f"{cell('nn-lookup')} | {cell('ridge-raw-abs')} | {cell(final[k])} |")
    open(os.path.join(RES, "tables.md"), "w").write("\n".join(lines) + "\n")


for f in (fig_speedup, fig_cdf, fig_learning, fig_budget, fig_variants, fig_landscape, fig_examples, tables):
    try:
        f()
        print("ok", f.__name__)
    except Exception as e:  # keep going so one failing figure doesn't block the rest
        import traceback
        traceback.print_exc()
        print("FAILED", f.__name__, e)
