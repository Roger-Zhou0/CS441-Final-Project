"""Dataset statistics for the report -> results/data_stats.md"""
import os

import numpy as np
import pandas as pd

from features import KERNELS, RAW, ROOT, TEST_SPLITS, load

rows, noise = [], []
for k in KERNELS:
    for s in ["train"] + TEST_SPLITS:
        d = load(k, [s])
        if d is None:
            continue
        rr = load(k, [s], tag="_rerun") if s != "train" else None
        r = dict(kernel=k, split=s, workloads=d.wid.nunique(), configs=d.cid.nunique(), pairs=len(d),
                 samples=int(d.nrep.sum()), median_cv=d.cv.median(),
                 best_over_default_gm=float(np.exp(np.log(d.groupby("wid").apply(lambda g: g.lat_default.iloc[0] / g.lat.min())).mean())),
                 best_over_default_max=float(d.groupby("wid").apply(lambda g: g.lat_default.iloc[0] / g.lat.min()).max()),
                 worst_over_best_gm=float(np.exp(np.log(d.groupby("wid").apply(lambda g: g.lat.max() / g.lat.min())).mean())),
                 distinct_best=d.loc[d.groupby("wid").lat.idxmin()].cid.nunique())
        if rr is not None:
            m = d.merge(rr[["wid", "cid", "lat"]], on=["wid", "cid"], suffixes=("", "_2"))
            m["ratio"] = m.lat_2 / m.lat
            r["rerun_abs_log_diff_median"] = float(np.median(np.abs(np.log(m.ratio))))
            # oracle stability: is run-1's best config still within 5% of run-2's best?
            b1 = m.loc[m.groupby("wid").lat.idxmin()]
            best2 = m.groupby("wid").lat_2.min()
            r["oracle1_within5_on_rerun"] = float(np.mean(b1.lat_2.values <= 1.05 * best2.loc[b1.wid].values))
            r["oracle1_pct_of_oracle_rerun"] = float(100 * np.exp(-np.mean(np.log(b1.lat_2.values / best2.loc[b1.wid].values))))
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, "results", "data_stats.csv"), index=False)
tot = df[["workloads", "pairs", "samples"]].sum()
lines = ["| kernel | split | workloads | configs | (workload,config) pairs | timing samples | median CV of repeats | "
         "geo-mean best/default | max best/default | # distinct best configs |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in df.itertuples():
    lines.append(f"| {r.kernel} | {r.split} | {r.workloads} | {r.configs} | {r.pairs:,} | {r.samples:,} | {100*r.median_cv:.1f}% | "
                 f"{r.best_over_default_gm:.2f}x | {r.best_over_default_max:.1f}x | {r.distinct_best} |")
lines.append(f"| **total** | | **{tot.workloads:,}** | | **{tot.pairs:,}** | **{tot.samples:,}** | | | | |")
lines.append("\nNoise floor from the independent re-measurement of the test workloads:\n")
lines.append("| kernel | split | median abs. log-difference between runs | run-1 oracle within 5% of run-2 best | run-1 oracle % of run-2 oracle |")
lines.append("|---|---|---|---|---|")
for r in df[df.split != "train"].itertuples():
    lines.append(f"| {r.kernel} | {r.split} | {100*r.rerun_abs_log_diff_median:.1f}% | {100*r.oracle1_within5_on_rerun:.0f}% | "
                 f"{r.oracle1_pct_of_oracle_rerun:.1f} |")
open(os.path.join(ROOT, "results", "data_stats.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
