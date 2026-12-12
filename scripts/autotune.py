"""The application: recommend a kernel configuration for a new workload.

usage:
  python scripts/autotune.py softmax 4096 300          # rows cols
  python scripts/autotune.py matmul 512 768 256        # M N K
  python scripts/autotune.py reduce 3000000 4          # n stride
  python scripts/autotune.py transpose 1000 3000       # rows cols
  add --measure to benchmark the top-5 predictions + default on this machine and report the real speedup.
"""
import argparse
import os
import pickle
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd

from features import ROOT, config_label, configs, make_features

ap = argparse.ArgumentParser()
ap.add_argument("kernel", choices=["reduce", "transpose", "matmul", "softmax"])
ap.add_argument("sizes", type=int, nargs="+")
ap.add_argument("--top", type=int, default=5)
ap.add_argument("--measure", action="store_true")
args = ap.parse_args()

art = pickle.load(open(os.path.join(ROOT, "models", f"{args.kernel}.pkl"), "rb"))
cfg = configs(args.kernel)
a, b, c = (args.sizes + [0, 0])[:3]
cand = cfg.assign(a=a, b=b, c=c)
t0 = time.time()
pred = art["model"].predict(make_features(cand, args.kernel, art["features"] == "eng"))
dt = (time.time() - t0) * 1e3
cand["pred"] = pred
d = art["default_cid"]
cand["pred_speedup_vs_default"] = np.exp(cand.loc[cand.cid == d, "pred"].iloc[0] - cand.pred)
top = cand.sort_values("pred").head(args.top)
print(f"model: {art['variant']}  ({len(cfg)} candidate configs scored in {dt:.1f} ms)")
print(f"default: {config_label(args.kernel, cfg.set_index('cid').loc[d])}")
for r in top.itertuples():
    print(f"  #{list(top.cid).index(r.cid) + 1}: {config_label(args.kernel, r):45s} predicted {r.pred_speedup_vs_default:.2f}x vs default")

if args.measure:
    with tempfile.TemporaryDirectory() as td:
        sel = cfg[cfg.cid.isin(list(top.cid) + [d])]
        sel[["cid", "strat", "p1", "p2", "p3"]].to_csv(f"{td}/c.csv", index=False)
        pd.DataFrame(dict(wid=[0], a=[a], b=[b], c=[c])).to_csv(f"{td}/w.csv", index=False)
        subprocess.run([os.path.join(ROOT, "harness", "harness"), args.kernel,
                        os.path.join(ROOT, "kernels", f"{args.kernel}.metal"), f"{td}/w.csv", f"{td}/c.csv",
                        f"{td}/o.csv", "7", "1.5", "0"], check=True, stderr=subprocess.DEVNULL)
        o = pd.read_csv(f"{td}/o.csv", names=["wid", "cid", "rep", "t", "k", "ok"])
        med = o[o.rep >= 0].groupby("cid").t.median()
        print(f"measured: default {med[d]:.2f} us")
        for r in top.itertuples():
            print(f"  #{list(top.cid).index(r.cid) + 1}: {med[r.cid]:.2f} us  -> {med[d] / med[r.cid]:.2f}x vs default")
