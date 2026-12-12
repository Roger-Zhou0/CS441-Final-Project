"""Resumable driver around the Metal harness.

usage: python scripts/run_bench.py <kernel> <split> [--reps 5] [--min-ms 1.5] [--chunk 10] [--limit N]

Raw timings are appended to data/raw/<kernel>_<split>.csv (columns wid,cid,rep,time_us,k,ok).
Completed workload ids are recorded in data/raw/<kernel>_<split>.done so the run can be
interrupted and resumed; rows of a partially finished chunk are discarded on resume.
"""
import argparse
import os
import subprocess
import sys
import time

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
HARNESS = os.path.join(ROOT, "harness", "harness")

ap = argparse.ArgumentParser()
ap.add_argument("kernel")
ap.add_argument("split")
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--min-ms", type=float, default=1.5)
ap.add_argument("--chunk", type=int, default=10)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--configs", default=None, help="optional alternative configs csv")
ap.add_argument("--tag", default="", help="suffix for output file names")
args = ap.parse_args()

os.makedirs(RAW, exist_ok=True)
tag = f"{args.kernel}_{args.split}{args.tag}"
raw_path, done_path = os.path.join(RAW, f"{tag}.csv"), os.path.join(RAW, f"{tag}.done")
tmp_dir = os.path.join(RAW, "tmp"); os.makedirs(tmp_dir, exist_ok=True)

wl = pd.read_csv(os.path.join(DATA, f"workloads_{args.kernel}_{args.split}.csv"))
if args.limit:
    wl = wl.head(args.limit)
cfg_path = args.configs or os.path.join(DATA, f"configs_{args.kernel}.csv")
cfg = pd.read_csv(cfg_path)
cfg_tmp = os.path.join(tmp_dir, f"{tag}_configs.csv")
cfg[["cid", "strat", "p1", "p2", "p3"]].to_csv(cfg_tmp, index=False)

done = set()
if os.path.exists(done_path):
    done = {int(x) for x in open(done_path).read().split()}
# drop rows from an interrupted chunk
if os.path.exists(raw_path) and os.path.getsize(raw_path) > 0:
    raw = pd.read_csv(raw_path, names=["wid", "cid", "rep", "time_us", "k", "ok"])
    keep = raw[raw.wid.isin(done)]
    if len(keep) != len(raw):
        keep.to_csv(raw_path, index=False, header=False)
        print(f"discarded {len(raw) - len(keep)} rows from incomplete chunk")

todo = wl[~wl.wid.isin(done)]
print(f"{tag}: {len(done)} done, {len(todo)} to go, {len(cfg)} configs", flush=True)
t0 = time.time()
for i in range(0, len(todo), args.chunk):
    chunk = todo.iloc[i:i + args.chunk]
    wtmp = os.path.join(tmp_dir, f"{tag}_wl.csv")
    chunk[["wid", "a", "b", "c"]].to_csv(wtmp, index=False)
    src = os.path.join(ROOT, "kernels", f"{args.kernel}.metal")
    r = subprocess.run([HARNESS, args.kernel, src, wtmp, cfg_tmp, raw_path, str(args.reps), str(args.min_ms),
                        str(int(chunk.wid.iloc[0]))], stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        print(r.stderr[-2000:], file=sys.stderr)
        sys.exit(f"harness failed on chunk starting wid {chunk.wid.iloc[0]}")
    with open(done_path, "a") as f:
        f.write(" ".join(str(w) for w in chunk.wid) + "\n")
    n_done = i + len(chunk)
    el = time.time() - t0
    print(f"{tag}: {n_done}/{len(todo)} workloads, {el/60:.1f} min elapsed, "
          f"ETA {el / n_done * (len(todo) - n_done) / 60:.1f} min", flush=True)
