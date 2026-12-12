"""Generate the configuration space and the train / test workload sets for every kernel.

Workload design (all sizes are deliberately *not* restricted to powers of two):
  train      : sizes drawn log-uniformly from the training range, training strides
  test_in    : fresh sizes from the same range (different random seed), training strides
  test_stride: (reduce only) memory strides never seen in training
  test_ood   : sizes beyond the training range (extrapolation)
"""
import itertools
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data")

DEFAULTS = {  # the "what a programmer would write first" configuration
    "reduce": dict(strat=0, p1=256, p2=1, p3=1),     # 256 threads, 1 elem/thread, tree reduction
    "transpose": dict(strat=0, p1=16, p2=16, p3=0),  # naive 16x16
    "matmul": dict(strat=1, p1=16, p2=1, p3=0),      # textbook 16x16 shared-memory tiling
    "softmax": dict(strat=2, p1=256, p2=1, p3=0),    # one 256-thread threadgroup per row
}


def configs(kernel):
    rows = []
    if kernel == "reduce":
        for tg, ept, strat, acc in itertools.product([32, 64, 128, 256, 512, 1024], [1, 2, 4, 8, 16, 32],
                                                     [0, 1, 2], [0, 1]):
            rows.append((strat, tg, ept, acc))
    elif kernel == "transpose":
        for strat in (0, 1):
            for x, y in itertools.product([4, 8, 16, 32, 64, 128, 256], [1, 2, 4, 8, 16, 32, 64]):
                if 32 <= x * y <= 1024:
                    rows.append((strat, x, y, 0))
        for tile, by, pad in itertools.product([8, 16, 32, 64], [1, 2, 4, 8, 16, 32], [0, 1]):
            if by <= tile and 32 <= tile * by <= 1024:
                rows.append((2, tile, by, pad))
    elif kernel == "matmul":
        for x, y in itertools.product([8, 16, 32, 64, 128], [1, 2, 4, 8, 16, 32]):
            if 32 <= x * y <= 1024:
                rows.append((0, x, y, 0))
        for ts, wpt, pad in itertools.product([8, 16, 32], [1, 2, 4, 8], [0, 1]):
            if wpt <= ts and ts * ts // wpt >= 8:
                rows.append((1, ts, wpt, pad))
    elif kernel == "softmax":
        tgs = [32, 64, 128, 256, 512, 1024]
        rows += [(0, tg, 1, 0) for tg in tgs]
        rows += [(1, tg, lpr, 0) for tg in tgs for lpr in (4, 8, 16, 32)]
        rows += [(2, tg, 1, 0) for tg in tgs]
    df = pd.DataFrame(rows, columns=["strat", "p1", "p2", "p3"]).drop_duplicates().reset_index(drop=True)
    df.insert(0, "cid", np.arange(len(df)))
    d = DEFAULTS[kernel]
    df["is_default"] = ((df.strat == d["strat"]) & (df.p1 == d["p1"]) & (df.p2 == d["p2"]) & (df.p3 == d["p3"])).astype(int)
    assert df.is_default.sum() == 1, kernel
    return df


def loguni(rng, lo, hi):
    return int(round(2 ** rng.uniform(np.log2(lo), np.log2(hi))))


def workloads(kernel, split, n, rng):
    out = []
    while len(out) < n:
        if kernel == "reduce":
            if split == "test_ood":
                a, b = loguni(rng, 2**24 + 1, 2**26), int(rng.choice([1, 2]))
            else:
                a = loguni(rng, 2**10, 2**24)
                b = int(rng.choice([3, 5, 6, 12, 24])) if split == "test_stride" else int(rng.choice([1, 2, 4, 8, 16, 32]))
            if a * b > 2**27:
                continue
            out.append((a, b, 0))
        elif kernel == "transpose":
            if split == "test_ood":
                a, b = loguni(rng, 32, 32768), loguni(rng, 32, 32768)
                if not (2**24 < a * b <= 2**26) and not (max(a, b) > 4096 and a * b <= 2**26):
                    continue
            else:
                a, b = loguni(rng, 32, 4096), loguni(rng, 32, 4096)
                if a * b > 2**24:
                    continue
            out.append((a, b, 0))
        elif kernel == "matmul":
            if split == "test_ood":
                dims = [loguni(rng, 32, 2048) for _ in range(3)]
                if max(dims) <= 1024 or np.prod(dims, dtype=np.int64) > 2**32:
                    continue
            else:
                dims = [loguni(rng, 32, 1024) for _ in range(3)]
            out.append(tuple(dims))
        elif kernel == "softmax":
            if split == "test_ood":
                a, b = loguni(rng, 1, 2**16), loguni(rng, 2**14, 2**17)
                if a * b > 2**26 or a * b < 2**20:
                    continue
            else:
                a, b = loguni(rng, 1, 2**16), loguni(rng, 2, 2**14)
                if a * b > 2**24 or a * b < 2**10:
                    continue
            out.append((a, b, 0))
    df = pd.DataFrame(out, columns=["a", "b", "c"])
    return df


PLAN = {  # (split, count)
    "reduce": [("train", 300), ("test_in", 60), ("test_stride", 45), ("test_ood", 45)],
    "transpose": [("train", 250), ("test_in", 60), ("test_ood", 50)],
    "matmul": [("train", 250), ("test_in", 60), ("test_ood", 40)],
    "softmax": [("train", 250), ("test_in", 60), ("test_ood", 45)],
}

if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    for ki, kernel in enumerate(PLAN):
        cf = configs(kernel)
        cf.to_csv(os.path.join(DATA, f"configs_{kernel}.csv"), index=False)
        wid0 = 0
        for si, (split, n) in enumerate(PLAN[kernel]):
            rng = np.random.default_rng(1000 * ki + si)
            wf = workloads(kernel, split, n, rng)
            wf.insert(0, "wid", np.arange(wid0, wid0 + len(wf)))
            wid0 += len(wf)
            wf["split"] = split
            wf.to_csv(os.path.join(DATA, f"workloads_{kernel}_{split}.csv"), index=False)
        print(kernel, "configs:", len(cf), "workloads:", wid0)
