"""Loading measured latencies and building model features."""
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.environ.get("KT_DATA", os.path.join(ROOT, "data"))
RAW = os.path.join(DATA, "raw")
KERNELS = ["reduce", "transpose", "matmul", "softmax"]
TEST_SPLITS = ["test_in", "test_stride", "test_ood"]
WORKLOAD_COLS = {"reduce": ["n", "stride"], "transpose": ["rows", "cols"], "matmul": ["M", "N", "K"],
                 "softmax": ["rows", "cols"]}
CONFIG_NAMES = {"reduce": ["TG", "EPT", "ACCESS"], "transpose": ["P1", "P2", "PAD"],
                "matmul": ["P1", "P2", "PAD"], "softmax": ["TG", "LPR", "-"]}
STRAT_NAMES = {"reduce": ["tree", "simd+tg", "simd+atomic"], "transpose": ["naive-rd", "naive-wr", "tiled"],
               "matmul": ["naive", "tiled"], "softmax": ["thread/row", "lanes/row", "tg/row"]}


def configs(kernel):
    return pd.read_csv(os.path.join(DATA, f"configs_{kernel}.csv"))


def default_cid(kernel):
    c = configs(kernel)
    return int(c.loc[c.is_default == 1, "cid"].iloc[0])


def config_label(kernel, row):
    s = STRAT_NAMES[kernel][int(row.strat)]
    n = CONFIG_NAMES[kernel]
    if kernel == "reduce":
        return f"{s} TG={row.p1} EPT={row.p2} {'blocked' if row.p3 == 0 else 'interleaved'}"
    if kernel == "softmax":
        return f"{s} TG={row.p1}" + (f" LPR={row.p2}" if row.strat == 1 else "")
    if kernel == "matmul" and row.strat == 1:
        return f"{s} TS={row.p1} WPT={row.p2} pad={row.p3}"
    if kernel == "transpose" and row.strat == 2:
        return f"{s} tile={row.p1} BY={row.p2} pad={row.p3}"
    return f"{s} {row.p1}x{row.p2}"


def load_latency(kernel, split, tag=""):
    """Median latency (us) per (workload, config); None if the file does not exist."""
    path = os.path.join(RAW, f"{kernel}_{split}{tag}.csv")
    done_path = os.path.join(RAW, f"{kernel}_{split}{tag}.done")
    if not os.path.exists(path) or not os.path.exists(done_path):
        return None
    done = {int(x) for x in open(done_path).read().split()}
    r = pd.read_csv(path, names=["wid", "cid", "rep", "time_us", "k", "ok"])
    r = r[(r.rep >= 0) & (r.time_us > 0) & (r.ok > 0) & r.wid.isin(done)]
    g = r.groupby(["wid", "cid"]).time_us
    out = pd.DataFrame({"lat": g.median(), "cv": g.std() / g.mean(), "nrep": g.size()}).reset_index()
    return out


def load(kernel, splits, tag=""):
    cfg = configs(kernel)
    frames = []
    for s in splits:
        wp = os.path.join(DATA, f"workloads_{kernel}_{s}.csv")
        if not os.path.exists(wp):
            continue
        lat = load_latency(kernel, s, tag)
        if lat is None or lat.empty:
            continue
        frames.append(lat.merge(pd.read_csv(wp), on="wid"))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True).merge(cfg, on="cid")
    # keep workloads that have the default config measured (needed for speedup / relative target)
    d = default_cid(kernel)
    dl = df[df.cid == d].set_index("wid").lat.rename("lat_default")
    df = df.merge(dl, left_on="wid", right_index=True, how="inner")
    df["lat_best"] = df.groupby("wid").lat.transform("min")
    df["log_lat"] = np.log(df.lat)
    df["log_rel"] = np.log(df.lat / df.lat_default)
    return df


def _l2(x):
    return np.log2(np.maximum(np.asarray(x, dtype=float), 1e-9))


def make_features(df, kernel, engineered=True):
    """Raw features: workload sizes (log2) + configuration knobs (one-hot strategy, log2 sizes).
    Engineered features add analytically derived launch-geometry quantities."""
    a, b, c = df.a.values.astype(float), df.b.values.astype(float), df.c.values.astype(float)
    strat, p1, p2, p3 = df.strat.values, df.p1.values.astype(float), df.p2.values.astype(float), df.p3.values
    X = {}
    nstrat = len(STRAT_NAMES[kernel])
    for s in range(nstrat):
        X[f"strat_{s}"] = (strat == s).astype(float)
    X["log2_p1"], X["log2_p2"], X["p3"] = _l2(p1), _l2(p2), p3.astype(float)
    if kernel == "reduce":
        X["log2_n"], X["stride"], X["log2_stride"] = _l2(a), b, _l2(b)
    elif kernel in ("transpose", "softmax"):
        X["log2_rows"], X["log2_cols"] = _l2(a), _l2(b)
    else:
        X["log2_M"], X["log2_N"], X["log2_K"] = _l2(a), _l2(b), _l2(c)
    if not engineered:
        return pd.DataFrame(X)

    if kernel == "reduce":
        n, stride, tg, ept, acc = a, b, p1, p2, p3
        groups = np.ceil(n / (tg * ept))
        X["log2_groups"] = _l2(groups)
        X["log2_threads"] = _l2(groups * tg)
        X["tail_waste"] = groups * tg * ept / n - 1
        X["log2_atomics"] = _l2(np.where(strat == 2, groups * tg / 32, groups))
        X["log2_bytes"] = _l2(n * stride * 4)
        X["log2_neighbor_dist"] = _l2(np.where(acc == 0, stride * ept, stride))  # coalescing proxy
        X["log2_elems_per_group"] = _l2(tg * ept)
    elif kernel == "transpose":
        rows, cols, x, y = a, b, p1, p2
        naive0 = strat == 0
        naive1 = strat == 1
        tiled = strat == 2
        gx = np.where(naive0, np.ceil(cols / x), np.where(naive1, np.ceil(rows / x), np.ceil(cols / x)))
        gy = np.where(naive0, np.ceil(rows / y), np.where(naive1, np.ceil(cols / y), np.ceil(rows / x)))
        covered = np.where(tiled, gx * gy * x * x, gx * gy * x * y)
        X["log2_groups"] = _l2(gx * gy)
        X["log2_tg_threads"] = _l2(x * y)
        X["waste"] = covered / (rows * cols) - 1
        X["elems_per_thread"] = np.where(tiled, x / y, 1.0)
        X["log2_elems"] = _l2(rows * cols)
        X["log2_aspect"] = _l2(rows / cols)
        X["smem_bytes"] = np.where(tiled, x * (x + p3) * 4, 0.0)
        X["rows_mod32"] = (rows % 32 == 0).astype(float)
        X["cols_mod32"] = (cols % 32 == 0).astype(float)
    elif kernel == "matmul":
        M, N, K = a, b, c
        naive = strat == 0
        ts, wpt = p1, p2
        gx = np.where(naive, np.ceil(N / p1), np.ceil(N / ts))
        gy = np.where(naive, np.ceil(M / p2), np.ceil(M / ts))
        tile_w = np.where(naive, p1, ts)
        tile_h = np.where(naive, p2, ts)
        X["log2_groups"] = _l2(gx * gy)
        X["log2_tg_threads"] = _l2(np.where(naive, p1 * p2, ts * ts / wpt))
        X["waste"] = gx * gy * tile_w * tile_h / (M * N) - 1
        X["outputs_per_thread"] = np.where(naive, 1.0, wpt)
        X["log2_k_iters"] = _l2(np.where(naive, K, np.ceil(K / ts)))
        X["k_waste"] = np.where(naive, 0.0, np.ceil(K / ts) * ts / K - 1)
        X["log2_flops"] = _l2(2 * M * N * K)
        X["log2_out"] = _l2(M * N)
        X["smem_bytes"] = np.where(naive, 0.0, 2 * ts * (ts + p3) * 4)
        # global loads per output element: naive reads 2K; tiled reads 2K/TS (A tile reuse x B tile reuse)
        X["log2_loads_per_out"] = _l2(np.where(naive, 2 * K, 2 * K / ts))
    elif kernel == "softmax":
        rows, cols, tg = a, b, p1
        tpr = np.where(strat == 0, 1.0, np.where(strat == 1, p2, tg))  # threads per row
        X["log2_tpr"] = _l2(tpr)
        X["log2_elems_per_thread"] = _l2(cols / tpr)
        X["idle_frac"] = np.maximum(0, tpr - cols) / tpr
        X["log2_total_threads"] = _l2(rows * tpr)
        X["log2_groups"] = _l2(np.where(strat == 2, rows, np.ceil(rows * tpr / tg)))
        X["log2_rows_per_group"] = _l2(np.where(strat == 2, 1.0, tg / tpr))
        X["log2_elems"] = _l2(rows * cols)
        X["row_stride_uncoalesced"] = (strat == 0).astype(float) * _l2(cols)
    return pd.DataFrame(X)
