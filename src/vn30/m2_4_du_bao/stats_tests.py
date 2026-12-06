"""Diebold–Mariano (Newey–West + HLN), McNemar cho DA, kiểm định nhị thức DA so với 50%."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

PAIRS = [("BiLSTM", "BASE"), ("BiLSTM", "LSTM"), ("BiLSTM", "LSTM_matched"), ("BiLSTM", "RNN"),
         ("BiLSTM", "ARIMA"), ("BiLSTM", "Naive"), ("BASE", "Naive"), ("LSTM", "Naive"), ("LSTM_matched", "Naive"),
         ("RNN", "Naive"), ("ARIMA", "Naive"), ("LSTM", "LSTM_matched"),
         # Baseline học máy (bước 1b/3b): BASE là BiLSTM của bước cùng bộ đặc trưng
         ("LightGBM", "Naive"), ("RandomForest", "Naive"), ("LightGBM", "BASE"), ("RandomForest", "BASE"),
         ("LightGBM", "RandomForest")]


def _p_t(stat, df):
    try:
        from scipy import stats
        return float(2 * stats.t.sf(abs(stat), df))
    except ImportError:
        return float(math.erfc(abs(stat) / math.sqrt(2)))


def _p_binom(k, n):
    if n == 0:
        return np.nan
    try:
        from scipy.stats import binomtest
        return float(binomtest(int(k), int(n), 0.5).pvalue)
    except ImportError:
        z = max(abs(k - n / 2) - 0.5, 0) / math.sqrt(n / 4)
        return float(math.erfc(z / math.sqrt(2)))


def diebold_mariano(loss_a, loss_b, lag=None) -> dict:
    """d = loss_a − loss_b; DM_stat < 0 nghĩa là A có sai số nhỏ hơn. h = 1, nhân Bartlett."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    T = len(d)
    if lag is None:
        lag = int(np.floor(4 * (T / 100) ** (2 / 9)))
    dc = d - d.mean()
    s = dc @ dc / T
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / T
    if s <= 0:
        return {"DM_stat": np.nan, "p_value": np.nan, "mean_diff": float(d.mean()), "lag": lag}
    stat = d.mean() / math.sqrt(s / T) * math.sqrt((T - 1) / T)   # hiệu chỉnh Harvey–Leybourne–Newbold
    return {"DM_stat": float(stat), "p_value": _p_t(stat, T - 1), "mean_diff": float(d.mean()), "lag": lag}


def _model_arrays(rec_test: pd.DataFrame):
    arr, ref_dates = {}, None
    for m, g in rec_test.groupby("model"):
        mats = {}
        for s in sorted(g["seed"].unique()):
            gs = g[g["seed"] == s].sort_values("Date")
            if ref_dates is None:
                ref_dates = gs["Date"].to_numpy()
            if not np.array_equal(gs["Date"].to_numpy(), ref_dates):
                raise RuntimeError(f"{m} seed {s} không được chấm trên cùng tập nến.")
            act, pred, prev = (gs[c].to_numpy(float) for c in ("actual_close", "pred_close", "prev_close"))
            move = act - prev
            mask = np.abs(move) > 1e-9
            mats[s] = {"abs": np.abs(pred - act), "sq": (pred - act) ** 2,
                       "correct": np.sign(pred[mask] - prev[mask]) == np.sign(move[mask])}
        arr[m] = mats
    return arr


def _seed_pairs(sa, sb):
    if len(sa) > 1 and len(sb) > 1:
        return [(s, s) for s in sorted(set(sa) & set(sb))]
    return [(a, b) for a in sa for b in sb]


def run_all(rec_test: pd.DataFrame, alpha: float):
    arr = _model_arrays(rec_test)
    dm_rows, mc_rows, bi_rows = [], [], []
    for a, b in PAIRS:
        if a not in arr or b not in arr:
            continue
        sa, sb = sorted(arr[a]), sorted(arr[b])
        for loss in ("abs", "sq"):
            la = np.mean([arr[a][s][loss] for s in sa], axis=0)   # sai số trung bình qua seed, từng nến
            lb = np.mean([arr[b][s][loss] for s in sb], axis=0)
            r = diebold_mariano(la, lb)
            per = [diebold_mariano(arr[a][x][loss], arr[b][y][loss]) for x, y in _seed_pairs(sa, sb)]
            dm_rows.append({"A": a, "B": b, "loss": "|e| (MAE)" if loss == "abs" else "e^2 (MSE)", **r,
                            "A_tot_hon_co_y_nghia": bool(r["p_value"] < alpha and r["mean_diff"] < 0),
                            "so_cap_seed": len(per),
                            "so_cap_seed_A_tot_hon_p<alpha": int(sum(p["p_value"] < alpha and p["mean_diff"] < 0
                                                                     for p in per))})
        if "Naive" in (a, b):
            continue
        pvals, diffs, bs, cs = [], [], [], []
        for x, y in _seed_pairs(sa, sb):
            ca, cb = arr[a][x]["correct"], arr[b][y]["correct"]
            b_, c_ = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
            pvals.append(_p_binom(min(b_, c_), b_ + c_))
            diffs.append((ca.mean() - cb.mean()) * 100)
            bs.append(b_)
            cs.append(c_)
        mc_rows.append({"A": a, "B": b, "so_cap_seed": len(pvals), "DA_A_tru_DA_B_TB": float(np.mean(diffs)),
                        "A_dung_B_sai_TB": float(np.mean(bs)), "A_sai_B_dung_TB": float(np.mean(cs)),
                        "p_McNemar_trung_vi": float(np.median(pvals)),
                        "so_cap_p<alpha": int(sum(p < alpha for p in pvals))})
    for m, mats in arr.items():
        if m == "Naive":
            continue
        ps = [_p_binom(int(v["correct"].sum()), len(v["correct"])) for v in mats.values()]
        das = [v["correct"].mean() * 100 for v in mats.values()]
        bi_rows.append({"model": m, "so_seed": len(ps), "DA_TB": float(np.mean(das)),
                        "p_nhi_thuc_trung_vi": float(np.median(ps)), "so_seed_p<alpha": int(sum(p < alpha for p in ps)),
                        "so_seed_DA>50": int(sum(d > 50 for d in das))})
    return pd.DataFrame(dm_rows), pd.DataFrame(mc_rows), pd.DataFrame(bi_rows)
