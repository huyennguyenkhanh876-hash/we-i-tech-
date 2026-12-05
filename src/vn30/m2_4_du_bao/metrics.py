"""MAE, RMSE, MAPE, DA; tổng hợp trung bình ± độ lệch chuẩn qua seed."""
from __future__ import annotations

import numpy as np
import pandas as pd

from vn30.m2_4_du_bao.models import DETERMINISTIC, REPORT_ORDER


def compute_metrics(actual, pred, prev, has_direction: bool = True) -> dict:
    actual, pred, prev = (np.asarray(a, float) for a in (actual, pred, prev))
    err = pred - actual
    move = actual - prev
    mask = np.abs(move) > 1e-9          # bỏ các nến giá không đổi khi tính DA
    if has_direction and mask.any():
        da = float(np.mean(np.sign(pred[mask] - prev[mask]) == np.sign(move[mask])) * 100)
    else:
        da = np.nan                      # Naive luôn dự báo "không đổi" nên không có DA
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAPE": float(np.mean(np.abs(err / actual)) * 100), "DA": da,
            "n_candles": int(len(actual)), "n_moves": int(mask.sum())}


def per_seed_metrics(rec: pd.DataFrame, split: str) -> pd.DataFrame:
    rows = []
    for (m, s), g in rec[rec["split"] == split].groupby(["model", "seed"], sort=False):
        g = g.sort_values("Date")
        rows.append({"model": m, "seed": s, **compute_metrics(g["actual_close"], g["pred_close"], g["prev_close"],
                                                              has_direction=(m != "Naive"))})
    return pd.DataFrame(rows)


def summarize(ps: pd.DataFrame) -> pd.DataFrame:
    """Trung bình ± độ lệch chuẩn của CHỈ SỐ qua seed (không lấy trung bình dự báo)."""
    rows = []
    for m in REPORT_ORDER:
        g = ps[ps["model"] == m]
        if g.empty:
            continue
        r = {"model": m, "n_seeds": 0 if m in DETERMINISTIC else int(g["seed"].nunique()),
             "n_candles": int(g["n_candles"].iloc[0])}
        for k in ["MAE", "RMSE", "MAPE", "DA"]:
            r[f"{k}_mean"] = float(g[k].mean())
            r[f"{k}_std"] = float(g[k].std(ddof=1)) if len(g) > 1 else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    naive = out.loc[out["model"] == "Naive", "MAE_mean"]
    if len(naive):
        out["dMAE_vs_Naive_pct"] = (naive.iloc[0] - out["MAE_mean"]) / naive.iloc[0] * 100
    return out
