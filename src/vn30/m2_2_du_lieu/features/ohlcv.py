"""Bước 1: 5 đặc trưng OHLCV dạng tương đối.

Giá tham chiếu là Close của nến liền trước CÙNG NGÀY; với nến đầu phiên, tham chiếu là Open của chính nó
(không dùng giá của ngày trước, đúng quy tắc không vượt qua ngày).
"""
from __future__ import annotations

import numpy as np

VERSION = "ohlcv_logret_v1"
COLUMNS = ["r_open", "r_high", "r_low", "r_close", "log_volume"]


def build(df, cfg=None, data_dir=None):
    o, h, l, c = (df[k].to_numpy(float) for k in ["Open", "High", "Low", "Close"])
    v = df["Volume"].to_numpy(float)
    prev_c = np.r_[np.nan, c[:-1]]
    ref = np.where(df["pos"].to_numpy() == 0, o, prev_c)
    X = np.column_stack([
        np.log(o / ref), np.log(h / ref), np.log(l / ref), np.log(c / ref), np.log1p(np.maximum(v, 0)),
    ])
    return X, COLUMNS
