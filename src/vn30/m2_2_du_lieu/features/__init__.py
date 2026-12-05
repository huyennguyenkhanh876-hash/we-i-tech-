"""Các nhóm đặc trưng. Mỗi thí nghiệm chọn nhóm qua khóa `features` trong configs/eX.yaml.

Mỗi module có:
- VERSION: chuỗi đổi mỗi khi cách tính đặc trưng thay đổi (đưa vào dấu vân tay của thiết kế);
- build(df, cfg, data_dir) -> (ma trận float shape (len(df), k), danh sách k tên cột).

Quy tắc chung (bắt buộc, có kiểm tra trong tests/test_no_leakage.py):
- Dòng t chỉ được dùng thông tin đã biết khi nến t ĐÓNG. Cửa sổ dự báo nến j chỉ chứa các dòng <= j-1,
  nên dòng t được phép chứa thông tin đến hết nến t, nhưng tuyệt đối không có thông tin của nến t+1 trở đi.
- Không có NaN/inf: xử lý đoạn khởi động (warm-up) của chỉ báo ngay trong module.
- Nên đưa về dạng tương đối hoặc dừng (log-return, tỉ lệ so với Close) để Train và Test cùng phân phối.
"""
from __future__ import annotations

import numpy as np

from vn30.m2_3_tinh_cam import sentiment

from . import context, futures, ohlcv, technical

MODULES = {"ohlcv": ohlcv, "context": context, "technical": technical, "futures": futures, "sentiment": sentiment}


def feature_versions(groups) -> dict:
    return {g: MODULES[g].VERSION for g in groups}


def build_features(df, groups, cfg, data_dir):
    mats, names = [], []
    for g in groups:
        if g not in MODULES:
            raise ValueError(f"Nhóm đặc trưng '{g}' không tồn tại. Có: {list(MODULES)}")
        X, cols = MODULES[g].build(df, cfg, data_dir)
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] != len(df) or X.shape[1] != len(cols):
            raise ValueError(f"Nhóm '{g}' trả về shape {X.shape}, cần ({len(df)}, {len(cols)}).")
        if not np.isfinite(X).all():
            raise ValueError(f"Nhóm '{g}' có NaN/inf; hãy xử lý đoạn khởi động trong module.")
        mats.append(X)
        names += [f"{g}.{c}" for c in cols]
    return np.column_stack(mats), names
