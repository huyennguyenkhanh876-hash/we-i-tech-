#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Nối file Phase2 (03/01/2023–29/05/2026) với dữ liệu DNSE tải thêm (từ 01/06/2026) cho bước 5.

- Đoạn trùng (04–05/2026) được dùng để kiểm tra hai nguồn khớp nhau (Close/Volume phải trùng); nếu không khớp thì dừng.
- Phần nối thêm chỉ lấy các nến SAU ngày cuối của file Phase2; file gốc không bị sửa.
- VN30F1M từ DNSE không có OpenInterest: cột này để trống ở phần nối thêm (bước 5 không dùng đặc trưng OI).

    .venv\\Scripts\\python.exe scripts\\m2_2_du_lieu\\build_extended_data.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RAW, OUT = REPO / "data" / "raw", REPO / "data" / "processed"
PAIRS = {
    "spot": ("VN30_Spot_5m_Phase2_2023_2026.csv", "VN30_5m_DNSE_{tag}.csv", "VN30_Spot_5m_2023_2026_ext.csv"),
    "futures": ("VN30F1M_5m_Phase2_2023_2026.csv", "VN30F1M_5m_DNSE_{tag}.csv", "VN30F1M_5m_2023_2026_ext.csv"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2026-04-01_2026-12-05", help="phần <từ>_<đến> trong tên file DNSE")
    a = ap.parse_args()
    for name, (old_f, new_f, out_f) in PAIRS.items():
        old = pd.read_csv(RAW / old_f, parse_dates=["Date"])
        new = pd.read_csv(RAW / new_f.format(tag=a.tag), parse_dates=["Date"])
        last = old["Date"].max()
        ov = old.merge(new, on="Date", suffixes=("_old", "_new"))
        if len(ov) < 100:
            raise SystemExit(f"{name}: đoạn trùng quá ngắn ({len(ov)} nến), không kiểm tra được hai nguồn.")
        for c in ("Close", "Volume"):
            ok = np.isclose(ov[f"{c}_old"], ov[f"{c}_new"]).mean()
            if ok < 0.999:
                raise SystemExit(f"{name}: cột {c} chỉ khớp {ok:.2%} trên đoạn trùng; hai nguồn khác nhau.")
        add = new[new["Date"] > last].copy()
        for c in old.columns:
            if c not in add.columns:
                add[c] = np.nan
        ext = pd.concat([old, add[old.columns]], ignore_index=True)
        OUT.mkdir(parents=True, exist_ok=True)
        ext.to_csv(OUT / out_f, index=False)
        print(f"{name}: trùng {len(ov):,} nến (Close/Volume khớp), nối thêm {len(add):,} nến "
              f"{add['Date'].min()} -> {add['Date'].max()}; tổng {len(ext):,} -> {OUT / out_f}")


if __name__ == "__main__":
    main()
