#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tải nến 5 phút VN30 (chỉ số) và VN30F1M (phái sinh, hợp đồng tháng gần) từ API biểu đồ công khai của DNSE.

Dùng để nối dữ liệu sau 29/05/2026 (ngày cuối của file Phase2) làm tập Test mới chưa ai nhìn.
Ghi ra data/raw/<tên>_DNSE_<từ>_<đến>.csv cùng định dạng file Phase2 (Date là giờ BẮT ĐẦU nến, giờ Việt Nam).
File gốc trong data/raw không bị sửa.

    .venv\\Scripts\\python.exe scripts\\m2_2_du_lieu\\fetch_dnse_5m.py --start 2026-05-01 --end 2026-12-05
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vn30.m2_2_du_lieu.dnse import SERIES, fetch  # noqa: E402  (hàm tải nằm trong src để Web Demo dùng chung)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out-dir", default=str(REPO / "data" / "raw"))
    a = ap.parse_args()
    for sym in SERIES:
        df = fetch(sym, a.start, a.end)
        out = Path(a.out_dir) / f"{sym}_5m_DNSE_{a.start}_{a.end}.csv"
        df.to_csv(out, index=False)
        print(f"{sym}: {len(df):,} nến, {df['Date'].min()} -> {df['Date'].max()}, cột {list(df.columns)} -> {out}")


if __name__ == "__main__":
    main()
