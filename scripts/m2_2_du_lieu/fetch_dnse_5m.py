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
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
URL = "https://services.entrade.com.vn/chart-api/v2/ohlcs/{kind}?from={a}&to={b}&symbol={sym}&resolution=5"
SERIES = {"VN30": "index", "VN30F1M": "derivative"}


def fetch(sym: str, start: str, end: str, chunk_days: int = 20) -> pd.DataFrame:
    kind = SERIES[sym]
    t0 = pd.Timestamp(start, tz="Asia/Ho_Chi_Minh")
    t_end = pd.Timestamp(end, tz="Asia/Ho_Chi_Minh")
    frames = []
    while t0 < t_end:
        t1 = min(t0 + pd.Timedelta(days=chunk_days), t_end)
        url = URL.format(kind=kind, a=int(t0.timestamp()), b=int(t1.timestamp()), sym=sym)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            js = json.loads(r.read().decode("utf-8"))
        if js.get("t"):
            cols = {"t": "t", "o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"}
            f = pd.DataFrame({v: js[k] for k, v in cols.items() if k in js})
            if "oi" in js:
                f["OpenInterest"] = js["oi"]
            frames.append(f)
        t0 = t1
        time.sleep(0.3)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).drop_duplicates("t").sort_values("t")
    df["Date"] = (pd.to_datetime(df.pop("t"), unit="s", utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
                  .dt.tz_localize(None))
    return df[["Date"] + [c for c in df.columns if c != "Date"]].reset_index(drop=True)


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
