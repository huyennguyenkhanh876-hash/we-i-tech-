#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tải TOÀN BỘ lịch sử nến 5 phút mà API công khai DNSE còn giữ (để mở rộng dữ liệu về trước 2023).

Mốc sớm nhất API trả về (dò ngày 07/12/2026):
    VN30F1M (phái sinh, chuỗi nối liên tục)  từ 13/08/2018
    VN30    (chỉ số Spot)                    từ 11/05/2020
Trước các mốc này API trả về 0 nến (hợp đồng VN30F1M ra đời 10/08/2017, nhưng DNSE không lưu năm đầu).

Ghi ra data/raw/<tên>_5m_DNSE_<từ>_<đến>.csv (cùng định dạng file DNSE/Phase2: Date là giờ BẮT ĐẦU nến, giờ Việt Nam)
và một báo cáo kiểm tra data/raw/kiem_tra_DNSE_lich_su_<đến>.json. Không sửa file nào có sẵn trong data/raw hay
data/processed; không ảnh hưởng kết quả đã khóa.

    .venv\\Scripts\\python.exe scripts\\m2_2_du_lieu\\fetch_dnse_5m_history.py
    .venv\\Scripts\\python.exe scripts\\m2_2_du_lieu\\fetch_dnse_5m_history.py --end 2026-12-05
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vn30.m2_2_du_lieu.dnse import fetch  # noqa: E402

EARLIEST = {"VN30F1M": "2018-08-01", "VN30": "2020-05-01"}
PROCESSED = {"VN30F1M": "processed/VN30F1M_5m_2023_2026_ext.csv", "VN30": "processed/VN30_Spot_5m_2023_2026_ext.csv"}


def fetch_retry(sym, a, b, tries=4):
    for k in range(tries):
        try:
            return fetch(sym, a, b)
        except Exception as e:  # lỗi mạng tạm thời
            if k == tries - 1:
                raise
            print(f"  {sym} {a.date()}: {type(e).__name__}, thử lại...", flush=True)
            time.sleep(2 * (k + 1))


def fetch_all(sym, start, end):
    frames = []
    for a in pd.date_range(start, end, freq="MS"):
        b = min(a + pd.offsets.MonthBegin(1), pd.Timestamp(end))
        f = fetch_retry(sym, a, b)
        print(f"  {sym} {a:%Y-%m}: {len(f):,} nến", flush=True)
        if len(f):
            frames.append(f)
    df = pd.concat(frames, ignore_index=True).drop_duplicates("Date").sort_values("Date").reset_index(drop=True)
    return df


def third_thursday(y, m):
    d = pd.Timestamp(y, m, 1)
    return d + pd.Timedelta(days=(3 - d.weekday()) % 7 + 14)


def check(sym, df, data_dir):
    day = df.groupby(df["Date"].dt.date).size()
    rep = {"so_nen": int(len(df)), "tu": str(df["Date"].min()), "den": str(df["Date"].max()),
           "so_ngay": int(len(day)), "nen_moi_ngay_trung_vi": float(day.median()),
           "ngay_it_nen_duoi_30": [str(d) for d in day[day < 30].index],
           "dong_gia_khong_hop_le": int(((df["High"] < df[["Open", "Close"]].max(axis=1)) |
                                         (df["Low"] > df[["Open", "Close"]].min(axis=1)) | (df["Close"] <= 0)).sum())}
    # đối chiếu với dữ liệu nghiên cứu đang dùng (đoạn trùng từ 2023)
    p = data_dir / PROCESSED[sym]
    if p.exists():
        base = pd.read_csv(p, parse_dates=["Date"])
        m = base.merge(df, on="Date", suffixes=("_cu", "_moi"))
        rep["doi_chieu_processed"] = {"so_nen_trung": int(len(m)),
                                      "ty_le_Close_khop": round(float((m["Close_cu"].sub(m["Close_moi"]).abs() < 1e-6).mean()), 4) if len(m) else None}
    if sym == "VN30F1M":  # chuỗi nối liên tục: xem bước nhảy quanh ngày đáo hạn (thứ Năm tuần 3)
        d = df.copy()
        d["day"] = d["Date"].dt.normalize()
        first = d.groupby("day").first()
        last = d.groupby("day").last()
        gap = (first["Open"] / last["Close"].shift(1) - 1).dropna() * 1e4  # bps, Open đầu ngày so với Close hôm trước
        days = list(gap.index)
        exp = {third_thursday(t.year, t.month) for t in days}
        # ngày giao dịch đầu tiên SAU ngày đáo hạn: chuỗi đã chuyển sang hợp đồng tháng sau
        after_exp = [days[i] for i in range(1, len(days)) if days[i - 1] in exp]
        rep["gap_qua_dem_bps"] = {"trung_vi_tuyet_doi_moi_ngay": round(float(gap.abs().median()), 2),
                                  "trung_vi_tuyet_doi_ngay_sau_dao_han": round(float(gap.loc[after_exp].abs().median()), 2) if after_exp else None,
                                  "so_ngay_sau_dao_han": len(after_exp)}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default="2026-12-05")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    a = ap.parse_args()
    data_dir = Path(a.data_dir)
    report = {"nguon": "DNSE chart-api công khai, resolution=5", "tai_luc": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}
    for sym, start in EARLIEST.items():
        df = fetch_all(sym, start, a.end)
        s = df["Date"].min().strftime("%Y-%m-%d")
        out = data_dir / "raw" / f"{sym}_5m_DNSE_{s}_{a.end}.csv"
        if out.exists():
            raise SystemExit(f"{out} đã tồn tại, không ghi đè.")
        df.to_csv(out, index=False)
        report[sym] = {"file": str(out.relative_to(REPO)).replace("\\", "/"), **check(sym, df, data_dir)}
        print(f"{sym}: {len(df):,} nến {df['Date'].min()} -> {df['Date'].max()} -> {out}", flush=True)
    rp = data_dir / "raw" / f"kiem_tra_DNSE_lich_su_{a.end}.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
