"""Tải nến 5 phút VN30 (chỉ số) và VN30F1M (phái sinh, hợp đồng tháng gần) từ API biểu đồ công khai của DNSE.

API công khai, không cần token. Date là giờ BẮT ĐẦU nến, giờ Việt Nam (không kèm múi giờ), cùng quy ước với file Phase2.
Dùng chung cho scripts/m2_2_du_lieu/fetch_dnse_5m.py, update_live_data.py và Web Demo.
"""
from __future__ import annotations

import json
import time
import urllib.request

import pandas as pd

URL = "https://services.entrade.com.vn/chart-api/v2/ohlcs/{kind}?from={a}&to={b}&symbol={sym}&resolution=5"
SERIES = {"VN30": "index", "VN30F1M": "derivative"}
TZ = "Asia/Ho_Chi_Minh"


def fetch(sym: str, start, end, chunk_days: int = 20) -> pd.DataFrame:
    """Nến 5 phút của `sym` trong [start, end); cột Date, Open, High, Low, Close, Volume (+ OpenInterest nếu có)."""
    kind = SERIES[sym]
    t0 = pd.Timestamp(start, tz=TZ) if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start).tz_convert(TZ)
    t_end = pd.Timestamp(end, tz=TZ) if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end).tz_convert(TZ)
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
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    df = pd.concat(frames, ignore_index=True).drop_duplicates("t").sort_values("t")
    df["Date"] = pd.to_datetime(df.pop("t"), unit="s", utc=True).dt.tz_convert(TZ).dt.tz_localize(None)
    return df[["Date"] + [c for c in df.columns if c != "Date"]].reset_index(drop=True)
