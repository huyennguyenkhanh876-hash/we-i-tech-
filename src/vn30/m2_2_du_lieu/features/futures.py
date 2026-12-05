"""Bước 3: đặc trưng thị trường phái sinh VN30F1M (file cfg["data"]["futures"]).

File có các cột Date, Open, High, Low, Close, Volume, OpenInterest; nến 5 phút cùng quy ước thời gian với VN30
(trên Train, lợi suất cùng thời điểm tương quan +0,75). Phái sinh giao dịch từ 09:00, sớm hơn nến đầu tiên của VN30
(09:15). Trên Train, lợi suất VN30F1M của nến t tương quan +0,19 (t = +30,9) với lợi suất VN30 của nến t+1 trong cùng
phiên (phái sinh đi trước cơ sở), là lý do chính để thêm nhóm này.

| Cột               | Công thức / quy tắc |
|-------------------|---------------------|
| basis             | ln(Close F1M / Close VN30) tại nến t. Nếu nến t thiếu dữ liệu phái sinh, dùng nến phái sinh gần nhất TRƯỚC đó trong cùng ngày (ví dụ 14:30 dùng 14:25). |
| fut_ret           | Lợi suất 5 phút của F1M tại nến t, so với nến phái sinh liền trước CÙNG NGÀY (nến 09:15 so với 09:10). Nến phái sinh đầu ngày và nến bị thiếu: 0 (bỏ chênh lệch qua đêm và bước nhảy khi chuyển hợp đồng). |
| fut_log_volume    | ln(1 + Volume F1M) tại nến t; nến bị thiếu: 0. |
| oi_change_prevday | ln(OI ngày d−1 / OI ngày d−2), gán cho mọi nến của ngày d. File chỉ có MỘT giá trị OI mỗi ngày và chưa rõ là số đầu hay cuối ngày, nên chỉ dùng OI của các ngày trước để chắc chắn không dùng thông tin tương lai. |
| is_expiry_day     | 1 nếu là thứ Năm thứ ba của tháng (ngày đáo hạn VN30F1M), biết trước nên không rò rỉ. Ngày đáo hạn dời vì nghỉ lễ chưa được xử lý. |
| fut_missing       | 1 nếu nến t không có nến phái sinh cùng thời điểm (chủ yếu nến 14:30). |
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "futures_v1"
COLUMNS = ["basis", "fut_ret", "fut_log_volume", "oi_change_prevday", "is_expiry_day", "fut_missing"]


def load_futures(path) -> pd.DataFrame:
    f = pd.read_csv(path)
    need = ["Date", "Close", "Volume", "OpenInterest"]
    missing = [c for c in need if c not in f.columns]
    if missing:
        raise ValueError(f"File VN30F1M thiếu cột {missing}; các cột hiện có: {list(f.columns)}")
    f["Date"] = pd.to_datetime(f["Date"], errors="coerce")
    for c in need[1:]:
        f[c] = pd.to_numeric(f[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
    # OI có thể trống ở đoạn dữ liệu nối thêm (API DNSE không có OI); chỉ bắt buộc Date/Close/Volume.
    # File Phase2 gốc không có ô OI trống nào, nên bước 1–4 không bị ảnh hưởng.
    f = (f.dropna(subset=need[:3]).sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True))
    if (f["Close"] <= 0).any():
        raise ValueError("File VN30F1M có giá <= 0.")
    f["day"] = f["Date"].dt.normalize()
    same_day = f["day"].eq(f["day"].shift(1))
    f["fut_ret"] = np.where(same_day, np.log(f["Close"] / f["Close"].shift(1)), 0.0)
    return f


def build(df, cfg, data_dir):
    f = load_futures(Path(data_dir) / cfg["data"]["futures"])
    spot = df[["Date", "day", "Close"]].reset_index().rename(columns={"index": "row", "Close": "spot_close"})

    exact = spot.merge(f[["Date", "fut_ret", "Volume"]], on="Date", how="left")
    asof = pd.merge_asof(spot.sort_values("Date"), f[["Date", "day", "Close"]].sort_values("Date"),
                         on="Date", by="day", direction="backward").sort_values("row")

    missing = exact["fut_ret"].isna().to_numpy()
    fut_close = asof["Close"].to_numpy(float)
    basis = np.where(np.isnan(fut_close), 0.0, np.log(fut_close / spot["spot_close"].to_numpy(float)))
    fut_ret = exact["fut_ret"].fillna(0.0).to_numpy(float)
    fut_vol = np.log1p(exact["Volume"].fillna(0.0).clip(lower=0)).to_numpy(float)

    oi_day = f.groupby("day")["OpenInterest"].first()
    oi_chg = np.log(oi_day.shift(1) / oi_day.shift(2))                  # chỉ dùng ngày d−1 và d−2
    oi_feat = df["day"].map(oi_chg).fillna(0.0).to_numpy(float)

    d = df["day"]
    expiry = ((d.dt.day_of_week == 3) & d.dt.day.between(15, 21)).astype(float).to_numpy()

    X = np.column_stack([basis, fut_ret, fut_vol, oi_feat, expiry, missing.astype(float)])
    return X, COLUMNS
