"""Bước 4: sentiment tin tức tài chính tiếng Việt theo từng nến 5 phút.

Đọc file do nhóm tạo sẵn (cfg["data"]["sentiment"], mặc định data/raw/VN30_Spot_5m_with_sentiment.csv): mỗi dòng một nến
của file giá VN30, gồm OHLCV và 6 cột sentiment từ hai nhóm tin Macro (thị trường chung) và Stock (doanh nghiệp VN30),
mô tả trong docs/sentiment_feature.PNG:

| Cột                          | Ý nghĩa |
|------------------------------|---------|
| macro_sentiment              | Tâm lý tin thị trường chung trong phiên hiện tại (F_Macro,t) |
| macro_prev_session_sentiment | Tâm lý tin thị trường chung từ phiên trước, có điều chỉnh suy giảm (P_Macro,d); không đổi trong ngày |
| macro_news_count             | Số tin thị trường chung đã khả dụng trong phiên (n_Macro,t) |
| stock_sentiment              | Tâm lý tin doanh nghiệp VN30 trong phiên hiện tại (F_Stock,t) |
| stock_prev_session_sentiment | Tâm lý tin doanh nghiệp VN30 từ phiên trước, có điều chỉnh suy giảm (P_Stock,d) |
| stock_news_count             | Số tin doanh nghiệp VN30 đã khả dụng trong phiên (n_Stock,t) |

Quy ước thời gian: giá trị tại dòng t chỉ dùng tin đã đăng trước khi nến t đóng; tin trong nghỉ trưa dồn vào nến 13:00,
tin qua đêm dồn vào nến đầu phiên. Đã kiểm tra trên toàn bộ file (30/10/2026): khoảng 88% lần số tin tăng có bài đăng
trong 10 phút trước lúc nến đóng, phần còn lại gần như đều là nến 13:00 (tin nghỉ trưa) hoặc nến ATC; không thấy lần tăng
nào chỉ giải thích được bằng bài đăng sau lúc nến đóng. Cửa sổ dự báo nến j chỉ chứa các dòng <= j−1, nên không dịch thêm.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "sentiment_macro_stock_v1"
COLUMNS = ["macro_sentiment", "macro_prev_session_sentiment", "macro_news_count",
           "stock_sentiment", "stock_prev_session_sentiment", "stock_news_count"]


def build(df, cfg, data_dir):
    path = Path(data_dir) / cfg["data"]["sentiment"]
    if not path.exists():
        raise FileNotFoundError(f"Chưa có file sentiment: {path}.")
    si = pd.read_csv(path)
    missing = [c for c in ["Date"] + COLUMNS if c not in si.columns]
    if missing:
        raise ValueError(f"File sentiment thiếu cột {missing}.")
    si["Date"] = pd.to_datetime(si["Date"], errors="coerce")
    si = si.dropna(subset=["Date"]).drop_duplicates("Date", keep="last")
    merged = df[["Date", "Close"]].merge(si, on="Date", how="left", suffixes=("", "_si"))
    n_missing = int(merged[COLUMNS].isna().any(axis=1).sum())
    if n_missing:
        raise ValueError(f"File sentiment thiếu {n_missing} nến so với dữ liệu giá; phải có đủ mọi nến.")
    if "Close_si" in merged and not np.allclose(merged["Close"], merged["Close_si"], equal_nan=True):
        raise ValueError("Cột Close trong file sentiment không khớp file giá: hai file không cùng nguồn nến.")
    return merged[COLUMNS].to_numpy(float), COLUMNS
