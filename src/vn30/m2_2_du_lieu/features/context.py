"""Bước 1 (bổ sung): ngữ cảnh của phiên, suy ra từ OHLCV và thời gian.

- gap_today: chênh lệch qua đêm của hôm nay = ln(Close nến đầu phiên / Close nến cuối phiên hôm trước), gán cho mọi
  nến trong ngày. Biết được từ lúc nến đầu phiên đóng; nến đầu phiên không bao giờ là nến cần dự báo, nên mọi cửa sổ
  dùng giá trị này đều chỉ chứa thông tin quá khứ. Trên Train, giá trị này tương quan −0,34 (t = −8,8) với lợi suất
  giờ đầu phiên (mở cửa tăng mạnh thì giờ đầu hay điều chỉnh).
- session_frac: vị trí của nến trong phiên = số phút giao dịch đã qua kể từ 09:15 / 240 phút (09:15–11:30 và
  13:00–14:45), trong khoảng [0, 1]. Giúp mô hình học được biến động và khối lượng đổi theo giờ (biến động lúc 09:20
  gấp khoảng 2 lần lúc 10:55).

Không dùng giá của hôm trước ở dạng nào khác, nên cửa sổ vẫn giữ quy tắc không vượt qua ngày.
"""
from __future__ import annotations

import numpy as np

VERSION = "context_v1"
COLUMNS = ["gap_today", "session_frac"]

_MORNING_START = 9 * 60 + 15
_MORNING_MINUTES = (11 * 60 + 30) - _MORNING_START     # 135
_AFTERNOON_START = 13 * 60
_TOTAL_MINUTES = _MORNING_MINUTES + (14 * 60 + 45 - _AFTERNOON_START)   # 240


def build(df, cfg=None, data_dir=None):
    first_close = df.groupby("day")["Close"].transform("first")
    prev_last_close = df["day"].map(df.groupby("day")["Close"].last().shift(1))
    gap = np.log(first_close / prev_last_close).fillna(0.0)       # ngày đầu của dữ liệu: không có hôm trước

    minutes = (df["Date"].dt.hour * 60 + df["Date"].dt.minute).to_numpy()
    elapsed = np.where(minutes < _AFTERNOON_START, minutes - _MORNING_START,
                       _MORNING_MINUTES + (minutes - _AFTERNOON_START))
    frac = np.clip(elapsed / _TOTAL_MINUTES, 0.0, 1.0)
    return np.column_stack([gap.to_numpy(float), frac]), COLUMNS
