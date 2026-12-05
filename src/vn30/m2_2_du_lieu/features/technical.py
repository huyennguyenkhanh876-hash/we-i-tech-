"""Bước 2: chỉ báo kỹ thuật, tính LIÊN TỤC qua các phiên (như phần mềm biểu đồ).

Lý do không khởi động lại mỗi phiên: mỗi phiên chỉ có 46–47 nến, nên SMA 50 và Ichimoku Span B (52 nến) sẽ không bao
giờ tính được, còn MACD và Kijun chỉ có từ buổi chiều. Tính liên tục chỉ dùng giá quá khứ nên không rò rỉ, nhưng mang
thông tin của phiên trước vào nến đầu phiên sau (ghi rõ trong SCRIPT THIẾT KẾ).

Mọi chỉ báo được đưa về dạng tương đối so với Close hiện tại để Train và Test cùng phân phối (giá Test cao hơn hẳn
Train). Giá trị tại dòng t chỉ dùng dữ liệu đến hết nến t:

| Cột             | Công thức                                   |
|-----------------|---------------------------------------------|
| sma10/20/50_rel | ln(SMA_k / Close)                           |
| macd_rel        | (EMA12 − EMA26) / Close                     |
| macd_signal_rel | EMA9(MACD) / Close                          |
| macd_hist_rel   | (MACD − Signal) / Close                     |
| rsi14           | RSI Wilder 14 / 100 − 0,5                   |
| tenkan_rel      | ln(Tenkan_9 / Close)                        |
| kijun_rel       | ln(Kijun_26 / Close)                        |
| span_a_rel      | ln(Span A / Close), Span A = (Tenkan+Kijun)/2, tính tại t (không đẩy lên trước 26 nến) |
| span_b_rel      | ln(Span B_52 / Close), tính tại t           |
| chikou_mom      | ln(Close_t / Close_{t−26}) (Chikou so với giá 26 nến trước) |

Đoạn khởi động (tối đa 52 nến đầu chuỗi, thuộc ngày giao dịch đầu tiên của Train) được gán 0, tức "bằng Close".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VERSION = "technical_continuous_v1"
COLUMNS = ["sma10_rel", "sma20_rel", "sma50_rel", "macd_rel", "macd_signal_rel", "macd_hist_rel", "rsi14",
           "tenkan_rel", "kijun_rel", "span_a_rel", "span_b_rel", "chikou_mom"]


def _mid(high, low, w):
    return (high.rolling(w, min_periods=w).max() + low.rolling(w, min_periods=w).min()) / 2.0


def build(df, cfg=None, data_dir=None):
    c, h, l = (df[k].astype(float).reset_index(drop=True) for k in ("Close", "High", "Low"))
    feats = {}
    for w in (10, 20, 50):
        feats[f"sma{w}_rel"] = np.log(c.rolling(w, min_periods=w).mean() / c)

    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    feats["macd_rel"], feats["macd_signal_rel"], feats["macd_hist_rel"] = macd / c, signal / c, (macd - signal) / c

    delta = c.diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = pd.Series(np.where(avg_loss > 0, 100 - 100 / (1 + avg_gain / avg_loss.where(avg_loss > 0)), 100.0))
    rsi[avg_gain.isna()] = np.nan
    feats["rsi14"] = rsi / 100 - 0.5

    tenkan, kijun = _mid(h, l, 9), _mid(h, l, 26)
    feats["tenkan_rel"], feats["kijun_rel"] = np.log(tenkan / c), np.log(kijun / c)
    feats["span_a_rel"] = np.log(((tenkan + kijun) / 2) / c)
    feats["span_b_rel"] = np.log(_mid(h, l, 52) / c)
    feats["chikou_mom"] = np.log(c / c.shift(26))

    X = pd.DataFrame(feats)[COLUMNS].fillna(0.0)          # đoạn khởi động
    return X.to_numpy(float), COLUMNS
