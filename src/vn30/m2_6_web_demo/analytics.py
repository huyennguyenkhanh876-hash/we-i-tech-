"""Số liệu phụ trợ cho các trang của Web Demo (không phụ thuộc Streamlit, test được bằng pytest).

Nguyên tắc: mọi con số đọc từ kết quả ĐÃ LƯU của bước 5 (`results/5_giao_dich_f1m/run_a819f54161/`)
— không train lại, không chạy lại tập Test. Riêng R² của chỉ số VN30 được tính từ dự báo từng seed
đã lưu (`du_bao/BiLSTM_full_seed*.csv`), nên vẫn là số liệu của paper, không phải số mới.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from vn30.m2_6_web_demo import engine as E

SEGMENTS = ("Val-ES", "Val-Calibration", "Val-Strategy", "Test")
MODEL_ROWS = ("Naive", "BiLSTM_sel", "BiLSTM_full")
MODEL_LABELS = {"Naive": "Naive (giữ nguyên giá)", "BiLSTM_sel": "BiLSTM (bộ đặc trưng chọn)",
                "BiLSTM_full": "BiLSTM (đầy đủ đặc trưng)"}


# ------------------------------------------------------------------ dự báo đã lưu
@lru_cache(maxsize=1)
def seed_predictions() -> pd.DataFrame:
    """Dự báo trung bình 5 seed + giá thực tế, mỗi dòng một nến (từ 01/07/2025)."""
    files = sorted((E.RUN / "du_bao").glob("BiLSTM_full_seed*.csv"))
    if not files:
        return pd.DataFrame(columns=["Date", "prev_close", "actual_close", "pred_logret"])
    frames = [E.read_csv(p) for p in files]
    for f in frames:
        f["Date"] = pd.to_datetime(f["Date"])
    base = frames[0][["Date", "prev_close", "actual_close"]].reset_index(drop=True)
    base["pred_logret"] = np.mean([f["pred_logret"].to_numpy(float) for f in frames], axis=0)
    return base


@lru_cache(maxsize=1)
def segments() -> dict[str, dict]:
    """Mỗi đoạn: số nến chính thức, khoảng ngày thực tế và R² của dự báo log-return VN30.

    Chia theo cột `n_candles` của bảng chỉ số đã lưu (nguồn: bước 5), nên không tự đặt lại mốc ngày.
    Trả về {} nếu số nến không khớp (khi đó trang chỉ hiện MAE/RMSE/MAPE/DA).
    """
    preds = seed_predictions()
    if preds.empty:
        return {}
    official = E.read_csv(E.RUN / "du_bao_chi_so_theo_doan.csv")
    counts = official[(official["model"] == "BiLSTM_full") & official["segment"].isin(SEGMENTS)]
    counts = counts.set_index("segment")["n_candles"]
    if counts.sum() != len(preds):
        return {}
    y = np.log(preds["actual_close"].to_numpy(float) / preds["prev_close"].to_numpy(float))
    r = preds["pred_logret"].to_numpy(float)
    out, start = {}, 0
    for seg in SEGMENTS:
        n = int(counts[seg])
        dates, yy, rr = preds["Date"].iloc[start:start + n], y[start:start + n], r[start:start + n]
        start += n
        sst = float(np.sum((yy - yy.mean()) ** 2))
        out[seg] = {"n": n, "start": dates.iloc[0], "end": dates.iloc[-1],
                    "r2": 1.0 - float(np.sum((yy - rr) ** 2)) / sst if sst > 0 else float("nan")}
    return out


def _label(seg: str, info: dict) -> str:
    return f"{seg} ({info['start']:%d/%m/%Y}–{info['end']:%d/%m/%Y})"


def metrics_table() -> pd.DataFrame:
    """MAE / RMSE / MAPE / DA chính thức + R² tính từ dự báo đã lưu (cột R2)."""
    df = E.read_csv(E.RUN / "du_bao_chi_so_theo_doan.csv")
    df = df[df["model"].isin(MODEL_ROWS) & df["segment"].isin(SEGMENTS)].copy()
    seg = segments()
    # R² chỉ tính được cho mô hình có dự báo từng seed (BiLSTM_full); Naive là 0 theo định nghĩa.
    df["R2"] = df["segment"].map({k: v["r2"] for k, v in seg.items()}) if seg else np.nan
    df.loc[df["model"] != "BiLSTM_full", "R2"] = np.nan
    df.loc[df["model"] == "Naive", "R2"] = 0.0
    df["Mô hình"] = df["model"].map(MODEL_LABELS)
    df["Đoạn"] = df["segment"].map(lambda s: _label(s, seg[s]) if s in seg else s)
    df["MAPE (%)"] = df["MAPE"]  # metrics.py đã lưu MAPE theo phần trăm
    df["Đúng hướng (%)"] = df["DA"]
    df["n_candles"] = df["n_candles"].astype(int)
    cols = ["Mô hình", "Đoạn", "MAE", "RMSE", "MAPE (%)", "R2", "Đúng hướng (%)", "n_candles"]
    return df[cols].reset_index(drop=True)


def test_fit() -> pd.DataFrame:
    """Chuỗi giá thực tế và dự báo của BiLSTM_full trên đoạn Test giao dịch (06–12/2026)."""
    preds = seed_predictions()
    seg = segments()
    if preds.empty or "Test" not in seg:
        return preds
    start = int(sum(seg[s]["n"] for s in SEGMENTS[:3]))
    out = preds.iloc[start:start + int(seg["Test"]["n"])].copy()
    out["pred_close"] = out["prev_close"] * np.exp(out["pred_logret"])
    return out[["Date", "prev_close", "actual_close", "pred_close"]].reset_index(drop=True)


# ------------------------------------------------------------------ giá mới nhất
def _session_ref(df: pd.DataFrame) -> tuple[pd.Series, float]:
    """Nến cuối cùng và giá tham chiếu (đóng cửa phiên trước, hoặc mở phiên nếu là nến đầu tiên)."""
    last = df.iloc[-1]
    sessions = df["day"].drop_duplicates()
    if len(sessions) < 2:
        return last, float(df["Open"].iloc[0])
    prev = df[df["day"] == sessions.iloc[-2]]
    return last, float(prev["Close"].iloc[-1])


def latest_quotes(d: E.Demo) -> dict:
    """Giá VN30 và VN30F1M mới nhất, mức thay đổi trong phiên và basis (điểm)."""
    out: dict = {"bar_ts": d.spot["Date"].iloc[-1]}
    last, ref = _session_ref(d.spot)
    out["spot"] = {"close": float(last["Close"]), "ref": ref, "chg_pts": float(last["Close"]) - ref,
                   "chg_pct": (float(last["Close"]) / ref - 1) * 100 if ref else float("nan"),
                   "volume": float(last["Volume"]) if np.isfinite(last["Volume"]) else float("nan"),
                   "bar_ts": pd.Timestamp(last["Date"])}
    f = d.fut.dropna(subset=["Close"])
    if len(f):
        flast, fref = _session_ref(f)
        out["f1m"] = {"close": float(flast["Close"]), "ref": fref, "chg_pts": float(flast["Close"]) - fref,
                      "chg_pct": (float(flast["Close"]) / fref - 1) * 100 if fref else float("nan"),
                      "bar_ts": pd.Timestamp(flast["Date"])}
        out["basis"] = out["f1m"]["close"] - out["spot"]["close"]
    else:
        out["f1m"], out["basis"] = None, float("nan")
    return out


def range_chart(d: E.Demo, days: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nến VN30 và VN30F1M của `days` phiên gần nhất (mặc định 30 phiên ≈ 1 tháng)."""
    sessions = d.spot["day"].drop_duplicates().tail(int(days))
    spot = d.spot[d.spot["day"].isin(sessions)].reset_index(drop=True)
    fut = d.fut[d.fut["day"].isin(sessions)].reset_index(drop=True)
    return spot, fut


# ------------------------------------------------------------------ chỉ báo kỹ thuật
def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def with_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm SMA 10/20/50, RSI(14), MACD(12,26,9) và Ichimoku (9/26/52) vào khung nến 5 phút.

    Chỉ báo tính trên đúng chuỗi được truyền vào; NaN ở đầu chuỗi được giữ nguyên để vẽ.
    """
    out = df.copy()
    c = out["Close"].astype(float)
    for n in (10, 20, 50):
        out[f"SMA{n}"] = c.rolling(n, min_periods=n).mean()
    out["RSI14"] = _rsi(c, 14)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_hist"] = out["MACD"] - out["MACD_signal"]
    tenkan = (out["High"].rolling(9).max() + out["Low"].rolling(9).min()) / 2
    kijun = (out["High"].rolling(26).max() + out["Low"].rolling(26).min()) / 2
    out["Ichimoku_tenkan"] = tenkan
    out["Ichimoku_kijun"] = kijun
    out["Ichimoku_spanA"] = ((tenkan + kijun) / 2).shift(26)
    out["Ichimoku_spanB"] = ((out["High"].rolling(52).max() + out["Low"].rolling(52).min()) / 2).shift(26)
    return out
