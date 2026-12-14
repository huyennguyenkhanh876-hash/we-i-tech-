"""Kết quả của module [6] Trading Signal Support & Backtesting (bàn giao 14/12/2026).

Chỉ ĐỌC kết quả đã chạy sẵn trong `results/6_trading_signal_backtest/` — web không chạy lại backtest và không
gọi REST API của module 6. Nguồn: `Trading_Signal_And_Backtesting.zip` trên Drive mục [6]; tài liệu quy tắc nằm ở
`docs/module6/ALGORITHM.md`, hợp đồng dữ liệu ở `docs/module6/API.md`.

Ba điều phải nói rõ trên giao diện để không mâu thuẫn với bài báo:
1. Đây là chiến lược KHÁC bài báo: thêm xác nhận 4 chỉ báo (RSI, MACD, SMA20/50, Ichimoku) và SL/TP theo ATR.
2. Giai đoạn là Val_Select (03/09–04/12/2026), không phải tập Test đã khóa của bước 5.
3. "AI thô" trong bảng backtest của module 6 KHÔNG trùng với kết quả Val_Select của module 5: module 6 áp dụng
   SL/TP và thoát cuối phiên cho cả tín hiệu thô, còn module 5 thoát ở đúng kỳ hạn.
"""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from vn30.m2_6_web_demo import engine as E

DIR = E.ROOT / "results" / "6_trading_signal_backtest"
STRATEGIES = ("ai_bilstm", "ai_bilstm_raw", "moving_average", "rsi", "buy_and_hold")
LABELS = {"ai_bilstm": "AI + xác nhận 4 chỉ báo", "ai_bilstm_raw": "AI thô (không xác nhận)",
          "moving_average": "SMA20 cắt SMA50", "rsi": "RSI (<30 mua, >70 bán)",
          "buy_and_hold": "Mua giữ 1 hợp đồng"}
COLORS = {"ai_bilstm": "#2563EB", "ai_bilstm_raw": "#93C5FD", "moving_average": "#D97706",
          "rsi": "#DC2626", "buy_and_hold": "#7C3AED"}
EXIT_REASON = {"take_profit": "Chốt lời", "stop_loss": "Cắt lỗ", "session_end": "Cuối phiên"}


def _read_json(name: str) -> dict:
    return json.loads((DIR / name).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def config() -> dict:
    return _read_json("run_config.json")


@lru_cache(maxsize=1)
def replication() -> dict:
    """Đối chiếu của module 6 với kết quả Val_Select H05 của module 5."""
    return _read_json("forecast_module_replication.json")


@lru_cache(maxsize=1)
def signals_raw() -> list[dict]:
    return _read_json("signals_actionable.json")["signals"]


def signals() -> pd.DataFrame:
    """22 tín hiệu AI gợi ý (kể cả dòng bị chỉ báo loại), mới nhất trước."""
    rows = []
    for s in signals_raw():
        r = s.get("risk") or {}
        rows.append({
            "Thời điểm quyết định": pd.Timestamp(s["decision_time"]),
            "AI gợi ý": s["ai_raw_signal"],
            "Tín hiệu": s["signal"],
            "Xác nhận": f"{s['confirmations']}/{len(s['indicator_checks'])}",
            "Xác nhận (số)": int(s["confirmations"]),
            "Điểm kỳ vọng": float(s["ai"]["expected_points"]),
            "Ngưỡng": float(s["ai"]["buy_hurdle"]),
            "Entry": r.get("entry_price"), "SL": r.get("stop_loss"), "TP": r.get("take_profit"),
            "R/R": r.get("risk_reward"), "Số HĐ": r.get("contracts"),
            "Rủi ro (đ)": r.get("risk_vnd"), "Rủi ro (% vốn)": r.get("risk_pct_of_capital"),
            "ATR": r.get("atr"),
            "id": s["decision_time"],
        })
    df = pd.DataFrame(rows)
    return df.sort_values("Thời điểm quyết định", ascending=False).reset_index(drop=True)


def signal_detail(decision_time) -> dict | None:
    """Bản ghi đầy đủ của một tín hiệu (4 chỉ báo, giải thích, kế hoạch rủi ro)."""
    key = pd.Timestamp(decision_time)
    for s in signals_raw():
        if pd.Timestamp(s["decision_time"]) == key:
            return s
    return None


def period() -> tuple[pd.Timestamp, pd.Timestamp]:
    times = [pd.Timestamp(s["decision_time"]) for s in signals_raw()]
    return min(times), max(times)


@lru_cache(maxsize=1)
def comparison() -> pd.DataFrame:
    df = pd.read_csv(DIR / "strategy_comparison.csv", encoding="utf-8-sig")
    df["Chiến lược"] = df["strategy"].map(LABELS).fillna(df["strategy"])
    return df


@lru_cache(maxsize=8)
def equity(strategy: str) -> pd.DataFrame:
    df = pd.read_csv(DIR / "equity" / f"{strategy}_equity.csv", encoding="utf-8-sig")
    df["time"] = pd.to_datetime(df["time"])
    return df


@lru_cache(maxsize=8)
def trades(strategy: str) -> pd.DataFrame:
    df = pd.read_csv(DIR / "trades" / f"{strategy}_trades.csv", encoding="utf-8-sig")
    for c in ("entry_time", "exit_time"):
        df[c] = pd.to_datetime(df[c])
    df["Lý do thoát"] = df["exit_reason"].map(EXIT_REASON).fillna(df["exit_reason"])
    return df
