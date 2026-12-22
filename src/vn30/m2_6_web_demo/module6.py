"""Tín hiệu và backtest của module [6] (bản chốt v1.1.0) — tính tại chỗ bằng engine đã vendor.

Engine nằm ở `src/vn30/m2_6_trading/` (copy nguyên thuật toán từ gói
Trading_Signal_And_Backtesting của nhóm, thuần numpy/pandas), dữ liệu ở `data/module6/`.
Không đọc file kết quả backtest xuất sẵn và không chạy lại
module Forecast (kết quả tái lập lấy từ `data/module6/forecast_module_replication.json`).

Hai bộ quy tắc chỉ khác nhau đúng 3 tham số:
- `chot` (mặc định mới, v1.1.0): không mở lệnh mới sau 14:15; chờ 2 nến sau Stop Loss;
  SL/TP kiểm tra theo High/Low VN30F1M.
- `bai_bao` ("bộ quy tắc ban đầu"): không chặn 14:15; cooldown 0; SL/TP theo giá đóng cửa.
  Khóa `bai_bao` giữ nguyên tên cũ để không đổi đường dẫn/test; bài báo (RQ5, Table VI) báo cáo bộ v1.1.0
  là bộ quy tắc cuối và nhắc bộ ban đầu để đối chiếu.

Ba điều phải nói rõ trên giao diện để không mâu thuẫn với bài báo:
1. Đây là lớp tín hiệu (RQ5), khác chiến lược của bước 5 (RQ3): thêm xác nhận 4 chỉ báo (RSI, MACD, SMA20/50,
   Ichimoku) và SL/TP theo ATR.
2. Giai đoạn là Val_Select (03/09–04/12/2026, cửa sổ chọn mô hình), không phải tập Test đã khóa của bước 5.
3. "AI thô" trong bảng backtest của module 6 KHÔNG trùng với kết quả Val_Select của module 5: module 6 áp dụng
   SL/TP và thoát cuối phiên cho cả tín hiệu thô, còn module 5 thoát ở đúng kỳ hạn.
"""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd
import streamlit as st

from vn30.m2_6_trading import (build_grid, compare_strategies, comparison_table, configure,
                               filter_period, generate_signals, load_default_config)
from vn30.m2_6_web_demo import engine as E

DATA_DIR = E.ROOT / "data" / "module6"
REPLICATION_PATH = DATA_DIR / "forecast_module_replication.json"

STRATEGIES = ("ai_bilstm", "ai_bilstm_raw", "moving_average", "rsi", "buy_and_hold")
LABELS = {"ai_bilstm": "AI + xác nhận 4 chỉ báo", "ai_bilstm_raw": "AI thô (không xác nhận)",
          "moving_average": "SMA20 cắt SMA50", "rsi": "RSI (<30 mua, >70 bán)",
          "buy_and_hold": "Mua giữ 1 hợp đồng"}
COLORS = {"ai_bilstm": "#2563EB", "ai_bilstm_raw": "#93C5FD", "moving_average": "#D97706",
          "rsi": "#DC2626", "buy_and_hold": "#7C3AED"}
EXIT_REASON = {"take_profit": "Chốt lời", "stop_loss": "Cắt lỗ", "session_end": "Cuối phiên"}

RULE_SETS = {
    "chot": {
        "label": "Bản chốt v1.1.0",
        "description": "Không mở lệnh mới sau 14:15; chờ 2 nến (10 phút) sau Stop Loss; "
                       "SL/TP kích hoạt theo High/Low của nến VN30F1M.",
        "last_entry_time": "14:15",
        "cooldown_bars_after_sl": 2,
        "sl_tp_check": "high_low",
    },
    "bai_bao": {
        "label": "Bộ quy tắc ban đầu",
        "description": "Không chặn theo giờ vào lệnh; không chờ sau Stop Loss; "
                       "SL/TP kiểm tra theo giá đóng cửa nến.",
        "last_entry_time": None,
        "cooldown_bars_after_sl": 0,
        "sl_tp_check": "close",
    },
}
DEFAULT_RULE_SET = "chot"

SIGNAL_COLUMNS = ["Thời điểm quyết định", "AI gợi ý", "Tín hiệu", "Xác nhận", "Xác nhận (số)",
                  "Điểm kỳ vọng", "Ngưỡng", "Entry", "SL", "TP", "R/R", "Số HĐ",
                  "Rủi ro (đ)", "Rủi ro (% vốn)", "ATR", "id"]
TRADE_COLUMNS = ["trade_id", "side", "contracts", "entry_time", "exit_time", "entry_price",
                 "exit_price", "entry_fill", "exit_fill", "stop_loss", "take_profit", "atr_at_entry",
                 "bars_held", "exit_reason", "gross_pnl", "service_fees", "pit_tax", "slippage_cost",
                 "collateral_fee", "total_cost", "net_pnl", "equity_after", "Lý do thoát"]
EQUITY_COLUMNS = ["time", "equity", "realized_equity", "position", "drawdown_pct"]


def rule_set(key: str | None = None) -> dict:
    """Nhãn, mô tả và 3 tham số khác biệt của một bộ quy tắc."""
    k = key or DEFAULT_RULE_SET
    if k not in RULE_SETS:
        raise KeyError(f"Bộ quy tắc không tồn tại: {k}")
    return dict(key=k, **RULE_SETS[k])


def _resolve_key(rules: str | None) -> str:
    return rules or DEFAULT_RULE_SET


def _empty_run(key: str, error: Exception) -> dict:
    return dict(key=key, rules=RULE_SETS.get(key), config={}, signals=[], results={},
                comparison=pd.DataFrame(), error=f"{type(error).__name__}: {error}")


@st.cache_resource(show_spinner="Đang chạy tín hiệu và backtest module 6…", max_entries=4)
def _compute(key: str) -> dict:
    configure(data_dir=DATA_DIR, results_dir=E.ROOT / "results" / "6_trading_signal_backtest")
    rs = rule_set(key)
    cfg = load_default_config()
    cfg.signal.last_entry_time = rs["last_entry_time"]
    cfg.cooldown_bars_after_sl = rs["cooldown_bars_after_sl"]
    cfg.sl_tp_check = rs["sl_tp_check"]

    # Lưới chỉ báo không phụ thuộc 3 tham số của bộ quy tắc -> dùng chung cache theo SignalConfig gốc.
    grid = build_grid()
    period_grid = filter_period(grid, cfg.start, cfg.end)
    raw = generate_signals(period_grid, cfg.signal, cfg.risk, cfg.initial_capital, cfg.slippage_ticks)
    raw = [s for s in raw if s["ai_raw_signal"] != "HOLD"]
    results = compare_strategies(cfg, grid=grid)
    return dict(key=key, rules=rs, config=cfg.to_dict(), signals=raw, results=results,
                comparison=comparison_table(results), error=None)


def run(key: str | None = None) -> dict:
    """Chạy (hoặc lấy từ cache) toàn bộ: tín hiệu + 5 chiến lược + bảng so sánh."""
    k = _resolve_key(key)
    try:
        if k not in RULE_SETS:
            raise KeyError(f"Bộ quy tắc không tồn tại: {k}")
        return _compute(k)
    except Exception as e:  # noqa: BLE001 — không để traceback lọt ra giao diện
        return _empty_run(k, e)


@lru_cache(maxsize=1)
def replication(rules: str | None = None) -> dict:
    """Đối chiếu của module 6 với kết quả Val_Select H05 của module 5 (tệp của bản chốt)."""
    try:
        return json.loads(REPLICATION_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def config(rules: str | None = None) -> dict:
    return run(rules).get("config") or {}


def signals_raw(rules: str | None = None) -> list[dict]:
    return run(rules).get("signals") or []


def signals(rules: str | None = None) -> pd.DataFrame:
    """Các lần AI gợi ý vào lệnh (kể cả dòng bị chỉ báo loại), mới nhất trước."""
    rows = []
    for s in signals_raw(rules):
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
    if not rows:
        return pd.DataFrame(columns=SIGNAL_COLUMNS)
    df = pd.DataFrame(rows)
    return df.sort_values("Thời điểm quyết định", ascending=False).reset_index(drop=True)


def signal_detail(decision_time, rules: str | None = None) -> dict | None:
    """Bản ghi đầy đủ của một tín hiệu (4 chỉ báo, giải thích, kế hoạch rủi ro)."""
    try:
        key = pd.Timestamp(decision_time)
    except Exception:  # noqa: BLE001
        return None
    for s in signals_raw(rules):
        if pd.Timestamp(s["decision_time"]) == key:
            return s
    return None


def period(rules: str | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Khoảng thời gian của lần chạy backtest (đúng như trong chỉ số), không phải mốc của tín hiệu cuối.

    Dùng đường vốn: nó trải hết giai đoạn Val_Select (03/09 -> 04/12/2026) kể cả khi tín hiệu cuối rơi sớm hơn.
    """
    res = run(rules).get("results") or {}
    ref = res.get("ai_bilstm")
    eq = getattr(ref, "equity", None)
    if eq is not None and len(eq):
        return pd.Timestamp(eq["time"].min()), pd.Timestamp(eq["time"].max())
    times = [pd.Timestamp(s["decision_time"]) for s in signals_raw(rules)]
    if not times:
        return pd.NaT, pd.NaT
    return min(times), max(times)


def comparison(rules: str | None = None) -> pd.DataFrame:
    df = run(rules).get("comparison")
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    df["Chiến lược"] = df["strategy"].map(LABELS).fillna(df["strategy"])
    return df


def equity(strategy: str, rules: str | None = None) -> pd.DataFrame:
    results = run(rules).get("results") or {}
    r = results.get(strategy)
    if r is None:
        return pd.DataFrame(columns=EQUITY_COLUMNS)
    df = r.equity.copy()
    df["time"] = pd.to_datetime(df["time"])
    return df


def trades(strategy: str, rules: str | None = None) -> pd.DataFrame:
    results = run(rules).get("results") or {}
    r = results.get(strategy)
    if r is None:
        return pd.DataFrame(columns=TRADE_COLUMNS)
    df = r.trades.copy()
    for c in ("entry_time", "exit_time"):
        df[c] = pd.to_datetime(df[c])
    df["Lý do thoát"] = df["exit_reason"].map(EXIT_REASON).fillna(df["exit_reason"])
    return df
