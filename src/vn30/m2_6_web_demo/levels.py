"""Mức chốt lời / cắt lỗ / risk-reward — luồng sẵn để nối khi nhóm có quy tắc.

Nghiên cứu hiện KHÔNG dùng chốt lời hay stop-loss: backtest đóng vị thế ở cuối phiên (xem paper, mục
"Limitations"). Vì vậy giao diện phải nói đúng là chưa có, chứ không được tự bịa mức giá.

Khi module tín hiệu giao dịch của nhóm xuất ra file mức giá, web tự hiện thêm mà không phải sửa giao diện:

    results/m2_6_web_demo/muc_giao_dich.csv
    ngay,gio_quyet_dinh,huong,entry,take_profit,stop_loss
    2026-11-02,09:35,1,1782.4,1795.0,1770.1
    2026-11-02,10:20,-1,1779.8,1766.5,1791.6

- `huong`: 1 = Long, -1 = Short.
- `gio_quyet_dinh` khớp với cột `dec_ts` của bảng dự báo (HH:MM).
- Thiếu tệp, thiếu dòng hoặc thiếu cột → trả None, giao diện giữ câu "chưa có".
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from vn30.m2_6_web_demo import engine as E

LEVELS_FILE = E.ROOT / "results" / "m2_6_web_demo" / "muc_giao_dich.csv"
COLUMNS = ("ngay", "gio_quyet_dinh", "huong", "entry", "take_profit", "stop_loss")


@lru_cache(maxsize=1)
def load() -> pd.DataFrame:
    """Bảng mức giá do nhóm cung cấp; khung rỗng nếu chưa có."""
    try:
        df = E.read_csv(LEVELS_FILE)
    except (FileNotFoundError, UnicodeDecodeError, pd.errors.ParserError):
        return pd.DataFrame(columns=COLUMNS)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return pd.DataFrame(columns=COLUMNS)
    df["ngay"] = pd.to_datetime(df["ngay"], errors="coerce").dt.date
    df["gio_quyet_dinh"] = df["gio_quyet_dinh"].astype(str).str.slice(0, 5)
    return df.dropna(subset=["ngay"]).reset_index(drop=True)


def has_levels() -> bool:
    return len(load()) > 0


def rr_ratio(entry: float, take_profit: float, stop_loss: float, direction: int) -> float | None:
    """Tỷ lệ lời/lỗ = khoảng cách tới chốt lời chia khoảng cách tới cắt lỗ (theo đúng chiều vị thế)."""
    try:
        entry, tp, sl = float(entry), float(take_profit), float(stop_loss)
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite([entry, tp, sl])):
        return None
    reward, risk = direction * (tp - entry), direction * (entry - sl)
    return float(reward / risk) if risk > 0 else None


def for_signal(dec_ts, direction: int) -> dict | None:
    """Mức giá ứng với một quyết định; None nếu chưa có dữ liệu cho quyết định đó."""
    df = load()
    if df.empty or not direction:
        return None
    try:
        ts = pd.Timestamp(dec_ts)
    except (TypeError, ValueError):
        return None
    hit = df[(df["ngay"] == ts.date()) & (df["gio_quyet_dinh"] == ts.strftime("%H:%M"))
             & (df["huong"].astype(int) == int(direction))]
    if hit.empty:
        return None
    row = hit.iloc[0]
    return {"entry": float(row["entry"]), "tp": float(row["take_profit"]), "sl": float(row["stop_loss"]),
            "rr": rr_ratio(row["entry"], row["take_profit"], row["stop_loss"], int(direction))}
