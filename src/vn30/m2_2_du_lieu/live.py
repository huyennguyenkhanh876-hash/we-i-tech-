"""Dữ liệu LIVE cho Web Demo: nối nến mới (sau Test của bước 5) vào bản sao trong data/live/.

Nguyên tắc
- Không bao giờ sửa data/raw/ hay data/processed/: bước 5/5b đọc data/processed/*_ext.csv, và dấu vân tay của Test đã
  khóa tính cả số dòng, ngày cuối, tổng giá đóng cửa của file đó.
- data/live/<file> = toàn bộ data/processed/<file gốc> + các nến mới sau nến cuối của nó, nên Web Demo dựng đặc trưng
  y như bước 5 (cửa sổ, basis, lợi suất F1M…) chỉ bằng cách đổi đường dẫn (live_config).
- Mỗi lần cập nhật: tải lại vài ngày gần nhất, kiểm tra đoạn trùng khớp với dữ liệu đang có (Close, Volume), chỉ nối các
  nến SAU nến cuối hiện có, bỏ nến đang chạy dở. Nến cũ không bao giờ bị ghi đè.
- Nến mới nằm ngoài giai đoạn đánh giá (Test kết thúc 04/12/2026): chỉ để hiển thị, không dùng để báo cáo chất lượng.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vn30.m2_2_du_lieu.dnse import TZ, fetch

# tên chuỗi -> (file gốc trong data/, file live trong data/, mã DNSE)
SOURCES = {
    "prices": ("processed/VN30_Spot_5m_2023_2026_ext.csv", "live/VN30_Spot_5m_live.csv", "VN30"),
    "futures": ("processed/VN30F1M_5m_2023_2026_ext.csv", "live/VN30F1M_5m_live.csv", "VN30F1M"),
}
META = "live/cap_nhat.json"
BAR = pd.Timedelta(minutes=5)


def live_config(cfg: dict) -> dict:
    """Cấu hình bước 5 (hoặc 5b) nhưng đọc dữ liệu live: chỉ đổi data.prices và data.futures."""
    out = copy.deepcopy(cfg)
    for key, (base, live, _) in SOURCES.items():
        if (out.get("data") or {}).get(key) != base:
            raise ValueError(f"data.{key} = {out.get('data', {}).get(key)!r}, không phải {base!r} của bước 5.")
        out["data"][key] = live
    return out


def _check_overlap(name: str, have: pd.DataFrame, new: pd.DataFrame, min_overlap: int) -> int:
    ov = have.merge(new, on="Date", suffixes=("_have", "_new"))
    if len(ov) < min_overlap:
        raise RuntimeError(f"{name}: đoạn trùng chỉ {len(ov)} nến (< {min_overlap}); không kiểm tra được nguồn mới.")
    for c in ("Close", "Volume"):
        ok = np.isclose(ov[f"{c}_have"].astype(float), ov[f"{c}_new"].astype(float)).mean()
        if ok < 0.999:
            raise RuntimeError(f"{name}: cột {c} chỉ khớp {ok:.2%} trên đoạn trùng ({len(ov)} nến); dừng, không nối.")
    return len(ov)


def update_live(data_dir, now=None, overlap_days: int = 5, min_overlap: int = 20, fetcher=fetch) -> dict:
    """Cập nhật data/live/. Trả về thông tin lần cập nhật (cũng ghi vào data/live/cap_nhat.json)."""
    data_dir = Path(data_dir)
    now = pd.Timestamp.now(tz=TZ).tz_localize(None) if now is None else pd.Timestamp(now)
    info = {"cap_nhat_luc": str(now.floor("s")), "nguon": "DNSE chart-api (công khai)", "chuoi": {}}
    for key, (base_rel, live_rel, sym) in SOURCES.items():
        base = pd.read_csv(data_dir / base_rel, parse_dates=["Date"])
        live_path = data_dir / live_rel
        have = pd.read_csv(live_path, parse_dates=["Date"]) if live_path.exists() else base
        if len(have) < len(base) or not have["Date"].iloc[:len(base)].equals(base["Date"]):
            raise RuntimeError(f"{live_path} không bắt đầu bằng đúng {base_rel}; xóa file live rồi chạy lại.")
        last = have["Date"].max()
        new = fetcher(sym, (last - pd.Timedelta(days=overlap_days)).normalize(), now + pd.Timedelta(days=1))
        new = new[new["Date"] + BAR <= now]                       # bỏ nến đang chạy dở
        n_ov = _check_overlap(sym, have, new, min_overlap)
        add = new[new["Date"] > last].copy()
        for c in have.columns:
            if c not in add.columns:
                add[c] = np.nan                                     # VN30F1M từ DNSE không có OpenInterest
        out = pd.concat([have, add[have.columns]], ignore_index=True)
        live_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(live_path, index=False)
        info["chuoi"][sym] = {"file": live_rel, "nen_cuoi_goc": str(base["Date"].max()), "nen_cuoi": str(out["Date"].max()),
                              "nen_trung_khop": n_ov, "nen_moi_lan_nay": len(add),
                              "nen_moi_sau_test": int((out["Date"] > base["Date"].max()).sum())}
    (data_dir / META).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info
