"""Dữ liệu live cho Web Demo không được làm thay đổi dữ liệu/kết quả nghiên cứu.

- Dữ liệu và thiết kế của bước 5, 5b vẫn đúng như lúc khóa Test (tính lại dấu vân tay từ data/processed/).
- update_live chỉ ghi vào data/live/, chỉ nối nến SAU nến cuối, bỏ nến đang chạy dở, dừng nếu nguồn mới không khớp.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from vn30.config import load_config  # noqa: E402
from vn30.m2_2_du_lieu.data import load_prices  # noqa: E402
from vn30.m2_2_du_lieu.live import SOURCES, live_config, update_live  # noqa: E402


@pytest.mark.parametrize("budget,step", [("full", "5_giao_dich_f1m"), ("full", "5b_giao_dich_f1m_lookback200"),
                                         ("reduced", "5_giao_dich_f1m")])
def test_trading_steps_still_match_locked_design(budget, step):
    from vn30.m2_5_giao_dich.trading_pipeline import _locked_hp, design_fingerprint
    root = REPO / ("results" if budget == "full" else f"results_{budget}")
    lock = root / step / "TEST_LOCK.json"
    if not lock.exists():
        pytest.skip(f"chưa có {lock}")
    cfg = load_config(REPO / "configs" / f"{step}.yaml", budget)
    cfg.pop("quick", None)
    df = load_prices(REPO / "data" / cfg["data"]["prices"])
    df = df[df["Date"] < pd.Timestamp(cfg["split"]["test_end"])].reset_index(drop=True)
    hp = {**_locked_hp(root, cfg["hyperparams_from"]), **(cfg.get("hp_override") or {})}
    assert design_fingerprint(cfg, df, hp) == json.loads(lock.read_text(encoding="utf-8"))["design_fingerprint"]


def _bars(days, start="09:15", end="11:25", seed=0):
    rng = np.random.default_rng(seed)
    idx = [pd.Timestamp(f"{d} {t}") for d in days for t in pd.date_range(start, end, freq="5min").strftime("%H:%M")]
    close = 1700 + rng.normal(0, 1, len(idx)).cumsum()
    return pd.DataFrame({"Date": idx, "Open": close, "High": close + 1, "Low": close - 1, "Close": close,
                         "Volume": rng.integers(1000, 5000, len(idx)).astype(float)})


def _md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


@pytest.fixture
def data_dir(tmp_path):
    full = _bars(["2026-12-03", "2026-12-04", "2026-12-07"])
    base = full[full["Date"] < "2026-12-05"]
    (tmp_path / "processed").mkdir()
    for key, (base_rel, _, _) in SOURCES.items():
        b = base.copy()
        if key == "futures":
            b["OpenInterest"] = 100.0
        b.to_csv(tmp_path / base_rel, index=False)
    return tmp_path, full


def test_update_live_appends_only_new_bars_and_keeps_processed(data_dir):
    d, full = data_dir
    before = {k: _md5(d / b) for k, (b, _, _) in SOURCES.items()}
    fetcher = lambda sym, a, b: full[(full["Date"] >= a) & (full["Date"] < b)].reset_index(drop=True)  # noqa: E731
    now = pd.Timestamp("2026-12-07 10:02")                     # nến 10:00 đang chạy dở -> bỏ
    info = update_live(d, now=now, fetcher=fetcher)
    assert {k: _md5(d / b) for k, (b, _, _) in SOURCES.items()} == before
    for key, (base_rel, live_rel, sym) in SOURCES.items():
        base = pd.read_csv(d / base_rel, parse_dates=["Date"])
        live = pd.read_csv(d / live_rel, parse_dates=["Date"])
        assert live["Date"].iloc[:len(base)].equals(base["Date"])
        added = live[live["Date"] > base["Date"].max()]
        assert added["Date"].min() == pd.Timestamp("2026-12-07 09:15")
        assert added["Date"].max() == pd.Timestamp("2026-12-07 09:55")
        assert live["Date"].is_unique and live["Date"].is_monotonic_increasing
        if key == "futures":
            assert added["OpenInterest"].isna().all() and base["OpenInterest"].notna().all()
        assert info["chuoi"][sym]["nen_moi_lan_nay"] == len(added)
    # chạy lại lúc 11:30: chỉ thêm phần còn thiếu, không trùng
    info2 = update_live(d, now=pd.Timestamp("2026-12-07 11:30"), fetcher=fetcher)
    live = pd.read_csv(d / SOURCES["prices"][1], parse_dates=["Date"])
    assert live["Date"].is_unique and live["Date"].max() == pd.Timestamp("2026-12-07 11:25")
    assert info2["chuoi"]["VN30"]["nen_moi_lan_nay"] == 18     # 10:00 -> 11:25
    assert json.loads((d / "live" / "cap_nhat.json").read_text(encoding="utf-8"))["chuoi"]["VN30"]["nen_cuoi"] \
        == "2026-12-07 11:25:00"


def test_update_live_stops_when_new_source_disagrees(data_dir):
    d, full = data_dir
    bad = full.copy()
    bad["Close"] += 5.0                                         # nguồn mới lệch giá với dữ liệu đang có
    with pytest.raises(RuntimeError, match="khớp"):
        update_live(d, now=pd.Timestamp("2026-12-07 11:30"),
                    fetcher=lambda sym, a, b: bad[(bad["Date"] >= a) & (bad["Date"] < b)].reset_index(drop=True))
    assert not (d / "live" / "VN30_Spot_5m_live.csv").exists()


def test_live_config_only_swaps_data_paths():
    cfg = load_config(REPO / "configs" / "5_giao_dich_f1m.yaml")
    lc = live_config(cfg)
    assert lc["data"]["prices"] == SOURCES["prices"][1] and lc["data"]["futures"] == SOURCES["futures"][1]
    assert {k: v for k, v in lc.items() if k != "data"} == {k: v for k, v in cfg.items() if k != "data"}
    assert cfg["data"]["prices"] == SOURCES["prices"][0]        # cấu hình gốc không bị sửa
