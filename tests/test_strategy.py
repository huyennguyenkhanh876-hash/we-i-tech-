# -*- coding: utf-8 -*-
"""Bước 5: kiểm tra thời điểm khớp lệnh, chi phí, đóng vị thế cuối ngày, chọn đặc trưng chỉ trên Train."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_no_leakage import fake_prices  # noqa: E402
from vn30.m2_4_du_bao.feature_selection import select_features  # noqa: E402
from vn30.m2_2_du_lieu.features import ohlcv, technical  # noqa: E402
from vn30.m2_5_giao_dich.strategy import backtest, cost_per_side, execution_table, make_signals  # noqa: E402

TC = {"initial_capital": 1e8, "multiplier": 1e5, "tick_size": 0.1, "hnx_fee_side": 2700, "vsdc_fee_side": 2550,
      "broker_fee_side": 2000, "slippage_ticks": 1, "tax_rate": 0.001, "tax_base_factor": 0.5, "im_rate": 0.17,
      "margin_safety_factor": 1.25, "capital_utilization": 0.8, "max_contracts": 5, "safety_buffer_bps": 0.5}


def fake_futures(spot, seed=1):
    """F1M từ 09:00, có nến 14:30 (giống dữ liệu thật)."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in spot["day"].unique():
        for t in list(pd.date_range("09:00", "11:25", freq="5min").time) + \
                list(pd.date_range("13:00", "14:45", freq="5min").time):
            rows.append(pd.Timestamp.combine(pd.Timestamp(d).date(), t))
    f = pd.DataFrame({"Date": rows})
    c = 1200 * np.exp(np.cumsum(rng.normal(0, 0.0015, len(f))))
    f["Open"], f["Close"] = c * np.exp(rng.normal(0, 0.0003, len(f))), c
    return f


@pytest.fixture(scope="module")
def tab_setup():
    spot = fake_prices(n_days=10)
    fut = fake_futures(spot)
    j = np.where(spot["pos"].to_numpy() >= 1)[0]
    return spot, fut, execution_table(spot, j, fut)


def test_entry_after_decision_and_mark_not_after_target(tab_setup):
    _, fut, tab = tab_setup
    ok = tab[tab["tradable"]]
    assert len(ok) > 0.9 * len(tab)
    assert (ok["entry_bar"] >= ok["dec_ts"]).all()          # khớp lệnh SAU lúc quyết định
    assert (ok["mark_bar"] <= ok["Date"]).all()             # đánh giá không vượt quá nến cần dự báo
    assert (ok["entry_bar"].dt.normalize() == ok["day"]).all()
    # giá tham chiếu = Close của nến F1M đã đóng trước hoặc đúng lúc quyết định
    f = fut.set_index("Date")
    for _, r in ok.sample(50, random_state=0).iterrows():
        closed = f[(f.index + pd.Timedelta(minutes=5) <= r["dec_ts"]) & (f.index.normalize() == r["day"])]
        assert np.isclose(r["ref_price"], closed["Close"].iloc[-1])


def test_flat_at_end_of_day_and_costs(tab_setup):
    _, _, tab = tab_setup
    sig = np.ones(len(tab), int)                              # luôn BUY: mỗi ngày đúng một lệnh LONG
    r, det = backtest(tab, sig, TC, keep_detail=True)
    tr = det["trades"]
    assert r["Closed_Trades"] == tab["day"].nunique()
    assert (tr["exit_date"].dt.normalize() == tr["entry_date"].dt.normalize()).all()   # không giữ qua đêm
    fee, slip, tax = cost_per_side(1200, TC)
    assert fee == 7250 and slip == 10000 and np.isclose(tax, 0.001 * 1200 * 1e5 * 0.17 * 0.5)
    assert np.isclose(r["Net_PnL_VND"], r["Gross_PnL_VND"] - r["Fees_VND"] - r["Slippage_VND"] - r["Tax_VND"])


def test_notrade_is_zero_and_threshold_blocks_small_forecasts(tab_setup):
    _, _, tab = tab_setup
    assert backtest(tab, np.zeros(len(tab), int), TC)["Net_PnL_VND"] == 0
    sig = make_signals(np.full(len(tab), 1.0), tab["ref_price"].to_numpy(), 0.0, 20.0, TC)   # 1 bps < chi phí
    assert (sig == 0).all()


def test_rf_selection_uses_only_train():
    spot = fake_prices(n_days=60)
    X1, n1 = ohlcv.build(spot)
    X2, n2 = technical.build(spot)
    X = np.column_stack([X1, X2])
    names = [f"ohlcv.{c}" for c in n1] + [f"technical.{c}" for c in n2]
    days = spot["day"].drop_duplicates().sort_values().reset_index(drop=True)
    cfg = {"fixed_groups": ["ohlcv"], "folds": [[str(days[20].date()), str(days[30].date())],
                                               [str(days[30].date()), str(days[40].date())]],
           "rf": {"n_estimators": 10, "max_depth": 3, "min_samples_leaf": 20, "max_features": 0.8,
                  "random_state": 0},
           "block": 12, "repeats": 1, "min_folds": 1, "max_per_group": 3}
    train_end = days[40]
    # đổi toàn bộ dữ liệu SAU train_end: kết quả chọn phải giữ nguyên
    sel_a, _, _ = select_features(spot, X, names, train_end, cfg, log=lambda *_: None)
    Xb = X.copy()
    Xb[(spot["Date"] >= train_end - pd.Timedelta(minutes=5)).to_numpy()] = 123.0
    spot_b = spot.copy()
    spot_b.loc[spot_b["Date"] >= train_end, "Close"] *= 3
    sel_b, _, _ = select_features(spot_b, Xb, names, train_end, cfg, log=lambda *_: None)
    assert sel_a == sel_b
    assert all(n in sel_a for n in names if n.startswith("ohlcv."))
    with pytest.raises(ValueError):
        select_features(spot, X, names, days[35], cfg, log=lambda *_: None)   # fold vượt Train
