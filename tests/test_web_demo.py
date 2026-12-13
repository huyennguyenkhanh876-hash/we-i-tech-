"""Web Demo phải tái tạo đúng kết quả bước 5 (không train lại, chỉ nạp gói mô hình)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

torch = pytest.importorskip("torch")

from vn30.m2_6_web_demo import engine as E  # noqa: E402


@pytest.fixture(scope="module")
def demo():
    return E.load_demo(live=False)


def test_predictions_match_step5(demo):
    preds = [pd.read_csv(E.RUN / f"du_bao/BiLSTM_full_seed{s}.csv", parse_dates=["Date"]) for s in range(5)]
    ens = preds[0][["Date"]].assign(r=np.mean([p["pred_logret"] for p in preds], axis=0))
    m = demo.table.merge(ens, on="Date")
    assert len(m) == int(demo.table["in_test"].sum())
    assert np.abs(m["r_hat"] - m["r"]).max() < 1e-6


def test_signals_and_pnl_match_paper(demo):
    saved = pd.read_csv(E.RUN / "test_tin_hieu_va_von.csv", parse_dates=["Date"])
    m = demo.table.merge(saved, on="Date", suffixes=("", "_paper"))
    assert (m["signal"] == m["signal_paper"]).all()
    res = E.run_strategies(demo)
    assert res["BiLSTM"]["summary"]["Net_PnL_VND"] == pytest.approx(-759510.9, abs=1)
    assert res["BiLSTM"]["summary"]["Closed_Trades"] == 2


def test_positions_close_end_of_day(demo):
    t = demo.table
    assert (t.loc[t["last_of_day"], "position"] == 0).all()


def test_money_format_is_thousands_vnd():
    """Mục 9 của bản yêu cầu: tiền hiển thị theo nghìn đồng, kiểu số Việt Nam."""
    from vn30.m2_6_web_demo import ui

    assert ui.money(-759510.9) == "-759,5 nghìn đ"
    assert ui.money(0) == "0,0 nghìn đ"
    assert ui.money(float("nan")) == "–"


def test_analytics_metrics_match_saved_results():
    """Trang Hiệu năng đọc đúng bảng chỉ số đã lưu của bước 5; R² chỉ gắn cho mô hình có dự báo từng seed."""
    from vn30.m2_6_web_demo import analytics as A

    t = A.metrics_table()
    test = t[(t["Mô hình"] == "BiLSTM (đầy đủ đặc trưng)") & t["Đoạn"].str.startswith("Test")].iloc[0]
    assert test["MAE"] == pytest.approx(1.5968995480310915, abs=1e-9)
    assert test["RMSE"] == pytest.approx(2.1962230572307475, abs=1e-9)
    assert 0.0 < test["R2"] < 0.2
    assert t.loc[t["Mô hình"] == "Naive (giữ nguyên giá)", "R2"].notna().all()
    assert t.loc[t["Mô hình"] == "BiLSTM (bộ đặc trưng chọn)", "R2"].isna().all()


def test_analytics_latest_quotes_are_consistent(demo):
    """Giá mới nhất phải khớp nến cuối của chuỗi, và basis = VN30F1M − VN30."""
    from vn30.m2_6_web_demo import analytics as A

    q = A.latest_quotes(demo)
    assert q["spot"]["close"] == pytest.approx(float(demo.spot["Close"].iloc[-1]), abs=1e-9)
    assert q["f1m"]["close"] == pytest.approx(float(demo.fut.dropna(subset=["Close"])["Close"].iloc[-1]), abs=1e-9)
    assert q["basis"] == pytest.approx(q["f1m"]["close"] - q["spot"]["close"], abs=1e-9)


def test_analytics_indicators_and_range(demo):
    """Chỉ báo kỹ thuật bám đúng công thức và không làm mất nến."""
    from vn30.m2_6_web_demo import analytics as A

    spot, fut = A.range_chart(demo, 20)
    assert spot["day"].nunique() == 20 and len(fut) > 0
    ind = A.with_indicators(spot)
    assert len(ind) == len(spot)
    assert 0 <= ind["RSI14"].dropna().iloc[-1] <= 100
    assert ind["SMA20"].dropna().iloc[-1] == pytest.approx(spot["Close"].astype(float).tail(20).mean(), abs=1e-6)


def test_paper_reference_exposes_directional_accuracy():
    """Màn hình giao dịch thử không được gõ cứng 59%/51%: số phải đến từ bảng chỉ số đã lưu."""
    from vn30.m2_6_web_demo import engine as E

    ref = E.paper_reference()
    assert ref is not None
    assert ref["trades"] == 2
    assert 55 < ref["spot_da"] < 65          # VN30 trên Test
    assert 45 < ref["f1m_da"] < 56           # VN30F1M trên Test
