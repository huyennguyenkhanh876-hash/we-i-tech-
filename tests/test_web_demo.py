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
