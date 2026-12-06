# -*- coding: utf-8 -*-
"""Kiểm tra các quy tắc chống rò rỉ dữ liệu. Chạy: python -m pytest -q

Dùng dữ liệu giả lập (không cần file thật), nên chạy được ở bất kỳ máy nào.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vn30.config import load_config  # noqa: E402
from vn30.m2_2_du_lieu.data import SplitData  # noqa: E402
from vn30.m2_2_du_lieu.features import context, futures, ohlcv, technical  # noqa: E402
from vn30.m2_4_du_bao.metrics import compute_metrics  # noqa: E402
from vn30.m2_4_du_bao.models import MODEL_SPECS, build_model, count_params  # noqa: E402
from vn30.m2_4_du_bao.stats_tests import diebold_mariano  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def fake_prices(n_days=40, seed=0):
    """Phiên giả: sáng 09:15–11:25 (27 nến), chiều 13:00–14:30 (19 nến) + 14:45."""
    rng = np.random.default_rng(seed)
    times = list(pd.date_range("09:15", "11:25", freq="5min").time) + \
        list(pd.date_range("13:00", "14:30", freq="5min").time) + [pd.Timestamp("14:45").time()]
    days = pd.bdate_range("2025-01-02", periods=n_days)
    dates = [pd.Timestamp.combine(d, t) for d in days for t in times]
    close = 1200 * np.exp(np.cumsum(rng.normal(0, 0.0015, len(dates))))
    open_ = close * np.exp(rng.normal(0, 0.0005, len(dates)))
    df = pd.DataFrame({"Date": dates, "Open": open_, "High": np.maximum(open_, close) * 1.001,
                       "Low": np.minimum(open_, close) * 0.999, "Close": close,
                       "Volume": rng.integers(1_000_000, 9_000_000, len(dates)).astype(float)})
    df["day"] = df["Date"].dt.normalize()
    df["pos"] = df.groupby("day").cumcount()
    return df


@pytest.fixture(scope="module")
def setup():
    df = fake_prices()
    X, _ = ohlcv.build(df)
    days = df["day"].drop_duplicates().sort_values().reset_index(drop=True)
    data = SplitData(df, X, days[20], days[30], days[39] + pd.Timedelta(days=1))
    return df, X, data


def test_windows_stay_in_same_day_and_before_target(setup):
    df, _, data = setup
    for split in ("train", "val", "test"):
        for L in (12, 24, 36):
            _, lengths, _ = data.windows(split, L)
            idx = data.idx[split]
            for j, ln in zip(idx, lengths):
                rows = np.arange(j - ln, j)
                assert ln >= 1
                assert (rows < j).all()                                  # chỉ nến quá khứ
                assert (df["day"].iloc[rows] == df["day"].iloc[j]).all()  # không vượt qua ngày


def test_cross_day_windows_use_only_past_rows_and_same_targets(setup):
    """Biến thể lookback dài (bước 5b): cửa sổ được vượt qua ngày nhưng vẫn chỉ dùng nến quá khứ,
    và tập nến cần dự báo giữ nguyên, nên vẫn so được với bước 5."""
    df, X, data = setup
    days = df["day"].drop_duplicates().sort_values().reset_index(drop=True)
    cross = SplitData(df, X, days[20], days[30], days[39] + pd.Timedelta(days=1), cross_day=True)
    L = 200
    for split in ("train", "val", "test"):
        assert np.array_equal(cross.idx[split], data.idx[split])
        Xw, lengths, _ = cross.windows(split, L)
        for k, (j, ln) in enumerate(zip(cross.idx[split], lengths)):
            assert ln == min(j, L)                                       # đủ 200 nến khi có đủ lịch sử
            assert np.array_equal(Xw[k, :ln], cross.feats[j - ln:j])     # đúng các nến liền trước j
    _, ln_test, _ = cross.windows("test", L)
    assert (ln_test == L).all() and (df["day"].iloc[cross.idx["test"][0] - L] != df["day"].iloc[cross.idx["test"][0]])


def test_step5b_changes_only_lookback_and_window():
    s5 = load_config(REPO / "configs" / "5_giao_dich_f1m.yaml")
    s5b = load_config(REPO / "configs" / "5b_giao_dich_f1m_lookback200.yaml")
    diff = {k for k in set(s5) | set(s5b) if s5.get(k) != s5b.get(k)}
    assert diff == {"experiment", "id", "label", "description", "hp_override", "cross_day_window", "xuat_mo_hinh"}
    assert s5b["hp_override"] == {"lookback": 200} and s5b["xuat_mo_hinh"] != s5["xuat_mo_hinh"]


def test_first_candle_of_day_is_never_a_target(setup):
    df, _, data = setup
    for split in ("train", "val", "test"):
        assert (df["pos"].to_numpy()[data.idx[split]] >= 1).all()


def test_splits_are_disjoint_and_ordered(setup):
    _, _, data = setup
    tr, va, te = (data.dates.iloc[data.idx[s]] for s in ("train", "val", "test"))
    assert tr.max() < va.min() and va.max() < te.min()
    assert len(set(data.idx["train"]) & set(data.idx["test"])) == 0


def test_scaler_uses_train_only(setup):
    df, X, data = setup
    X2 = X.copy()
    later = (df["Date"] >= pd.Timestamp(data.bounds[0])).to_numpy()
    X2[later] *= 50.0                       # thay đổi mạnh dữ liệu sau Train
    data2 = SplitData(df, X2, *data.bounds)
    train_rows = ~later
    np.testing.assert_allclose(data.feats[train_rows], data2.feats[train_rows], rtol=1e-6)
    assert data.y_mean == data2.y_mean and data.y_std == data2.y_std


def test_ohlcv_features_do_not_use_future():
    df = fake_prices()
    X1, _ = ohlcv.build(df)
    k = 500
    df2 = df.copy()
    df2.loc[k + 1:, ["Open", "High", "Low", "Close", "Volume"]] *= 1.3   # đổi tương lai sau nến k
    X2, _ = ohlcv.build(df2)
    np.testing.assert_allclose(X1[:k + 1], X2[:k + 1])


def _assert_no_future(builder, df, k, cols=("Open", "High", "Low", "Close", "Volume"), **kw):
    """Đổi mọi dữ liệu SAU dòng k; đặc trưng của các dòng <= k phải giữ nguyên."""
    X1, _ = builder(df, **kw)
    df2 = df.copy()
    df2.loc[k + 1:, list(cols)] *= 1.3
    X2, _ = builder(df2, **kw)
    np.testing.assert_allclose(X1[:k + 1], X2[:k + 1])
    assert np.isfinite(X1).all()


def test_context_features_do_not_use_future():
    df = fake_prices()
    for k in (500, 47 * 10 - 1, 47 * 10, 47 * 10 + 3):   # giữa ngày, nến cuối ngày, nến đầu ngày, đầu ngày
        _assert_no_future(lambda d: context.build(d), df, k)


def test_context_gap_and_session_position():
    df = fake_prices(n_days=3)
    X, cols = context.build(df)
    gap, frac = X[:, 0], X[:, 1]
    day2 = (df["day"] == df["day"].unique()[1]).to_numpy()
    expected = np.log(df.loc[day2, "Close"].iloc[0] / df.loc[df["day"] == df["day"].unique()[0], "Close"].iloc[-1])
    np.testing.assert_allclose(gap[day2], expected)                    # cùng một giá trị cho cả ngày
    assert (gap[df["day"] == df["day"].unique()[0]] == 0).all()        # ngày đầu: không có hôm trước
    assert frac.min() == 0 and frac.max() == 1 and (np.diff(frac[:47]) > 0).all()


def test_technical_features_do_not_use_future():
    df = fake_prices()
    for k in (60, 500, 1200):
        _assert_no_future(lambda d: technical.build(d), df, k)


def fake_futures(df, seed=1):
    """Phái sinh giả: thêm nến 09:00–09:10, bỏ nến 14:30 như dữ liệu thật; OI một giá trị mỗi ngày."""
    rng = np.random.default_rng(seed)
    rows = []
    for d, g in df.groupby("day"):
        pre = pd.date_range(d + pd.Timedelta("09:00:00"), periods=3, freq="5min")
        times = list(pre) + [t for t in g["Date"] if t.strftime("%H:%M") != "14:30"]
        oi = int(rng.integers(30000, 60000))
        for t in times:
            rows.append({"Date": t, "Close": 1200 * np.exp(rng.normal(0, 0.01)),
                         "Volume": float(rng.integers(1, 9000)), "OpenInterest": oi})
    return pd.DataFrame(rows)


def test_futures_features_do_not_use_future(tmp_path):
    df = fake_prices(n_days=10)
    fut = fake_futures(df)
    (tmp_path / "raw").mkdir()
    cfg = {"data": {"futures": "raw/fut.csv"}}

    def build_with(spot, fut_df):
        fut_df.to_csv(tmp_path / "raw" / "fut.csv", index=False)
        return futures.build(spot, cfg, tmp_path)

    X1, cols = build_with(df, fut)
    assert np.isfinite(X1).all() and X1.shape == (len(df), len(cols))
    k = 47 * 6 + 20                                                   # giữa ngày thứ 7
    t_k = df["Date"].iloc[k]
    spot2, fut2 = df.copy(), fut.copy()
    spot2.loc[k + 1:, ["Close"]] *= 1.3
    later = fut2["Date"] > t_k
    fut2.loc[later, ["Close", "Volume"]] *= 1.3
    fut2.loc[fut2["Date"] >= t_k.normalize(), "OpenInterest"] *= 2    # đổi cả OI của ngày hiện tại trở đi
    X2, _ = build_with(spot2, fut2)
    np.testing.assert_allclose(X1[:k + 1], X2[:k + 1])
    miss = X1[:, cols.index("fut_missing")] == 1
    assert (df.loc[miss, "Date"].dt.strftime("%H:%M") == "14:30").all()   # chỉ nến 14:30 bị thiếu
    assert (X1[miss, cols.index("fut_ret")] == 0).all()


def test_sentiment_loader_aligns_by_date_and_rejects_gaps(tmp_path):
    from vn30.m2_3_tinh_cam import sentiment
    df = fake_prices(n_days=2)
    si = df[["Date", "Close"]].copy()
    for i, c in enumerate(sentiment.COLUMNS):
        si[c] = np.arange(len(si)) * (i + 1.0)
    cfg = {"data": {"sentiment": "si.csv"}}
    si.sample(frac=1, random_state=0).to_csv(tmp_path / "si.csv", index=False)   # xáo trộn thứ tự dòng
    X, cols = sentiment.build(df, cfg, tmp_path)
    np.testing.assert_allclose(X[:, 0], np.arange(len(df)))                      # ghép đúng theo Date
    si.iloc[:-1].to_csv(tmp_path / "si.csv", index=False)                        # thiếu một nến
    with pytest.raises(ValueError):
        sentiment.build(df, cfg, tmp_path)
    bad = si.copy()
    bad["Close"] *= 1.01                                                         # Close không khớp file giá
    bad.to_csv(tmp_path / "si.csv", index=False)
    with pytest.raises(ValueError):
        sentiment.build(df, cfg, tmp_path)


def test_naive_has_no_da_and_zero_moves_are_skipped():
    actual = np.array([10.0, 11.0, 11.0, 9.0])
    prev = np.array([10.0, 10.0, 11.0, 10.0])
    m = compute_metrics(actual, prev, prev, has_direction=False)
    assert np.isnan(m["DA"]) and m["n_moves"] == 2
    pred = np.array([10.5, 10.5, 11.5, 10.5])
    m = compute_metrics(actual, pred, prev)
    # chỉ tính 2 nến có biến động: nến 2 (thật tăng, dự báo tăng: đúng), nến 4 (thật giảm, dự báo tăng: sai)
    assert m["DA"] == pytest.approx(50.0)


def test_lstm_and_bilstm_differ_only_in_direction():
    hp = dict(lookback=24, hidden=32, dropout=0.1, lr=1e-3)
    lstm, bi = build_model("LSTM", hp, 5), build_model("BiLSTM", hp, 5)
    assert lstm.rnn.hidden_size == bi.rnn.hidden_size and not lstm.bidirectional and bi.bidirectional
    matched = build_model("LSTM_matched", hp, 5)
    assert abs(count_params(matched) - count_params(bi)) / count_params(bi) < 0.05
    assert set(MODEL_SPECS) == {"RNN", "LSTM", "LSTM_matched", "BiLSTM"}


def test_diebold_mariano_detects_clear_difference():
    rng = np.random.default_rng(1)
    a = np.abs(rng.normal(0, 1, 2000))
    assert diebold_mariano(a, a + 0.5)["p_value"] < 1e-6
    assert diebold_mariano(a, a[::-1])["p_value"] > 0.01


def test_fixed_hyperparams_come_from_step1_test_lock(tmp_path):
    import json
    from vn30.m2_4_du_bao.pipeline import load_fixed_hyperparams
    hp = {"lookback": 24, "hidden": 64, "dropout": 0.2, "lr": 0.0005}
    step1 = "1_so_sanh_mo_hinh"
    (tmp_path / step1).mkdir()
    with pytest.raises(SystemExit):                       # chưa chạy bước 1 thật thì bước 2 không được chạy
        load_fixed_hyperparams(tmp_path, step1, ["BiLSTM"], quick=False)
    (tmp_path / step1 / "TEST_LOCK.json").write_text(json.dumps({"best_hp": {"BiLSTM": hp, "LSTM": hp}}))
    got, _ = load_fixed_hyperparams(tmp_path, step1, ["BiLSTM"], quick=False)
    assert got == {"BiLSTM": hp}


ABLATION = ["1_so_sanh_mo_hinh", "2_them_chi_bao_ky_thuat", "3_them_phai_sinh", "4_them_tin_tuc"]


def test_ablation_chain_shares_protocol_and_adds_one_group():
    """Chuỗi ablation: cùng giao thức, cùng tham số bước 1, mỗi bước thêm đúng MỘT nhóm, so với bước liền trước."""
    from vn30.config import protocol_diff
    cfgs = [load_config(REPO / "configs" / f"{e}.yaml") for e in ABLATION]
    for name, c in zip(ABLATION, cfgs):
        assert c["experiment"] == name
        assert protocol_diff(c, cfgs[0]) == []
    assert cfgs[0]["hyperparams_from"] is None and cfgs[0]["compare_with"] is None   # bước 1 tự chọn tham số
    for prev, cur in zip(cfgs, cfgs[1:]):
        assert cur["hyperparams_from"] == ABLATION[0]
        assert cur["compare_with"] == prev["experiment"]
        assert cur["features"][:-1] == prev["features"] and len(cur["features"]) == len(prev["features"]) + 1
        assert cur["models"] == ["Naive", "BiLSTM"]


def test_renaming_steps_keeps_design_fingerprint():
    """Đổi tên bước không được đổi dấu vân tay (mã cố định `id`), nếu không TEST_LOCK sẽ coi là thiết kế mới."""
    from vn30.config import design_view, experiment_registry
    reg = experiment_registry(REPO / "configs")
    v = design_view(load_config(REPO / "configs" / "3_them_phai_sinh.yaml"), reg)
    assert v["experiment"] == "e3" and v["hyperparams_from"] == "e1"
    assert {r["id"] for r in reg.values()} == {"e1", "e1b", "e2", "e3", "e3b", "e4", "e5", "e5b"}


def test_tree_lags_use_only_past_rows_of_same_day(setup):
    """Đầu vào của LightGBM/Random Forest: khối k là nến thứ k+1 trước nến cần dự báo, cùng ngày; thiếu thì NaN."""
    df, _, data = setup
    F, L = data.n_features, 12
    for split in ("train", "val", "test"):
        X, ys = data.lags(split, L)
        _, _, yw = data.windows(split, L)
        assert np.array_equal(ys, yw)                                   # cùng biến mục tiêu với mạng nơ-ron
        for r, j in enumerate(data.idx[split]):
            for k in range(L):
                block = X[r, k * F:(k + 1) * F]
                if k + 1 <= data.pos[j]:
                    assert np.array_equal(block, data.feats[j - k - 1])
                    assert df["day"].iloc[j - k - 1] == df["day"].iloc[j]
                else:
                    assert np.isnan(block).all()


def test_reduced_budget_only_changes_budget_keys():
    """--budget reduced chỉ đổi lưới, khung train, bậc ARIMA, seed; dữ liệu, cách chia, đặc trưng, mô hình,
    walk-forward và kiểm định giữ nguyên. Bước 5 giữ seed cuối riêng của nó."""
    budget_keys = {"grid", "train", "arima_orders", "seeds"}
    for name in ["1_so_sanh_mo_hinh", "3_them_phai_sinh", "5_giao_dich_f1m"]:
        full = load_config(REPO / "configs" / f"{name}.yaml")
        red = load_config(REPO / "configs" / f"{name}.yaml", "reduced")
        changed = {k for k in set(full) | set(red) if full.get(k) != red.get(k)}
        assert changed <= budget_keys, (name, changed)
        assert red["train"]["max_epochs"] < full["train"]["max_epochs"]
    s5_full = load_config(REPO / "configs" / "5_giao_dich_f1m.yaml")
    s5_red = load_config(REPO / "configs" / "5_giao_dich_f1m.yaml", "reduced")
    assert s5_red["seeds"]["final"] == s5_full["seeds"]["final"]


def test_hp_key_of_neural_models_unchanged():
    from vn30.utils import hp_key
    assert hp_key({"lookback": 24, "hidden": 64, "dropout": 0.2, "lr": 0.001}) == "L24_h64_d0.2_lr0.001"
    assert hp_key({"lookback": 12, "num_leaves": 15, "lr": 0.05}) == "lookback12_num_leaves15_lr0.05"


def test_ml_baselines_share_protocol_and_leave_other_fingerprints_alone():
    """Bước 1b/3b: cùng giao thức, cùng đặc trưng với bước làm mốc, nằm ngoài chuỗi ablation; khóa của mô hình cây
    không lọt vào dấu vân tay của các bước 1–5 (nếu lọt, TEST_LOCK cũ sẽ coi là thiết kế mới)."""
    from vn30.config import design_view, protocol_diff
    sys.path.insert(0, str(REPO / "scripts"))
    from run_ablation import ablation_chain, ml_baselines
    s1, s3 = (load_config(REPO / "configs" / f"{e}.yaml") for e in ("1_so_sanh_mo_hinh", "3_them_phai_sinh"))
    b1, b3 = (load_config(REPO / "configs" / f"{e}.yaml") for e in ("1b_hoc_may_ohlcv", "3b_hoc_may_phai_sinh"))
    assert protocol_diff(b1, s1) == [] and protocol_diff(b3, s3) == []
    assert b1["features"] == s1["features"] and b3["features"] == s3["features"]
    assert b1["compare_with"] == s1["experiment"] and b3["compare_with"] == s3["experiment"]
    assert b3["hyperparams_from"] == b1["experiment"]
    assert [p.stem for p in ablation_chain()] == ABLATION
    assert [p.stem for p in ml_baselines()] == ["1b_hoc_may_ohlcv", "3b_hoc_may_phai_sinh"]
    assert "grid_tree" not in design_view(s1) and "grid_tree" in design_view(b1)


def test_protocol_diff_detects_changed_seeds():
    from vn30.config import protocol_diff
    a = load_config(REPO / "configs" / "2_them_chi_bao_ky_thuat.yaml")
    b = load_config(REPO / "configs" / "1_so_sanh_mo_hinh.yaml")
    b["seeds"] = {**b["seeds"], "final": [0, 1]}
    assert protocol_diff(a, b) == ["seeds"]
