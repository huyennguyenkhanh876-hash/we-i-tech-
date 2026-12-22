"""Mọi trang của Web Demo phải render được, không lộ traceback, và các luồng "sẵn để nối" phải trung thực.

Chạy: .venv/bin/python -m pytest -q tests/test_web_pages.py
"""
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = ("overview", "charts", "home", "multi_horizon", "signals", "module6", "performance",
         "strategy", "model", "upload", "trade")


def _run(module: str, timeout: int = 600) -> AppTest:
    at = AppTest.from_string(f"""
import sys; sys.path.insert(0,'src')
from vn30.m2_6_web_demo.views import {module} as V
V.render()
""", default_timeout=timeout).run()
    return at


def _text(at: AppTest) -> str:
    """Mọi chữ hiển thị trên trang, kể cả hộp info/warning/success/error."""
    parts = [str(m.value) for m in at.markdown] + [str(c.value) for c in at.caption]
    parts += [str(x.value) for x in at.subheader] + [str(x.value) for x in at.title]
    for box in (at.info, at.warning, at.success, at.error):
        parts += [str(x.value) for x in box]
    return "\n".join(parts)


@lru_cache(maxsize=None)
def rendered(module: str) -> AppTest:
    """Mỗi trang chỉ render một lần cho cả phiên test (nạp mô hình rất đắt)."""
    return _run(module)


def test_all_pages_render_without_exception():
    for name in PAGES:
        at = rendered(name)
        assert len(at.exception) == 0, (name, [str(e.value) for e in at.exception])


def test_no_page_leaks_a_python_traceback():
    for name in PAGES:
        text = _text(rendered(name))
        for bad in ("Traceback", "AttributeError", "KeyError", "ZeroDivisionError"):
            assert bad not in text, (name, bad)


def test_strategy_page_uses_one_money_unit():
    """Trang Hiệu quả kể chuyện 100 triệu: bảng, biểu đồ và thẻ phải cùng một đơn vị, có nhãn rõ."""
    at = rendered("strategy")
    cols = [c for df in at.dataframe for c in list(df.value.columns)]
    money_cols = [c for c in cols if "Lãi/lỗ ròng" in c]
    assert money_cols, cols
    assert all("triệu đồng" in c for c in money_cols), money_cols
    assert not any(c.endswith("(đ)") for c in cols), cols


def test_signals_page_keeps_paper_strategy_without_sl_tp():
    """Trang Tín hiệu của bài báo phải nói rõ không dùng SL/TP và trỏ sang module 6."""
    text = _text(rendered("signals")).lower()
    assert "chốt lời" in text and "cắt lỗ" in text
    assert "module 6" in text


def test_module6_page_separates_itself_from_the_paper():
    """Trang module 6 phải nói rõ là mô phỏng giao dịch của lớp tín hiệu (RQ5) và nêu giai đoạn Val_Select."""
    text = _text(rendered("module6"))
    assert "RQ5" in text and "mô phỏng giao dịch theo tín hiệu AI" in text
    assert "Val_Select" in text
    assert "module 6" in text.lower()


def test_module6_data_matches_the_handover_files():
    """Số trên web phải đúng tệp bàn giao của module 6 (không gõ tay, không làm tròn khác nguồn).

    Tệp bàn giao được chạy bằng "bộ quy tắc ban đầu" (khóa `bai_bao`); bộ chốt v1.1.0 chạy cùng động cơ nhưng chặt hơn
    (không mở lệnh sau 14:15, chờ 2 nến sau stop-loss, SL/TP theo High/Low) nên ít lệnh hơn.
    """
    from vn30.m2_6_web_demo import module6 as M

    # --- bộ quy tắc ban đầu: chạy trên tín hiệu BiLSTM 5 phút thống nhất
    sig = M.signals("bai_bao")
    assert len(sig) == 33
    assert int(sig["SL"].notna().sum()) == 24          # chỉ dòng đủ xác nhận mới có kế hoạch rủi ro
    assert set(sig.loc[sig["SL"].notna(), "R/R"].unique()) == {2.0}
    comp = M.comparison("bai_bao")
    ai = comp[comp["strategy"] == "ai_bilstm"].iloc[0]
    assert ai["net_pnl_vnd"] == pytest.approx(2656318.55, abs=0.05)
    assert int(ai["total_trades"]) == 13
    assert M.trades("ai_bilstm", "bai_bao").shape[0] == 13

    # --- bộ chốt v1.1.0 (mặc định): cùng động cơ, quy tắc chặt hơn
    assert M.DEFAULT_RULE_SET == "chot"
    assert set(M.RULE_SETS) == {"chot", "bai_bao"}
    comp_chot = M.comparison()
    ai_chot = comp_chot[comp_chot["strategy"] == "ai_bilstm"].iloc[0]
    assert ai_chot["net_pnl_vnd"] == pytest.approx(3374292.30, abs=0.05)
    assert int(ai_chot["total_trades"]) == 12
    assert M.trades("ai_bilstm").shape[0] == 12

    # --- đối chiếu bộ dự báo 5 phút và khung thời gian hiển thị
    assert M.replication()["all_match"] is True
    start, end = M.period()
    assert f"{start:%d/%m/%Y}" == "03/09/2026"
    assert f"{end:%d/%m/%Y}" == "04/12/2026"


def test_prediction_page_points_to_the_multi_horizon_page():
    """Trang Dự báo của bài báo chỉ nói khung 5 phút và trỏ sang module 5 cho ba khung 30/60 phút."""
    from vn30.m2_6_web_demo import horizons

    assert list(horizons.available()) == [5]
    text = _text(rendered("home"))
    assert "5 phút" in text
    assert "15 phút" not in text          # không còn hứa khung chưa có mô hình
    assert "module 5" in text.lower()


def test_multi_horizon_page_shows_three_models():
    """Ba mô hình đa khung 5m / 30m / 60m phải hiện đủ và nêu rõ bộ đặc trưng price-only."""
    at = rendered("multi_horizon")
    cards = [str(m.value) for m in at.markdown if "class='vf-hcard'" in str(m.value)]
    assert len(cards) == 3, len(cards)
    for name in ("BiLSTM", "PatchTST", "TiDE"):
        assert any(name in x for x in cards), name
    text = _text(at).lower()
    assert "price-only" in text or "giá & phái sinh" in text
    assert "hai cổng" in text or "cổng 1" in text


def test_unified_forecasts_come_from_locked_bundles():
    """Adapter chỉ suy luận từ gói đã khóa: đủ 3 khung 5m/30m/60m, tín hiệu hợp lệ, dự báo quanh giá hiện tại."""
    from vn30.m2_6_web_demo import forecast_models as FM

    items = FM.all_forecasts()
    assert len(items) == 3
    for f in items:
        assert "error" not in f, f
        assert f["signal"] in {"BUY", "SELL", "HOLD"}
        assert abs(f["spot_forecast"] / f["anchor_spot_close"] - 1) < 0.02
        assert f["minutes"] in (5, 30, 60)
        assert f["feature_set"] == "price_only"


def test_unified_metrics_match_exported_models():
    """Số trên web phải đúng tệp chỉ số đã xuất từ bộ ba mô hình thống nhất (5m/30m/60m)."""
    from vn30.m2_6_web_demo import forecast_models as FM

    m = FM.metrics()
    assert len(m) == 6
    spot = m[(m["market"] == "spot")].set_index("model")["direction_accuracy"]
    assert spot["BiLSTM"] == pytest.approx(0.594785059901339, abs=1e-6)
    assert spot["PatchTST"] == pytest.approx(0.5601469237832874, abs=1e-6)
    assert spot["TiDE"] == pytest.approx(0.5541125541125541, abs=1e-6)


def test_realtime_data_comes_from_the_dnse_api():
    """Dữ liệu realtime phải lấy bằng gọi API công khai, không đọc tệp tĩnh."""
    from vn30.m2_2_du_lieu import dnse

    assert dnse.URL.startswith("https://services.entrade.com.vn/chart-api/")
    assert "resolution=5" in dnse.URL


def test_overview_and_model_do_not_hardcode_statistics():
    """Số thống kê phải đến từ kết quả đã lưu, không gõ cứng trong trang."""
    from vn30.m2_6_web_demo import analytics as A

    test_row = A.metrics_table()
    mae = test_row[(test_row["Mô hình"] == "BiLSTM (đầy đủ đặc trưng)")
                   & test_row["Đoạn"].astype(str).str.startswith("Test")]["MAE"].iloc[0]
    assert mae == pytest.approx(1.5969, abs=1e-4)
    # Trang Hiệu năng phải hiện đúng giá trị đã lưu này.
    assert "1,5969" in _text(rendered("performance"))


def test_news_filtering_rules():
    from vn30.m2_6_web_demo import news

    assert news.classify("VN30F1M đáo hạn tuần này") == "Phái sinh"
    assert news.classify("HPG báo lãi quý IV") == "Doanh nghiệp VN30"
    assert news.classify("Khối ngoại bán ròng phiên thứ ba") == "Thị trường"
    assert news.classify("Giá vàng thế giới tăng mạnh") is None


def test_horizon_registry():
    from vn30.m2_6_web_demo import horizons

    reg = horizons.all_options()
    assert 5 in reg and reg[5]["ready"] is True
    assert horizons.template_entry(15)["steps"] == 3
