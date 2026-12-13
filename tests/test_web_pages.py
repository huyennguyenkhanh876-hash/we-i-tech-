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

PAGES = ("overview", "charts", "home", "signals", "performance", "strategy", "model", "upload", "trade")


def _run(module: str, timeout: int = 600) -> AppTest:
    at = AppTest.from_string(f"""
import sys; sys.path.insert(0,'src')
from vn30.m2_6_web_demo.views import {module} as V
V.render()
""", default_timeout=timeout).run()
    return at


def _text(at: AppTest) -> str:
    parts = [str(m.value) for m in at.markdown] + [str(c.value) for c in at.caption]
    parts += [str(x.value) for x in at.subheader] + [str(x.value) for x in at.title]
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


def test_signals_page_is_honest_about_missing_levels():
    """Chốt lời / stop-loss chưa có trong nghiên cứu: trang phải nói rõ, không bịa giá."""
    text = _text(rendered("signals")).lower()
    assert "chốt lời" in text and "stop-loss" in text
    assert "chưa có" in text or "không áp dụng" in text or "chưa" in text


def test_prediction_page_only_claims_the_trained_horizon():
    """Khoảng 15 phút chưa huấn luyện xong: trang phải nói chưa có, không hiện số."""
    from vn30.m2_6_web_demo import horizons

    ready = horizons.available()
    assert 5 in ready
    text = _text(rendered("home"))
    assert "5 phút" in text
    if 15 not in ready:
        assert "15" in text          # có nhắc tới, kèm thông báo chưa huấn luyện
        assert "chưa" in text.lower()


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


def test_horizon_registry_and_levels_plug():
    from vn30.m2_6_web_demo import horizons, levels

    reg = horizons.all_options()
    assert 5 in reg and reg[5]["ready"] is True
    assert horizons.template_entry(15)["steps"] == 3
    # Chưa có file mức giá → luồng nối trả None thay vì bịa
    assert levels.for_signal("2026-11-02 09:35", 1) is None
    assert levels.rr_ratio(100, 110, 95, 1) == pytest.approx(2.0)
    assert levels.rr_ratio(100, 90, 105, -1) == pytest.approx(2.0)
