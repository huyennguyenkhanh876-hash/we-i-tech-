"""Trang chính: sàn giao dịch thử VN30F1M bằng tiền ảo, có AI gợi ý (màn hình HTML/JS trong Streamlit)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from vn30.m2_6_web_demo import engine as E
from vn30.m2_6_web_demo import ui

ASSETS = Path(__file__).resolve().parents[1] / "assets"


LWC = ASSETS / "lightweight-charts.standalone.production.js"


def _asset_stamp() -> str:
    """Mtime của hai tệp giao diện — dùng làm khoá cache.

    `st.cache_resource` sống suốt tiến trình. Nếu không khoá theo mtime, sửa `trade.html` xong đẩy lên
    Cloud sẽ KHÔNG thấy thay đổi (tiến trình cũ vẫn giữ chuỗi HTML cũ) cho tới khi reboot app. Đã gặp thật.
    """
    return f"{int((ASSETS / 'trade.html').stat().st_mtime_ns)}-{int(LWC.stat().st_mtime_ns)}"


@st.cache_resource(show_spinner=False)
def _template_cached(stamp: str) -> str:
    html = (ASSETS / "trade.html").read_text(encoding="utf-8")
    lwc = LWC.read_text(encoding="utf-8")
    return html.replace("/*__LWC__*/", lwc)


def _template() -> str:
    return _template_cached(_asset_stamp())


@st.cache_data(show_spinner="Đang chuẩn bị phiên…", max_entries=64)
def _payload(version: str, day: str, live: bool) -> dict:
    d = ui.demo()
    nxt = E.forecast_next(d) if live else None
    return E.day_payload(d, day, live_next=nxt)


def _embed(html: str, height: int = 1330) -> None:
    if hasattr(st, "iframe"):                     # Streamlit mới: st.iframe thay cho components.html
        st.iframe(html, height=height)
    else:
        components.html(html, height=height, scrolling=True)


def _html(payload: dict) -> str:
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return _template().replace("/*__DATA__*/", data, 1)


def render():
    st.markdown("<style>.block-container{padding-top:1.2rem; max-width:1280px}</style>", unsafe_allow_html=True)
    ui.setup_page()
    d = ui.demo()
    live = ui.is_live(d)
    days = d.table["day"].drop_duplicates().sort_values(ascending=False).tolist()
    today = d.last_bar.normalize()
    if live and today not in days:                 # đầu phiên: chưa có nến VN30 nào được dự báo
        days = [today] + days
    sig_days = set(d.table.loc[d.table["signal"] != 0, "day"])

    ui.sidebar(d)
    ui.page_header(
        "Sàn giao dịch thử",
        "Đặt lệnh VN30F1M bằng 100 triệu tiền ảo trên dữ liệu nến 5 phút thật; AI gợi ý ngay trong bảng giá, "
        "lệnh khớp theo đúng quy tắc của nghiên cứu (phí, thuế, trượt giá).",
        chips=[(f"Phiên mới nhất: {ui.dmy(today)}", "info"), ("Nguồn dữ liệu: HOSE/HNX qua DNSE", "info"),
               ui.market_status(d)])

    c1, c2 = st.columns([2, 3], vertical_alignment="bottom")
    label = lambda x: ui.dmy(x) + ("  ● LIVE" if live and x == today else "") + \
        ("  ★ AI có tín hiệu" if x in sig_days else "")
    day = c1.selectbox("Chọn phiên để giao dịch thử", days, index=0, format_func=label, key="trade_day")
    is_live_day = live and pd.Timestamp(day) == today
    if is_live_day:
        c2.caption("Phiên đang diễn ra: nến mới được tải từ DNSE mỗi phút. Lệnh của bạn khớp ở giá mở của nến kế "
                   "tiếp khi nến đó xuất hiện. " + ui.live_status())
    elif sig_days:
        c2.caption("Mẹo: AI hiếm khi vào lệnh vì lợi thế dự báo thường nhỏ hơn phí. Các phiên có dấu ★ là lúc AI "
                   "ra tín hiệu MUA/BÁN, nên thử trước để xem AI hành động.")

    try:
        if is_live_day:
            @st.fragment(run_every=15)
            def _live():
                ui.maybe_update()
                p = _payload(ui.data_version(), str(today.date()), True)
                _embed(_html(p))
            _live()
        else:
            p = _payload(ui.data_version(), str(pd.Timestamp(day).date()), False)
            _embed(_html(p))
    except Exception:  # noqa: BLE001
        st.error("Chưa dựng được sàn giao dịch cho phiên này. Vui lòng chọn phiên khác hoặc tải lại trang.")
    st.caption(ui.DISCLAIMER + " Sàn mô phỏng tính phí HNX, phí môi giới, thuế TNCN và trượt giá 1 bước giá, nhưng không tính phí VSDC 2.550 đ mỗi lượt (chiến lược đóng vị thế trong ngày); vì vậy cùng một lệnh của AI ở đây chênh với Table IV của bài báo đúng khoản phí đó.")
