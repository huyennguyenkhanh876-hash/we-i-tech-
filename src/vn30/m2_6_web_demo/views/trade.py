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


@st.cache_resource(show_spinner=False)
def _template() -> str:
    html = (ASSETS / "trade.html").read_text(encoding="utf-8")
    lwc = (ASSETS / "lightweight-charts.standalone.production.js").read_text(encoding="utf-8")
    return html.replace("/*__LWC__*/", lwc)


@st.cache_data(show_spinner="Đang chuẩn bị phiên…", max_entries=64)
def _payload(version: str, day: str, live: bool) -> dict:
    d = ui.demo()
    nxt = E.forecast_next(d) if live else None
    return E.day_payload(d, day, live_next=nxt)


def _html(payload: dict) -> str:
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return _template().replace("/*__DATA__*/", data, 1)


def render():
    st.markdown("<style>.block-container{padding-top:1.2rem; max-width:1280px}</style>", unsafe_allow_html=True)
    d = ui.demo()
    live = ui.is_live(d)
    days = d.table["day"].drop_duplicates().sort_values(ascending=False).tolist()
    sig_days = set(d.table.loc[d.table["signal"] != 0, "day"])

    c1, c2 = st.columns([2, 3], vertical_alignment="bottom")
    label = lambda x: ui.dmy(x) + ("  ★ AI có tín hiệu" if x in sig_days else "") + \
        ("  · LIVE" if live and x == d.last_bar.normalize() else "")
    day = c1.selectbox("Chọn phiên để giao dịch thử", days, index=0, format_func=label, key="trade_day")
    if sig_days:
        c2.caption("Mẹo: AI hiếm khi vào lệnh vì lợi thế dự báo thường nhỏ hơn phí. Các phiên có dấu ★ là lúc AI "
                   "ra tín hiệu MUA/BÁN, nên thử trước để xem AI hành động.")
    is_live_day = live and pd.Timestamp(day) == d.last_bar.normalize()
    version = st.session_state.get("data_version", "")

    def _show():
        p = _payload(version, str(pd.Timestamp(day).date()), is_live_day)
        components.html(_html(p), height=1010, scrolling=True)

    if is_live_day:
        st.fragment(run_every=300)(_live_refresh(_show))()
    else:
        _show()
    st.caption(ui.DISCLAIMER)


def _live_refresh(show):
    def inner():
        if ui.now_vn() - ui.demo().last_bar > pd.Timedelta(minutes=10):
            ui.update_data()
        show()
    return inner
