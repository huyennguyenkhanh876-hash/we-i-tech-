"""Khối "Tin tức thị trường" dùng cho trang Tổng quan.

Tách riêng khỏi trang để khi nguồn tin đổi (hoặc nhóm chuyển sang module cảm xúc của Chiến) chỉ phải sửa một chỗ.
Nguyên tắc: tin chỉ để đọc tham khảo — paper kết luận tin tức KHÔNG cải thiện dự báo, nên khối này không sinh
tín hiệu và không được trộn với phần mô hình.
"""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from vn30.m2_6_web_demo import news


@st.cache_data(ttl=600, show_spinner=False)
def _items(limit: int) -> list[dict]:
    return [{"title": h.title, "link": h.link, "group": h.group,
             "when": h.published.strftime("%d/%m %H:%M") if h.published else ""}
            for h in news.headlines(limit)]


def render_block(limit: int = 6) -> None:
    """Hiện tin mới nhất đã lọc; nguồn lỗi thì ẩn khối, không bao giờ làm hỏng trang."""
    try:
        items = _items(limit)
    except Exception:                                    # noqa: BLE001 - nguồn ngoài
        items = []
    if not items:
        return
    st.subheader("Tin tức thị trường")
    st.caption(f"Nguồn: {news.SOURCE} (RSS công khai), lọc theo đúng phạm vi tin của môđun cảm xúc: "
               "vĩ mô/thị trường, doanh nghiệp thuộc rổ VN30 và phái sinh VN30F1M. "
               "Mô hình không dùng tin tức để ra tín hiệu — mục này chỉ để tham khảo.")
    color = {"Phái sinh": "#7C3AED", "Doanh nghiệp VN30": "#2563EB", "Thị trường": "#6B7280"}
    for it in items:
        pill = (f"<span style='display:inline-block;padding:.05rem .45rem;border-radius:999px;font-size:.72rem;"
                f"background:{color.get(it['group'], '#6B7280')}1f;color:{color.get(it['group'], '#6B7280')};"
                f"border:1px solid {color.get(it['group'], '#6B7280')}45'>{html.escape(it['group'])}</span>")
        when = f" <span style='color:rgba(128,128,128,1);font-size:.78rem'>{html.escape(it['when'])}</span>" if it["when"] else ""
        if it["link"]:
            title = f"<a href='{html.escape(it['link'])}' target='_blank' rel='noopener'>{html.escape(it['title'])}</a>"
        else:
            title = html.escape(it["title"])
        st.markdown(f"{pill}&nbsp; {title}{when}", unsafe_allow_html=True)
