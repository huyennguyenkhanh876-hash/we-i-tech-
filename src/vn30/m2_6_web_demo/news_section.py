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
    hs = news.headlines(limit)
    stamps = [h.published.timestamp() for h in hs if h.published]
    latest = max(stamps) if stamps else None
    out = []
    for h in hs:
        fresh = bool(h.published and latest is not None and latest - h.published.timestamp() <= 6 * 3600)
        out.append({"title": h.title, "link": h.link, "group": h.group,
                    "when": h.published.strftime("%d/%m %H:%M") if h.published else "",
                    "fresh": fresh})
    return out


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
    rows = []
    for it in items:
        c = color.get(it["group"], "#6B7280")
        badge = (f"<span class='vf-news-badge' style='background:{c}1f;color:{c};"
                 f"border:1px solid {c}45'>{html.escape(it['group'])}</span>")
        fresh = "<span class='vf-news-fresh'>Mới</span>" if it.get("fresh") else ""
        if it["link"]:
            link = html.escape(it["link"])
            title = (f"<a class='vf-news-title' href='{link}' target='_blank' rel='noopener'>"
                     f"{html.escape(it['title'])}</a>")
            read = f"<a href='{link}' target='_blank' rel='noopener'>Đọc bài gốc ↗</a>"
        else:
            title = f"<span class='vf-news-title'>{html.escape(it['title'])}</span>"
            read = ""
        meta_bits = [html.escape(news.SOURCE)]
        if it["when"]:
            meta_bits.append(html.escape(it["when"]))
        meta = " · ".join(meta_bits)
        rows.append(f"<div class='vf-news-item'><div>"
                    f"<div class='vf-news-head'>{badge}{fresh}</div>{title}"
                    f"<div class='vf-news-meta'><span>{meta}</span>{read}</div>"
                    f"</div></div>")
    st.markdown("<div class='vf-card vf-news-card'>" + "".join(rows) + "</div>", unsafe_allow_html=True)
