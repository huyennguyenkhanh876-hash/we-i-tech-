"""Trang "Dự báo đa khung (module 5)": ba mô hình của module [5] cho 3 khung 5 / 30 / 60 phút.

Ba mô hình KHÁC kiến trúc, KHÔNG phải một mô hình chạy ba khung, và được đánh giá trên giai đoạn khác
nhau — trang phải nói rõ để người xem không so sánh sai. Số liệu đọc từ gói deployment đã khóa
(models/v12/<khung>/), không train lại.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vn30.m2_6_web_demo import engine as E
from vn30.m2_6_web_demo import ui
from vn30.m2_6_web_demo import v12

SIGN = {"BUY": 1, "SELL": -1, "HOLD": 0}
COLORS = {"BiLSTM": ui.TEAL, "PatchTST": "#7C3AED", "TiDE": "#D97706"}


@st.cache_data(show_spinner="Đang chạy ba mô hình…", ttl=300)
def _forecasts(version: str) -> list[dict]:
    return v12.all_forecasts()


def _cards(items: list[dict]) -> None:
    cols = st.columns(len(items))
    for col, f in zip(cols, items):
        with col:
            if "error" in f:
                st.markdown(
                    "<div class='vf-hcard'>"
                    f"<div class='vf-hcard-top'><span class='vf-hcard-name'>{ui.esc(f.get('model', '?'))}"
                    f" · lỗi</span></div>"
                    f"<div class='vf-hcard-note'>Không tính được dự báo cho khung {f['minutes']} phút.</div>"
                    "</div>", unsafe_allow_html=True)
                if ui.expert():
                    st.caption(f"Chi tiết: {f['error'][:200]}")
                continue
            sig = SIGN.get(f["signal"], 0)
            label, color, _desc = ui.action_of(sig, 0)
            delta = float(f["spot_forecast"]) - float(f["anchor_spot_close"])
            kind = "up" if delta >= 0 else "down"
            mark = "▲" if delta >= 0 else "▼"
            pct_txt = ui.pct(100 * float(f["spot_log_return"]), 2, sign=True)
            delta_txt = f"{ui.num(delta, 1)} điểm ({pct_txt})"
            st.markdown(
                "<div class='vf-hcard'>"
                f"<div class='vf-hcard-top'><span class='vf-hcard-name'>{ui.esc(f['model'])}</span>"
                f"<span class='vf-hcard-horizon'>{int(f['minutes'])} phút</span></div>"
                f"<div class='vf-hcard-price'>{ui.num(f['spot_forecast'], 1)}</div>"
                "<div class='vf-hcard-chips'>"
                f"<span class='k-chip {kind}' style='background:{ui.PALE if kind == 'up' else '#FEE2E2'};"
                f"color:{'#166534' if kind == 'up' else '#B91C1C'}'>{mark} {ui.esc(delta_txt)}</span>"
                f"<span class='vf-pill' style='background:{color}22;color:{color};"
                f"border:1px solid {color}55'>{ui.esc(label)}</span></div>"
                f"<div class='vf-hcard-note'>VN30F1M kỳ vọng {ui.num(f['expected_points'], 2)} điểm · "
                f"nến đích {f['target_ts']:%H:%M} · "
                + ("có tin" if f.get("sentiment_covered") else "chưa có tin")
                + "</div></div>", unsafe_allow_html=True)


def _chart(items: list[dict]) -> None:
    feats, spot, _fut = v12.features(items[0]["horizon"])
    tail = spot.tail(60).copy()
    fig = go.Figure(go.Candlestick(x=tail["Bar_Start"], open=tail["Open"], high=tail["High"],
                                   low=tail["Low"], close=tail["Close"], name="VN30",
                                   increasing_line_color=ui.UP, decreasing_line_color=ui.DOWN))
    for f in items:
        if "error" in f:
            continue
        color = COLORS.get(f["model"], "#6B7280")
        fig.add_trace(go.Scatter(x=[tail["Bar_Start"].iloc[-1], pd.Timestamp(f["target_ts"])],
                                 y=[f["anchor_spot_close"], f["spot_forecast"]], mode="lines+markers",
                                 name=f"{f['model']} · {f['minutes']} phút",
                                 line=dict(color=color, width=2, dash="dot"), marker=dict(size=7)))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.18),
                      xaxis_rangeslider_visible=False, yaxis_title="Điểm VN30")
    fig.update_xaxes(rangebreaks=[dict(bounds=[11.5, 13], pattern="hour"), dict(bounds=[15, 9], pattern="hour")])
    st.plotly_chart(ui.plotly_theme(fig), use_container_width=True)


def render():
    ui.setup_page()
    d = ui.demo()
    ui.sidebar(d)
    ui.page_header(
        "Dự báo đa khung (module 5)",
        "Ba mô hình của module <b>[5] Module dự báo chỉ số VN30</b> cho ba khung 5 / 30 / 60 phút. Mỗi khung là "
        "<b>một kiến trúc khác nhau</b>, dùng đặc trưng riêng và được khóa riêng — không phải cùng một mô hình "
        "chạy ba khung.",
        chips=[(f"Nến 5 phút mới nhất: {ui.hhmm(d.last_bar)} · {ui.dmy(d.last_bar)}", "info"),
               ("Ba kiến trúc: BiLSTM · PatchTST · TiDE", "info"),
               ui.market_status(d)])

    try:
        with st.spinner("Đang chạy ba mô hình đa khung…"):
            items = _forecasts(ui.data_version())
    except Exception:                                     # noqa: BLE001
        st.error("Chưa nạp được ba mô hình của module 5. Vui lòng tải lại trang.")
        ui.footer()
        return
    if not items:
        st.info("Chưa có gói mô hình nào của module 5 trong thư mục models/v12.")
        ui.footer()
        return

    try:
        stt = v12.news_stats()
        if stt["n"]:
            st.caption(f"Bảng tin đang dùng: **{stt['n']:,} bài**, {stt['from']:%d/%m/%Y}–{stt['to']:%d/%m/%Y} "
                       "(tách từ master ở thư mục [3.3.3]).".replace(",", "."))
    except Exception:                                     # noqa: BLE001
        pass
    first = items[0]
    if "error" not in first:
        st.caption(f"Nến 5 phút cuối cùng: **{pd.Timestamp(first['bar_ts']):%d/%m/%Y %H:%M}** "
                   f"(dữ liệu đóng lúc {pd.Timestamp(first['dec_ts']):%H:%M}) · mỗi khung dự báo cho nến cách đó "
                   f"đúng số phút của khung.")
    _cards(items)
    if all("error" in f for f in items):
        st.warning("Chưa chạy được mô hình module 5 trên môi trường này; các mục còn lại vẫn dùng được.")
        with st.expander("Chi tiết kỹ thuật của lỗi"):
            for f in items:
                st.code(f"{f['horizon']}: {f['error'][:400]}", language=None)

    out_of_session = [f for f in items if "error" not in f
                      and not _in_session(f["target_ts"], items[0]["horizon"])]
    if out_of_session:
        st.info("Một số khung vượt quá giờ đóng cửa phiên (14:45), nên mốc đích nằm ngoài phiên hôm nay. "
                "Chiến lược trong nghiên cứu đóng vị thế ở cuối phiên, vì vậy các mốc đó chỉ để tham khảo.")

    st.subheader("Biểu đồ dự báo")
    try:
        _chart(items)
    except Exception:                                     # noqa: BLE001
        st.caption("Chưa vẽ được biểu đồ dự báo.")

    st.subheader("Bảng so sánh ba khung")
    rows = []
    for f in items:
        if "error" in f:
            rows.append({"Khung": f"{f.get('model', '?')} · {f['minutes']} phút", "Tín hiệu": "lỗi",
                         "VN30 dự báo": "–", "F1M kỳ vọng (điểm)": "–", "Ngưỡng mua (điểm)": "–",
                         "Ngưỡng bán (điểm)": "–", "Giai đoạn đánh giá": "–"})
            continue
        rows.append({"Khung": f"{f['model']} · {f['minutes']} phút",
                     "Tín hiệu": {"BUY": "MUA", "SELL": "BÁN", "HOLD": "ĐỨNG NGOÀI"}.get(f["signal"], "–"),
                     "VN30 dự báo": ui.num(f["spot_forecast"], 2),
                     "F1M kỳ vọng (điểm)": ui.num(f["expected_points"], 2),
                     "Ngưỡng mua (điểm)": ui.num(f["buy_hurdle"], 2),
                     "Ngưỡng bán (điểm)": ui.num(f["sell_hurdle"], 2),
                     "Giai đoạn đánh giá": f["evaluation"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.caption("Tín hiệu chỉ vào lệnh khi biến động kỳ vọng của VN30F1M vượt ngưỡng chi phí cộng biên an toàn; "
               "vì vậy phần lớn thời gian kết quả là ĐỨNG NGOÀI. Đây là quyết định thô, không phải lệnh khớp được.")

    _footnotes(items)
    ui.footer()


def _in_session(ts, horizon: str) -> bool:
    """Mốc đích có còn trong phiên giao dịch không (dùng đúng khung phiên của engine)."""
    try:
        eng = v12.engine_for(horizon)
        clock = pd.Timestamp(ts).strftime("%H:%M")
        return any(start <= clock <= end for start, end in eng.SESSIONS)
    except Exception:                                     # noqa: BLE001
        return True


def _footnotes(items: list[dict]) -> None:
    with st.expander("Vì sao kết quả ba khung khác nhau, và đọc thế nào"):
        st.markdown(
            "- **Khác kiến trúc, khác đặc trưng**: BiLSTM (5 phút, 25 đặc trưng), PatchTST (30 phút, 15 đặc trưng), "
            "TiDE (60 phút, 25 đặc trưng). Không mô hình nào là bản mở rộng của mô hình kia.\n"
            "- **Khác giai đoạn đánh giá**: h5 và h30 xếp hạng trên Val_Select (01/09–05/12/2026); "
            "h60 đánh giá trên Historical Test (holdout). Vì vậy không cộng/so trực tiếp ba con số như cùng một Test.\n"
            "- **Tin tức**: bảng tin FiNTA của nhóm (11.856 bài, 20/12/2022–04/12/2026) đã được nối vào đặc trưng. "
            "Nến **sau 04/12/2026 chưa có tin**, nên với các nến đó đặc trưng cảm xúc nhận trung vị lúc huấn luyện; "
            "thẻ số liệu ghi rõ nến đang dùng tin hay không. Cập nhật bảng tin là số tự đổi, không phải sửa code.\n"
            "- **Không phải mô hình của bài báo**: mô hình bước 5 (bài báo) hiển thị ở trang Dự báo VN30 và "
            "trang Hiệu quả chiến lược; đây là module [5] phiên bản V12 do nhóm huấn luyện sau.")
        try:
            st.dataframe(v12.meta_table(), hide_index=True, use_container_width=True)
        except Exception:                                 # noqa: BLE001
            st.caption("Chưa đọc được thông tin gói mô hình.")
        try:
            st.page_link("hieu-nang", label="Xem chỉ số đúng hướng / MAE / R² của ba khung")
        except Exception:                                 # noqa: BLE001 - ngoài app đa trang
            st.caption("Chỉ số của ba khung nằm ở trang Hiệu năng mô hình.")
