"""Trang "Dữ liệu thị trường": tra cứu nến 5 phút VN30 / VN30F1M — cơ sở của mọi phân tích và dự báo."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from vn30.m2_6_web_demo import analytics as A
from vn30.m2_6_web_demo import engine as E
from vn30.m2_6_web_demo import ui

WARMUP = 200            # số nến lấy thêm trước khoảng lọc để chỉ báo đủ khởi động
TABLE_ROWS = 500        # số dòng gần nhất hiển thị trong bảng
INDICATORS = ["SMA10", "SMA20", "SMA50", "RSI", "MACD", "Ichimoku"]
SERIES = {"VN30": "spot", "VN30F1M": "fut"}
RANGEBREAKS = [dict(bounds=[11.5, 13], pattern="hour"), dict(bounds=[15, 9], pattern="hour")]
VOLUME_COLOR = "#94A3B8"


# ----------------------------------------------------------------------------- dữ liệu
@st.cache_data(show_spinner=False, max_entries=8)
def _bars(which: str, start: str, end: str, version: str, _d: E.Demo) -> pd.DataFrame:
    """Nến trong khoảng [start, end] + ~200 nến trước đó, kèm chỉ báo tính trên chuỗi mở rộng.

    Chỉ báo phải tính trên chuỗi dài hơn khoảng hiển thị (SMA50, Ichimoku 52+26 nến) nên phần đệm
    được tính luôn ở đây rồi mới cắt khi vẽ. `_d` không tham gia khóa cache; phiên bản dữ liệu thì có.
    """
    src = (_d.spot if which == "spot" else _d.fut).dropna(subset=["Open", "High", "Low", "Close"])
    src = src.sort_values("Date").reset_index(drop=True)
    lo = pd.Timestamp(start).normalize()
    hi = pd.Timestamp(end).normalize() + pd.Timedelta(days=1)
    idx = np.where((src["Date"] >= lo) & (src["Date"] < hi))[0]
    if len(idx) == 0:
        return src.iloc[0:0].reset_index(drop=True)
    a = max(0, int(idx[0]) - WARMUP)
    ext = src.iloc[a:int(idx[-1]) + 1].reset_index(drop=True)
    return A.with_indicators(ext)


# ----------------------------------------------------------------------------- biểu đồ
def _figure(bars: pd.DataFrame, ind: list[str], name: str) -> go.Figure:
    extras = [x for x in ("RSI", "MACD") if x in ind]
    rows = ["price", "volume"] + extras
    titles = (f"{name} · nến 5 phút", "Khối lượng") + tuple("RSI(14)" if x == "RSI" else "MACD(12,26,9)"
                                                           for x in extras)
    heights = ([0.5, 0.15] + [0.175] * len(extras)) if extras else [0.7, 0.3]
    fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=heights, subplot_titles=titles)
    x = bars["Date"]

    fig.add_trace(go.Candlestick(x=x, open=bars["Open"], high=bars["High"], low=bars["Low"], close=bars["Close"],
                                 name=name, increasing_line_color=ui.UP, decreasing_line_color=ui.DOWN,
                                 showlegend=False), 1, 1)

    for n in (10, 20, 50):
        if f"SMA{n}" in ind:
            fig.add_trace(go.Scatter(x=x, y=bars[f"SMA{n}"], mode="lines", name=f"SMA{n}",
                                     line=dict(width=1)), 1, 1)

    if "Ichimoku" in ind:
        for col, nm, dash in (("Ichimoku_tenkan", "Tenkan", None), ("Ichimoku_kijun", "Kijun", None),
                              ("Ichimoku_spanA", "Span A", "dot"), ("Ichimoku_spanB", "Span B", "dot")):
            fig.add_trace(go.Scatter(x=x, y=bars[col], mode="lines", name=nm,
                                     line=dict(width=1, dash=dash)), 1, 1)

    fig.add_trace(go.Bar(x=x, y=bars["Volume"], name="Khối lượng", marker_color=VOLUME_COLOR,
                         showlegend=False), 2, 1)

    r = 2
    if "RSI" in ind:
        r += 1
        fig.add_trace(go.Scatter(x=x, y=bars["RSI14"], mode="lines", name="RSI(14)",
                                 line=dict(width=1, color="#7C3AED")), r, 1)
        for y in (70, 30):
            fig.add_hline(y=y, line=dict(width=1, dash="dot", color=VOLUME_COLOR), row=r, col=1)
        fig.update_yaxes(range=[0, 100], row=r, col=1)
    if "MACD" in ind:
        r += 1
        up = bars["MACD_hist"].to_numpy(float) >= 0
        fig.add_trace(go.Bar(x=x, y=bars["MACD_hist"], name="MACD hist",
                             marker_color=np.where(up, ui.UP, ui.DOWN), opacity=0.45), r, 1)
        fig.add_trace(go.Scatter(x=x, y=bars["MACD"], mode="lines", name="MACD", line=dict(width=1)), r, 1)
        fig.add_trace(go.Scatter(x=x, y=bars["MACD_signal"], mode="lines", name="Signal",
                                 line=dict(width=1, dash="dot")), r, 1)
        fig.add_hline(y=0, line=dict(width=1, color=VOLUME_COLOR), row=r, col=1)

    fig.update_layout(height=520 + 150 * len(extras), margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.06), hovermode="x unified",
                      bargap=0.1, showlegend=True)
    fig.update_xaxes(rangebreaks=RANGEBREAKS)
    fig.update_xaxes(rangeslider_visible=False)
    return ui.plotly_theme(fig)


# ----------------------------------------------------------------------------- trang
def _body() -> None:
    d = ui.demo()
    ui.sidebar(d)
    ui.page_header(
        "Dữ liệu thị trường",
        "Nến 5 phút của VN30 và VN30F1M dùng cho toàn bộ nghiên cứu: xây đặc trưng, dự báo và kiểm định "
        "chiến lược. Chọn khoảng ngày và chuỗi dữ liệu để tra cứu.",
        chips=[(f"Nến 5 phút mới nhất: {ui.hhmm(d.last_bar)} · {ui.dmy(d.last_bar)}", "info"),
               ("Nguồn dữ liệu: HOSE/HNX qua DNSE", "info"),
               ui.market_status(d)])

    lo = d.spot["Date"].iloc[0].date()
    hi = d.last_bar.date()
    default_start = d.spot["day"].drop_duplicates().tail(30).iloc[0].date()

    c1, c2, c3 = st.columns([1, 1, 1.4])
    start = c1.date_input("Từ ngày", value=default_start, min_value=lo, max_value=hi, format="DD/MM/YYYY")
    end = c2.date_input("Đến ngày", value=hi, min_value=lo, max_value=hi, format="DD/MM/YYYY")
    sym = c3.radio("Chuỗi dữ liệu", list(SERIES), horizontal=True)

    if start > end:
        st.warning("Từ ngày phải trước hoặc bằng Đến ngày. Trang đang giữ khoảng hợp lệ gần nhất.")
        start, end = st.session_state.get("md_range", (default_start, hi))
    else:
        st.session_state["md_range"] = (start, end)

    ind = st.multiselect("Chỉ báo kỹ thuật", INDICATORS, default=[],
                         help="SMA vẽ chồng lên biểu đồ giá; RSI và MACD vẽ thành hàng riêng bên dưới.")

    version = f"{ui.data_version()}|{d.last_bar}"
    bars = _bars(SERIES[sym], str(start), str(end), version, d)
    view = bars[bars["Date"] >= pd.Timestamp(start)].reset_index(drop=True)
    if view.empty:
        st.info("Không có nến nào trong khoảng đã chọn. Hãy chọn khoảng khác.")
        return

    st.plotly_chart(_figure(view, ind, sym), use_container_width=True)
    st.caption(f"{ui.num(len(view))} nến của {sym}. Chỉ báo được tính trên thêm ~{WARMUP} nến trước khoảng lọc "
               "để đủ khởi động, sau đó mới cắt hiển thị đúng khoảng đang chọn. Nghỉ trưa và qua đêm đã được nối liền.")

    st.subheader("Dữ liệu lịch sử")
    last = view.tail(TABLE_ROWS).iloc[::-1].reset_index(drop=True)
    hist = pd.DataFrame({
        "Giờ": last["Date"].dt.strftime("%d/%m/%Y %H:%M"),
        "Mở": [ui.num(v, 1) for v in last["Open"]],
        "Cao": [ui.num(v, 1) for v in last["High"]],
        "Thấp": [ui.num(v, 1) for v in last["Low"]],
        "Đóng": [ui.num(v, 1) for v in last["Close"]],
        "Khối lượng": [ui.num(v, 0) for v in last["Volume"]],
    })
    st.dataframe(hist, hide_index=True, use_container_width=True, height=420)
    st.caption(f"Hiển thị {ui.num(len(last))} nến gần nhất trong {ui.num(len(view))} nến của khoảng đang lọc; "
               "tệp CSV tải về chứa đủ cả khoảng.")
    csv = view[["Date", "Open", "High", "Low", "Close", "Volume"]].to_csv(index=False).encode("utf-8-sig")
    st.download_button(f"Tải CSV · {sym} · {start:%d/%m/%Y}–{end:%d/%m/%Y}", csv,
                       file_name=f"{sym}_{start:%Y%m%d}_{end:%Y%m%d}_5m.csv", mime="text/csv",
                       use_container_width=True)

    st.subheader("Thông tin dữ liệu")
    last_ts = pd.Timestamp(view["Date"].iloc[-1])
    info = pd.DataFrame({"Mục": ["Chuỗi", "Nguồn", "Tần suất", "Số nến đang xem", "Khoảng ngày",
                                 "Nến cuối cùng", "Cập nhật"],
                         "Giá trị": [f"{sym} (nến 5 phút)", "HOSE/HNX qua DNSE, API công khai",
                                     "5 phút một nến, trong giờ giao dịch", ui.num(len(view)),
                                     f"{start:%d/%m/%Y} – {end:%d/%m/%Y}",
                                     f"{ui.hhmm(last_ts)} {ui.dmy(last_ts)}", ui.live_status()]})
    st.dataframe(info, hide_index=True, use_container_width=True)
    st.caption(f"Ghi chú: dữ liệu từ {ui.dmy(E.TEST_START)} trở đi thuộc giai đoạn kiểm định của bước 5; "
               f"nến sau {ui.dmy(E.TEST_END - pd.Timedelta(days=1))} là dữ liệu mới ngoài giai đoạn kiểm định.")


def render():
    ui.setup_page()
    try:
        _body()
    except Exception:  # noqa: BLE001
        st.error("Chưa dựng được trang dữ liệu thị trường. Vui lòng tải lại trang.")
    ui.footer()
