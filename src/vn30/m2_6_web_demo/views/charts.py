"""Trang "Biểu đồ và lịch sử tín hiệu"."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from vn30.m2_6_web_demo import ui


def _sma(close: pd.Series, n: int) -> pd.Series:
    return close.rolling(n, min_periods=n).mean()


def render():
    ui.setup_page()
    d = ui.demo()
    ui.sidebar(d)
    st.title("Biểu đồ và lịch sử tín hiệu")
    t = d.table
    days = t["day"].drop_duplicates().sort_values(ascending=False).tolist()
    with_sig = set(t.loc[t["signal"] != 0, "day"])
    c1, c2 = st.columns([1, 2])
    day = c1.selectbox("Phiên", days, key="chart_day",
                       format_func=lambda x: ui.dmy(x) + ("  · có tín hiệu" if x in with_sig else ""))
    ind = c2.multiselect("Chỉ báo kỹ thuật (trên VN30)", ["SMA10", "SMA20", "SMA50"], default=[],
                         help="Ẩn mặc định để biểu đồ gọn. Trong nghiên cứu, chỉ báo kỹ thuật không cải thiện dự báo.")

    spot = d.spot.copy()
    for n in (10, 20, 50):
        spot[f"SMA{n}"] = _sma(spot["Close"], n)
    s = spot[spot["day"] == day]
    f = d.fut[d.fut["day"] == day]
    r = t[t["day"] == day]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.6, 0.4],
                        subplot_titles=("Chỉ số VN30 (nến 5 phút) và dự báo", "Hợp đồng tương lai VN30F1M"))
    fig.add_trace(go.Candlestick(x=s["Date"], open=s["Open"], high=s["High"], low=s["Low"], close=s["Close"],
                                 name="VN30", increasing_line_color=ui.UP, decreasing_line_color=ui.DOWN), 1, 1)
    fig.add_trace(go.Scatter(x=r["Date"], y=r["pred_close"], mode="lines+markers", name="Dự báo của mô hình",
                             line=dict(color="#2563EB", width=1.5), marker=dict(size=4)), 1, 1)
    for n in ind:
        fig.add_trace(go.Scatter(x=s["Date"], y=s[n], mode="lines", name=n, line=dict(width=1)), 1, 1)
    fig.add_trace(go.Candlestick(x=f["Date"], open=f["Open"], high=f["High"], low=f["Low"], close=f["Close"],
                                 name="VN30F1M", increasing_line_color=ui.UP, decreasing_line_color=ui.DOWN), 2, 1)
    for v, sym, col, nm in ((1, "triangle-up", ui.UP, "Tín hiệu MUA"), (-1, "triangle-down", ui.DOWN, "Tín hiệu BÁN")):
        x = r[r["signal"] == v]
        if len(x):
            fig.add_trace(go.Scatter(x=x["entry_bar"], y=x["entry_price"], mode="markers", name=nm,
                                     marker=dict(symbol=sym, size=14, color=col, line=dict(width=1, color="white"))),
                          2, 1)
    fig.update_layout(height=640, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.08),
                      xaxis_rangeslider_visible=False, xaxis2_rangeslider_visible=False, hovermode="x unified")
    fig.update_xaxes(rangebreaks=[dict(bounds=[11.5, 13], pattern="hour"), dict(bounds=[15, 9], pattern="hour")])
    st.plotly_chart(fig, use_container_width=True)
    moved = r[r["actual_close"] != r["prev_close"]]
    hit = (np.sign(moved["pred_close"] - moved["prev_close"]) == np.sign(moved["actual_close"] - moved["prev_close"]))
    st.caption(f"Phiên {ui.dmy(day)}: mô hình đoán đúng hướng VN30 ở {int(hit.sum())}/{len(moved)} nến có thay đổi giá. "
               "Đường dự báo bám sát giá vì mỗi dự báo chỉ cho 5 phút tới.")

    st.subheader("Lịch sử tín hiệu")
    only = st.toggle("Chỉ hiện nến có tín hiệu MUA/BÁN", value=True)
    scope = st.radio("Phạm vi", ["Phiên đang chọn", "Toàn bộ từ 01/06/2026"], horizontal=True)
    h = r if scope == "Phiên đang chọn" else t
    if only:
        h = h[h["signal"] != 0]
    if h.empty:
        st.info("Không có tín hiệu MUA/BÁN trong phạm vi này: dự báo biến động luôn nhỏ hơn ngưỡng chi phí.")
    else:
        view = pd.DataFrame({
            "Thời điểm quyết định": h["dec_ts"].dt.strftime("%d/%m/%Y %H:%M"),
            "Tín hiệu": h["signal"].map({1: "MUA", -1: "BÁN", 0: "—"}),
            "Dự báo F1M (bps)": h["f_hat_bps"].round(2),
            "Ngưỡng (bps)": h["threshold_bps"].round(2),
            "Giá vào F1M": h["entry_price"].round(1),
            "VN30 dự báo": h["pred_close"].round(2),
            "VN30 thực tế": h["actual_close"].round(2),
        })
        st.dataframe(view, hide_index=True, use_container_width=True)
    trades = ui.paper_tables()["trades"]
    with st.expander(f"Các lệnh đã đóng trên tập Test (theo paper): {len(trades)} lệnh"):
        tv = pd.DataFrame({"Hướng": trades["dir"].map({1: "Long", -1: "Short"}),
                           "Số HĐ": trades["contracts"], "Vào": trades["entry_date"], "Giá vào": trades["entry"],
                           "Ra": trades["exit_date"], "Giá ra": trades["exit"],
                           "Lãi/lỗ sau phí (đ)": trades["pnl"].round(0)})
        st.dataframe(tv, hide_index=True, use_container_width=True)
    ui.footer()
