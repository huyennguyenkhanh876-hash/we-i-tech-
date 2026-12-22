"""Trang "Hiệu quả chiến lược": 100 triệu theo tín hiệu, so với chuẩn, và công cụ thử giả định chi phí."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vn30.m2_6_web_demo import engine as E
from vn30.m2_6_web_demo import ui

NAMES = {"BiLSTM": "Theo tín hiệu mô hình", "EMA9_21": "EMA 9/21", "Daily_BuyHold": "Mua giữ trong ngày",
         "NoTrade": "Đứng ngoài"}
COLORS = {"BiLSTM": ui.TEAL, "EMA9_21": "#D97706", "Daily_BuyHold": "#7C3AED", "NoTrade": "#6B7280"}


@st.cache_data(show_spinner="Đang chạy lại backtest…")
def _run(version: str, tax: bool, slip: int, broker: int, vsdc: bool):
    d = ui.demo()
    tc = E.cost_config(d.tc, broker_fee=broker, vsdc_per_side=vsdc)
    res = E.run_strategies(d, tc, slippage_ticks=slip, tax=tax)
    return {k: {"summary": v["summary"], "equity": v["equity"]} for k, v in res.items()}


def _summary_df(res: dict, margin_fee: float) -> pd.DataFrame:
    rows = []
    for k, v in res.items():
        s = v["summary"]
        fee = margin_fee if k != "NoTrade" else 0.0
        net = s["Net_PnL_VND"] - fee
        rows.append({"Chiến lược": NAMES[k], "Lãi/lỗ ròng (triệu đồng)": net / 1e6, "Lợi nhuận": net / 1e6,
                     "Số lệnh": int(s["Closed_Trades"]), "Sharpe (ngày)": s["Daily_Sharpe"],
                     "Max drawdown (%)": s["Max_Drawdown_pct"], "key": k})
    return pd.DataFrame(rows)


def render():
    ui.setup_page()
    d = ui.demo()
    ui.sidebar(d)
    ui.page_header(
        "Hiệu quả chiến lược",
        "Nếu có 100 triệu đồng từ 01/06/2026 và làm theo tín hiệu, đến 04/12/2026 bạn còn bao nhiêu? So sánh với "
        "ba cách khác trên cùng giai đoạn Test (6 tháng dữ liệu mô hình chưa từng thấy).",
        chips=[("Nguồn: backtest trên dự báo đã lưu của bước 5", "info"),
               ("Khung thời gian: 06–12/2026", "info"),
               ui.market_status(d)])

    version = ui.data_version()
    try:
        with st.spinner("Đang chạy lại backtest…"):
            base = _run(version, True, 1, int(d.tc["broker_fee_side"]), True)
    except Exception:  # noqa: BLE001
        st.error("Chưa chạy lại được backtest trên dữ liệu hiện tại. Vui lòng tải lại trang.")
        ui.footer()
        return
    df = _summary_df(base, 0.0).sort_values("Lãi/lỗ ròng (triệu đồng)")
    fig = go.Figure(go.Bar(x=df["Lãi/lỗ ròng (triệu đồng)"], y=df["Chiến lược"], orientation="h",
                           marker_color=[COLORS[k] for k in df["key"]],
                           text=[f"{ui.num(x, 2)} tr" for x in df["Lãi/lỗ ròng (triệu đồng)"]],
                           textposition="outside"))
    lo = min(0.0, float(df["Lãi/lỗ ròng (triệu đồng)"].min()))
    fig.update_layout(height=260, margin=dict(l=10, r=40, t=10, b=10), xaxis_title="Lãi/lỗ ròng (triệu đồng)",
                      xaxis_range=[lo * 1.25 - 1, max(2.0, float(df["Lãi/lỗ ròng (triệu đồng)"].max()) * 1.25)])
    st.plotly_chart(ui.plotly_theme(fig), use_container_width=True)
    m = base["BiLSTM"]["summary"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Theo tín hiệu: còn lại", f"{ui.num((1e8 + m['Net_PnL_VND']) / 1e6, 2)} triệu",
              ui.pct(m["Net_Return_pct"], 2, sign=True))
    c2.metric("Số lệnh trong 6 tháng", int(m["Closed_Trades"]))
    c3.metric("So với đứng ngoài", "Thua", help="Tiêu chí chốt trước: phải lãi và hơn mọi chuẩn so sánh.")
    st.info("Mô hình lỗ ít hơn EMA và mua giữ, nhưng vẫn thua phương án không giao dịch. Theo tiêu chí chốt trước "
            "khi chạy Test, chiến lược chưa có giá trị kinh tế.")

    fig2 = go.Figure()
    for k, v in base.items():
        eq = v["equity"]
        daily = eq.groupby(eq.index.normalize()).last()
        fig2.add_trace(go.Scatter(x=daily.index, y=daily / 1e6, name=NAMES[k], line=dict(color=COLORS[k])))
    fig2.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Vốn (triệu đồng)",
                       title="Diễn biến vốn theo ngày", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(ui.plotly_theme(fig2), use_container_width=True)

    st.subheader("Thử giả định chi phí khác")
    st.caption("Phân tích độ nhạy, tính sau khi mở tập Test, không dùng để chọn mô hình. Ngưỡng z giữ nguyên = 0. "
               "Mọi kịch bản ở đây được tính lại trên đúng dự báo đã lưu của bước 5 (không train lại, không chạy lại "
               "tập Test), nên số khớp phân tích độ nhạy chi phí trong bài báo (mục RQ3) ở kịch bản tương ứng.")
    a, b, c = st.columns(3)
    who = a.radio("Nhà đầu tư", ["Cá nhân (chịu thuế 0,1%)", "Không chịu thuế 0,1%"],
                  help="Thuế TNCN 0,1% × giá × 100.000 × 17% / 2 cho mỗi lần chuyển nhượng, bắt buộc với cá nhân.")
    slip = b.select_slider("Trượt giá mỗi chiều (tick)", options=[0, 1, 2], value=1, help=ui.GLOSSARY["slippage"])
    broker = c.select_slider("Phí môi giới (đ/HĐ/lượt)", options=[2000, 3000, 4000], value=2000)
    a2, b2 = st.columns(2)
    vsdc = a2.toggle("Tính 2.550 đ phí VSDC cho mỗi lượt (như paper hiện tại)", value=True,
                     help="Phí quản lý vị thế VSDC thực tế chỉ thu trên vị thế giữ qua đêm; chiến lược đóng hết trong "
                          "ngày nên khoản này lẽ ra bằng 0.")
    margin = b2.toggle("Trừ phí quản lý tài sản ký quỹ 100.000 đ/tháng", value=False)
    try:
        with st.spinner("Đang tính lại kịch bản chi phí…"):
            res = _run(version, who.startswith("Cá nhân"), slip, broker, vsdc)
    except Exception:  # noqa: BLE001
        st.error("Chưa tính lại được kịch bản chi phí này. Hãy chọn giả định khác hoặc tải lại trang.")
        ui.footer()
        return
    months = E.monthly_margin_fee(E.test_slice(d)["Date"], 1) if margin else 0
    sdf = _summary_df(res, 100_000 * months)
    show = sdf.drop(columns=["key", "Lợi nhuận"]).copy()
    show["Lãi/lỗ ròng (triệu đồng)"] = show["Lãi/lỗ ròng (triệu đồng)"].map(lambda x: ui.num(x, 2))
    show["Sharpe (ngày)"] = show["Sharpe (ngày)"].map(lambda x: ui.num(x, 2))
    show["Max drawdown (%)"] = show["Max drawdown (%)"].map(lambda x: ui.num(x, 2))
    st.dataframe(show, hide_index=True, use_container_width=True)
    if margin:
        st.caption(f"Đã trừ {ui.vnd(100_000 * months)} phí ký quỹ ({months} tháng) cho các chiến lược có giao dịch.")

    if ui.expert():
        pt = ui.paper_tables()
        with st.expander("Bảng độ nhạy chi phí (bài báo, mục RQ3)", expanded=False):
            s = pt["sensitivity"].copy()
            s.insert(0, "window", 24)
            frames = [s]
            if pt["sensitivity_5b"] is not None:
                s5 = pt["sensitivity_5b"].copy(); s5.insert(0, "window", 200); frames.append(s5)
            tab = pd.concat(frames)[["window", "slippage_ticks_moi_chieu", "co_thue", "Net_PnL_VND", "Closed_Trades",
                                     "Daily_Sharpe", "p_mean_daily_pnl_ne_0_NW"]]
            st.dataframe(tab.round(3), hide_index=True, use_container_width=True)
        with st.expander("Chọn ngưỡng z trên Val-Strategy (trước khi mở Test)"):
            st.dataframe(pt["z"][["z", "Net_PnL_VND", "Closed_Trades", "Daily_Sharpe"]].round(3), hide_index=True,
                         use_container_width=True)
            st.caption("Không mức z nào có lãi trên Val-Strategy, nên theo quy tắc chốt trước, kết quả Test chỉ để tham khảo.")
    ui.footer()
