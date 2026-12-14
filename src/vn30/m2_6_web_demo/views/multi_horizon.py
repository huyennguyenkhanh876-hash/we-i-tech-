"""Trang "Dự báo đa khung (module 5)": bộ ba mô hình chốt 5m / 30m / 60m.

- 5m:  BiLSTM   (28 đặc trưng giá & phái sinh, lookback 96)
- 30m: PatchTST (12 đặc trưng giá & phái sinh, lookback 12)
- 60m: TiDE     (12 đặc trưng giá & phái sinh, lookback 12)

Cả ba khung chạy trên một engine thống nhất (`models/forecast/vn30_forecast_engine.py`),
hoàn toàn dùng dữ liệu giá và phái sinh (price-only), không train lại.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vn30.m2_6_web_demo import forecast_models as FM
from vn30.m2_6_web_demo import ui

SIGN = {"BUY": 1, "SELL": -1, "HOLD": 0}
COLORS = {"BiLSTM": ui.TEAL, "PatchTST": "#7C3AED", "TiDE": "#D97706"}


@st.cache_data(show_spinner="Đang chạy ba mô hình…", ttl=300)
def _forecasts(version: str) -> list[dict]:
    return FM.all_forecasts()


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
                f"nến đích {f['target_ts']:%H:%M} · chỉ dùng giá &amp; phái sinh"
                "</div></div>", unsafe_allow_html=True)


def _chart(items: list[dict]) -> None:
    _feats, spot, _fut = FM.features()
    tail = spot.tail(60).copy()
    fig = go.Figure(
        go.Candlestick(
            x=tail["Bar_Start"],
            open=tail["Open"],
            high=tail["High"],
            low=tail["Low"],
            close=tail["Close"],
            name="VN30",
            increasing_line_color=ui.UP,
            decreasing_line_color=ui.DOWN,
        )
    )
    for f in items:
        if "error" in f:
            continue
        color = COLORS.get(f["model"], "#6B7280")
        fig.add_trace(
            go.Scatter(
                x=[tail["Bar_Start"].iloc[-1], pd.Timestamp(f["target_ts"])],
                y=[f["anchor_spot_close"], f["spot_forecast"]],
                mode="lines+markers",
                name=f"{f['model']} · {f['minutes']} phút",
                line=dict(color=color, width=2, dash="dot"),
                marker=dict(size=7),
            )
        )
    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", y=-0.18),
        xaxis_rangeslider_visible=False,
        yaxis_title="Điểm VN30",
    )
    fig.update_xaxes(rangebreaks=[dict(bounds=[11.5, 13], pattern="hour"), dict(bounds=[15, 9], pattern="hour")])
    st.plotly_chart(ui.plotly_theme(fig), use_container_width=True)


def render():
    ui.setup_page()
    d = ui.demo()
    ui.sidebar(d)
    ui.page_header(
        "Dự báo đa khung (module 5)",
        "Bộ ba mô hình chốt của hệ thống cho ba chân trời dự báo <b>5 phút / 30 phút / 60 phút</b> "
        "(<b>BiLSTM · PatchTST · TiDE</b>), chạy trên cùng một động cơ suy luận thống nhất bằng dữ liệu giá và "
        "phái sinh (price-only).",
        chips=[
            (f"Nến 5 phút mới nhất: {ui.hhmm(d.last_bar)} · {ui.dmy(d.last_bar)}", "info"),
            ("3 khung: 5m · 30m · 60m (price-only)", "info"),
            ui.market_status(d),
        ],
    )

    try:
        with st.spinner("Đang chạy ba mô hình đa khung…"):
            items = _forecasts(ui.data_version())
    except Exception:  # noqa: BLE001
        st.error("Chưa nạp được ba mô hình dự báo đa khung. Vui lòng tải lại trang.")
        ui.footer()
        return
    if not items:
        st.info("Chưa có gói mô hình nào trong thư mục models/forecast.")
        ui.footer()
        return

    first = items[0]
    if "error" not in first:
        st.caption(
            f"Nến 5 phút cuối cùng: **{pd.Timestamp(first['bar_ts']):%d/%m/%Y %H:%M}** "
            f"(dữ liệu đóng lúc {pd.Timestamp(first['dec_ts']):%H:%M}) · mỗi khung dự báo cho nến cách đó "
            "đúng số phút của khung."
        )
    _cards(items)
    if all("error" in f for f in items):
        st.warning("Chưa chạy được bộ mô hình đa khung trên môi trường này; các mục còn lại vẫn dùng được.")
        with st.expander("Chi tiết kỹ thuật của lỗi"):
            for f in items:
                st.code(f"{f['horizon']}: {f['error'][:400]}", language=None)

    out_of_session = [f for f in items if "error" not in f and not _in_session(f["target_ts"])]
    if out_of_session:
        st.info(
            "Một số khung vượt quá giờ đóng cửa phiên (14:45), nên mốc đích nằm ngoài phiên hôm nay. "
            "Chiến lược trong nghiên cứu đóng vị thế ở cuối phiên, vì vậy các mốc đó chỉ để tham khảo."
        )

    st.subheader("Biểu đồ dự báo")
    try:
        _chart(items)
    except Exception:  # noqa: BLE001
        st.caption("Chưa vẽ được biểu đồ dự báo.")

    st.subheader("Bảng so sánh ba khung")
    rows = []
    for f in items:
        if "error" in f:
            rows.append(
                {
                    "Khung": f"{f.get('model', '?')} · {f['minutes']} phút",
                    "Tín hiệu": "lỗi",
                    "VN30 dự báo": "–",
                    "F1M kỳ vọng (điểm)": "–",
                    "Ngưỡng mua (điểm)": "–",
                    "Ngưỡng bán (điểm)": "–",
                    "Trạng thái cổng": "–",
                }
            )
            continue
        rows.append(
            {
                "Khung": f"{f['model']} · {f['minutes']} phút",
                "Tín hiệu": {"BUY": "MUA", "SELL": "BÁN", "HOLD": "ĐỨNG NGOÀI"}.get(f["signal"], "–"),
                "VN30 dự báo": ui.num(f["spot_forecast"], 2),
                "F1M kỳ vọng (điểm)": ui.num(f["expected_points"], 2),
                "Ngưỡng mua (điểm)": ui.num(f["buy_hurdle"], 2),
                "Ngưỡng bán (điểm)": ui.num(f["sell_hurdle"], 2),
                "Trạng thái cổng": f["status"],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.caption(
        "Tín hiệu chỉ kích hoạt khi biến động kỳ vọng của VN30F1M vượt ngưỡng chi phí giao dịch khứ hồi "
        "(phí HNX/VSDC/môi giới + thuế + trượt giá). Đây là tín hiệu thô hỗ trợ quyết định, không phải lệnh khớp tự động."
    )

    _footnotes()
    ui.footer()


def _in_session(ts) -> bool:
    try:
        eng = FM.load_engine()
        clock = pd.Timestamp(ts).strftime("%H:%M")
        return any(start <= clock <= end for start, end in eng.SESSIONS)
    except Exception:  # noqa: BLE001
        return True


def _footnotes() -> None:
    with st.expander("Cấu trúc bộ mô hình và cơ chế hai cổng kiểm định"):
        st.markdown(
            "- **Thống nhất một động cơ & một nguồn dữ liệu giá/phái sinh (price-only):** "
            "5 phút dùng **BiLSTM** (28 đặc trưng, lookback 96), 30 phút dùng **PatchTST** (12 đặc trưng, lookback 12), "
            "60 phút dùng **TiDE** (12 đặc trưng, lookback 12). Không sử dụng tin tức vì thực nghiệm ablation cho thấy "
            "tin tức chưa cải thiện có ý nghĩa khi áp độ trễ thực tế 30 phút.\n"
            "- **Đánh giá trên cùng giai đoạn 01/09–05/12/2026 (66 phiên):** số liệu MAE, RMSE, R² và tỷ lệ đúng hướng "
            "của cả ba khung được đo đồng nhất bằng cùng một động cơ.\n"
            "- **Cơ chế hai cổng cho giao dịch:** **Cổng 1 (Thử nghiệm / Paper-Trading)** lọc theo Sharpe dương, đủ lệnh, "
            "giới hạn drawdown, lãi cả hai nửa và bền khi trượt giá 2 tick; **Cổng 2 (Giao dịch tự động dài hạn)** yêu cầu "
            "cận dưới bootstrap sau hiệu chỉnh Bonferroni > 0 trên giai đoạn Forward Test dài hạn.\n"
            "- **Liên kết với nghiên cứu bài báo:** mô hình Bước 5 của bài báo (5 seed BiLSTM trên Test 06–12/2026) hiển thị "
            "ở trang Dự báo VN30 và trang Hiệu quả chiến lược; trang này là bộ ba mô hình đa khung chốt của hệ thống."
        )
        try:
            st.dataframe(FM.meta_table(), hide_index=True, use_container_width=True)
        except Exception:  # noqa: BLE001
            st.caption("Chưa đọc được thông tin gói mô hình.")
        try:
            st.page_link("hieu-nang", label="Xem chỉ số đúng hướng / MAE / R² của ba khung")
        except Exception:  # noqa: BLE001
            st.caption("Chỉ số của ba khung nằm ở trang Hiệu năng mô hình.")
