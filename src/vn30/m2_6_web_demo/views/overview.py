"""Trang "Tổng quan thị trường": giá mới nhất, dự báo mới nhất, biểu đồ 1 tháng và độ chính xác."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from vn30.m2_6_web_demo import analytics as A
from vn30.m2_6_web_demo import engine as E
from vn30.m2_6_web_demo import ui

RANGEBREAKS = [dict(bounds=[11.5, 13], pattern="hour"), dict(bounds=[15, 9], pattern="hour")]
LINKS = (("Dự báo VN30", "du-bao", "home"), ("Tín hiệu giao dịch", "tin-hieu", "signals"),
         ("Sàn giao dịch thử", "giao-dich", "trade"), ("Hiệu quả chiến lược", "hieu-qua", "strategy"))


@st.cache_data(show_spinner=False)
def _metrics() -> pd.DataFrame:
    return A.metrics_table()


def _signed(x: float, nd: int = 1) -> str:
    return (("+" if x > 0 else "") + ui.num(x, nd)) if np.isfinite(x) else "–"


def _kind(x: float) -> str:
    """Chiều của một con số để tô màu; dấu +/- đã nằm trong chữ nên màu chỉ là phụ."""
    return "" if not np.isfinite(x) else ("up" if x >= 0 else "down")


def _latest_forecast(d: E.Demo) -> tuple[pd.Series, int, bool]:
    """Dự báo mới nhất: dòng cuối bảng khi phát lại, dự báo nến kế tiếp khi đang live. Trả (dòng, vị thế trước, live)."""
    t = d.table
    nxt = E.forecast_next(d) if ui.is_live(d) else None
    if nxt is not None:
        last = t.iloc[-1]
        prior = int(last["position"]) if bool(last["day"] == d.last_bar.normalize()) else 0
        return pd.Series({**nxt, "in_test": False, "after_test": True}), prior, True
    row = t.iloc[-1]
    prior = 0 if bool(row["first_of_day"]) or len(t) == 1 else int(t["position"].iloc[-2])
    return row, prior, False


def _candle(df: pd.DataFrame, name: str) -> go.Candlestick:
    return go.Candlestick(x=df["Date"], open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
                          name=name, increasing_line_color=ui.UP, decreasing_line_color=ui.DOWN)


def _style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", yanchor="top", y=-0.08, x=0),
                      hovermode="x unified")
    fig.update_xaxes(rangebreaks=RANGEBREAKS, rangeslider_visible=False)
    return ui.plotly_theme(fig)


def _quotes(d: E.Demo) -> None:
    """Bốn thẻ KPI rời: VN30, mức thay đổi trong phiên, VN30F1M, basis."""
    q = A.latest_quotes(d)
    s, f = q["spot"], q["f1m"]
    when = f"{ui.hhmm(s['bar_ts'])} · {ui.dmy(s['bar_ts'])}"
    cards = [
        ui.kpi("VN30 · chỉ số cơ sở", ui.num(s["close"], 1), note=f"Nến 5 phút {when}"),
        ui.kpi("Thay đổi VN30 trong phiên", f"{_signed(s['chg_pts'], 1)} điểm",
               ui.pct(s["chg_pct"], 2, sign=True), _kind(s["chg_pts"]),
               note="So với giá đóng cửa phiên trước"),
    ]
    if f is None:
        cards.append(ui.kpi("VN30F1M · hợp đồng tương lai", "–",
                            note="Chưa có nến VN30F1M khớp thời điểm này"))
        cards.append(ui.kpi("Basis (VN30F1M − VN30)", "–", note="Cần giá VN30F1M để tính basis"))
    else:
        fwhen = f"{ui.hhmm(f['bar_ts'])} · {ui.dmy(f['bar_ts'])}"
        cards.append(ui.kpi("VN30F1M · hợp đồng tương lai", ui.num(f["close"], 1),
                            f"{_signed(f['chg_pts'], 1)} điểm · {ui.pct(f['chg_pct'], 2, sign=True)}",
                            _kind(f["chg_pts"]), note=f"Nến 5 phút {fwhen}"))
        cards.append(ui.kpi("Basis (VN30F1M − VN30)", f"{_signed(q['basis'], 1)} điểm",
                            "F1M cao hơn chỉ số" if q["basis"] >= 0 else "F1M thấp hơn chỉ số",
                            _kind(q["basis"]), note=f"Cùng thời điểm {when}"))
    ui.kpi_row(cards)


def _forecast(d: E.Demo) -> None:
    row, prior, live = _latest_forecast(d)
    sig = int(row["signal"])
    label, color, desc = ui.action_of(sig, prior)
    f_bps, thr = float(row["f_hat_bps"]), float(row["threshold_bps"])
    vmax = max(abs(f_bps), thr if np.isfinite(thr) else 0.0, 1e-9) * 1.15
    when = (f"nến kế tiếp {ui.hhmm(row['Date'])} · {ui.dmy(row['Date'])}" if live
            else f"nến {ui.hhmm(row['Date'])} · {ui.dmy(row['Date'])} (dự báo đã lưu)")
    try:
        snap = E.snapshot(d, pd.Timestamp(row["dec_ts"]))
        bullets = E.reasons(snap, f_bps, thr, sig)[:2]
    except Exception:  # noqa: BLE001
        bullets = []
    why = ""
    if bullets:
        why = ("<div class='vf-why'><div class='vf-why-title'>Vì sao?</div><ul>"
               + "".join(f"<li>{ui.esc(b)}</li>" for b in bullets) + "</ul></div>")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(
            "<div class='vf-hero'>"
            f"<div class='vf-eyebrow'>Tín hiệu AI · {ui.term('VN30F1M')} · cho {ui.esc(when)}</div>"
            f"<div style='margin:.5rem 0 .35rem 0'><span class='vf-badge-lg' "
            f"style='background:{color}1a;color:{color};border:1px solid {color}33'>"
            f"<span class='vf-dot' style='background:{color}'></span>{ui.esc(label)}</span></div>"
            f"<div class='vf-hero-desc'>{ui.esc(desc)}</div>"
            + ui.bar("Dự báo biến động VN30F1M", f_bps, vmax, ui.TEAL, f"{ui.num(abs(f_bps), 1)} bps")
            + ui.bar("Ngưỡng để vào lệnh (phí + đệm)", thr, vmax, "#94A3B8", f"{ui.num(thr, 1)} bps")
            + why + "</div>", unsafe_allow_html=True)
    with right:
        change = (float(row["pred_close"]) / float(row["prev_close"]) - 1) * 100
        note = (f"Giá đóng cửa trước nến dự báo: {ui.num(row['prev_close'], 1)} điểm"
                + ("" if live else " · dự báo đã lưu, tạo từ dữ liệu có trước nến này."))
        st.markdown(ui.kpi(
            f"VN30 dự báo cho nến {ui.hhmm(row['Date'])}", ui.num(row["pred_close"], 1),
            f"{_signed(float(row['pred_close']) - float(row['prev_close']), 1)} điểm · "
            f"{ui.pct(change, 2, sign=True)}", _kind(float(row["pred_close"]) - float(row["prev_close"])),
            note=note), unsafe_allow_html=True)
    if not bullets:
        st.caption("Chưa đọc được giải thích của mô hình cho nến này.")


def _chart(d: E.Demo) -> None:
    opt = st.radio("Phạm vi biểu đồ", ["VN30", "VN30F1M", "Cả hai + basis"], horizontal=True,
                   key="ov_range", label_visibility="collapsed")
    spot, fut = A.range_chart(d, 30)
    f = fut.dropna(subset=["Open", "Close"])
    if opt == "VN30":
        fig = _style(go.Figure(_candle(spot, "VN30")))
    elif opt == "VN30F1M":
        fig = _style(go.Figure(_candle(f, "VN30F1M")))
    else:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                            row_heights=[0.55, 0.45],
                            subplot_titles=("VN30 (chỉ số cơ sở)", "VN30F1M và basis"),
                            specs=[[{"secondary_y": False}], [{"secondary_y": True}]])
        fig.add_trace(_candle(spot, "VN30"), 1, 1)
        fig.add_trace(_candle(f, "VN30F1M"), 2, 1)
        m = pd.merge(spot[["Date", "Close"]], f[["Date", "Close"]], on="Date", suffixes=("_spot", "_fut"))
        fig.add_trace(go.Scatter(x=m["Date"], y=m["Close_fut"] - m["Close_spot"], mode="lines", name="Basis (điểm)",
                                 line=dict(color=ui.TEAL, width=1.2)), 2, 1, secondary_y=True)
        fig.update_yaxes(title_text="Điểm", secondary_y=True, row=2, col=1, showgrid=False)
        fig = _style(fig, height=460)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"{len(spot)} phiên gần nhất, đến nến {ui.hhmm(spot['Date'].iloc[-1])} {ui.dmy(spot['Date'].iloc[-1])}. "
               "Nến 5 phút; biểu đồ bỏ qua giờ nghỉ trưa và ngoài giờ.")


def _link(label: str, url_path: str, module: str) -> bool:
    """Liên kết tới trang khác; trả False nếu môi trường không hỗ trợ (vd. AppTest không có navigation)."""
    try:
        st.page_link(url_path, label=label, use_container_width=True)
        return True
    except Exception:  # noqa: BLE001
        pass
    try:  # trang khai báo bằng hàm (st.Page(callable)) cần đối tượng Page để liên kết
        import importlib

        mod = importlib.import_module(f"vn30.m2_6_web_demo.views.{module}")
        st.page_link(st.Page(getattr(mod, "render"), title=label, url_path=url_path),
                     label=label, use_container_width=True)
        return True
    except Exception:  # noqa: BLE001
        return False


def _quick_access() -> None:
    st.subheader("Đi tới")
    shown = False
    try:
        cols = st.columns(4)
        for col, (label, url_path, module) in zip(cols, LINKS):
            with col:
                shown = _link(label, url_path, module) or shown
    except Exception:  # noqa: BLE001
        shown = False
    if not shown:
        st.caption("Mở các trang bằng menu bên trái.")


def _accuracy() -> None:
    st.subheader("Mô hình chính xác đến đâu")
    try:
        m = _metrics()
        r = m[(m["Mô hình"] == "BiLSTM (đầy đủ đặc trưng)") & m["Đoạn"].str.startswith("Test")].iloc[0]
    except Exception:  # noqa: BLE001
        st.caption("Chưa đọc được bảng chỉ số của mô hình trên tập Test.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE (điểm)", ui.num(r["MAE"], 2))
    c2.metric("RMSE (điểm)", ui.num(r["RMSE"], 2))
    c3.metric("Đúng hướng", ui.pct(r["Đúng hướng (%)"], 1))
    st.caption(f"Tập Test {ui.num(int(r['n_candles']), 0)} nến. Mô hình đoán đúng hướng VN30 tốt hơn ngẫu nhiên, "
               "nhưng lợi thế đó nhỏ hơn phí giao dịch, nên phần lớn thời gian mô hình khuyên ĐỨNG NGOÀI. "
               "Đây là kết quả nghiên cứu, không phải cam kết lợi nhuận.")


def render():
    ui.setup_page()
    d = ui.demo()
    ui.sidebar(d)

    ui.page_header(
        "Tổng quan thị trường",
        "Giá mới nhất của VN30 và hợp đồng tương lai VN30F1M, dự báo cho nến 5 phút kế tiếp và biểu đồ một "
        "tháng gần nhất.",
        chips=[(f"Nến 5 phút mới nhất: {ui.hhmm(d.last_bar)} · {ui.dmy(d.last_bar)}", "info"),
               ("Nguồn dữ liệu: HOSE/HNX qua DNSE", "info"),
               ui.market_status(d)])

    try:
        _quotes(d)
    except Exception:  # noqa: BLE001
        st.error("Chưa đọc được giá mới nhất của VN30 và VN30F1M. Vui lòng tải lại trang.")

    st.subheader("Dự báo mới nhất của mô hình")
    try:
        _forecast(d)
    except Exception:  # noqa: BLE001
        st.error("Chưa đọc được dự báo mới nhất của mô hình. Vui lòng tải lại trang.")

    st.subheader("Biểu đồ thị trường (1 tháng gần nhất)")
    try:
        _chart(d)
    except Exception:  # noqa: BLE001
        st.error("Chưa đọc được dữ liệu nến để vẽ biểu đồ. Vui lòng tải lại trang.")

    try:
        from vn30.m2_6_web_demo import news_section

        news_section.render_block(6)
    except Exception:  # noqa: BLE001
        st.error("Chưa tải được tin tức lúc này. Vui lòng tải lại trang.")

    _quick_access()
    _accuracy()
    ui.footer()
