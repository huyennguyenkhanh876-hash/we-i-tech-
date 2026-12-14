"""Trang "Dự báo VN30": giá trị hiện tại, dự báo nến 5 phút tới, biểu đồ và giải thích "Vì sao?".

Nghiên cứu chỉ có MỘT khoảng dự báo 5 phút; không có chốt lời, stop-loss hay tỷ lệ risk/reward.
Phần tín hiệu VN30F1M và số hợp đồng nằm ở trang "Tín hiệu giao dịch".
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vn30.m2_5_giao_dich.strategy import cost_per_side
from vn30.m2_6_web_demo import engine as E
from vn30.m2_6_web_demo import horizons as H
from vn30.m2_6_web_demo import ui

BAR = pd.Timedelta(minutes=5)
# Kỳ hạn dự báo KHÔNG gõ cứng trong giao diện: đọc từ models/horizons.json. Khi nhóm huấn luyện xong
# mô hình 15 phút và thêm một mục vào tệp đó, trang này tự hiện lựa chọn mới (xem horizons.template_entry).


# ----------------------------------------------------------------------------- khối dùng chung
def _contracts(price: float, tc: dict, capital: float) -> int:
    """Số hợp đồng ước tính với số vốn cho trước (dùng chung với trang Tín hiệu giao dịch)."""
    if not np.isfinite(price):
        return 0
    k = math.floor(capital * tc["capital_utilization"] / (price * tc["multiplier"] * tc["im_rate"]
                                                          * tc["margin_safety_factor"]))
    return int(max(0, min(tc["max_contracts"], k)))


def _replay_row(d: E.Demo) -> tuple[pd.Series, int]:
    t = d.table
    days = t["day"].drop_duplicates().sort_values(ascending=False)
    c1, c2 = st.columns([1, 2])
    with c1:
        day = st.selectbox("Phiên", days, format_func=ui.dmy, key="replay_day")
    rows = t[t["day"] == day]
    labels = [ui.hhmm(x) for x in rows["dec_ts"]]
    default = int(np.argmax(rows["signal"].to_numpy() != 0)) if (rows["signal"] != 0).any() else len(labels) - 1
    key = f"replay_time_{pd.Timestamp(day).date()}"
    with c2:
        lab = st.select_slider("Thời điểm ra quyết định", options=labels, value=labels[default], key=key)
    i = labels.index(lab)
    row = rows.iloc[i]
    prior = int(rows["position"].iloc[i - 1]) if i > 0 else 0
    return row, prior


def _live_row(d: E.Demo, nxt: dict) -> tuple[pd.Series, int]:
    row = pd.Series({**nxt, "day": pd.Timestamp(nxt["Date"]).normalize(), "entry_price": np.nan,
                     "actual_close": np.nan, "tradable": bool(np.isfinite(nxt["threshold_bps"])),
                     "in_test": False, "after_test": True})
    prior = int(d.table["position"].iloc[-1]) if d.table["day"].iloc[-1] == d.last_bar.normalize() else 0
    return row, prior


def pick_decision(d: E.Demo) -> tuple[pd.Series, int, bool]:
    """(dòng quyết định, vị thế trước đó, đang live). Live: dùng nến kế tiếp; ngoài giờ: chọn phiên/thời điểm."""
    if ui.is_live(d):
        nxt = E.forecast_next(d)
        if nxt is not None:
            row, prior = _live_row(d, nxt)
            return row, prior, True
    row, prior = _replay_row(d)
    return row, prior, False


# ----------------------------------------------------------------------------- phần nhỏ của trang
def _session_change(d: E.Demo, dec_ts, close: float) -> tuple[float, float]:
    """Thay đổi trong phiên: so với giá đóng cửa phiên trước (phiên đầu tiên: so với giá mở)."""
    s = d.spot[d.spot["Date"] + BAR <= pd.Timestamp(dec_ts)]
    if s.empty:
        return float("nan"), float("nan")
    day = s["day"].iloc[-1]
    prev = d.spot.loc[d.spot["day"] < day, "Close"]
    ref = float(prev.iloc[-1]) if len(prev) else float(s["Open"].iloc[0])
    if not ref:
        return float("nan"), float("nan")
    return close - ref, (close / ref - 1) * 100


def _chart(d: E.Demo, row: pd.Series) -> go.Figure:
    day = pd.Timestamp(row["day"])
    s = d.spot[d.spot["day"] == day]
    r = d.table[d.table["day"] == day]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s["Date"], y=s["Close"], mode="lines", name="VN30 thực tế",
                             line=dict(color=ui.SLATE, width=1.6)))
    fig.add_trace(go.Scatter(x=r["Date"], y=r["pred_close"], mode="lines", name="VN30 dự báo (5 phút)",
                             line=dict(color=ui.TEAL, width=1.6, dash="dash")))
    fig.add_trace(go.Scatter(x=[pd.Timestamp(row["Date"])], y=[float(row["pred_close"])], mode="markers",
                             name="Nến đang xét",
                             marker=dict(size=11, symbol="diamond", color=ui.TEAL,
                                         line=dict(width=1, color="white"))))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.15))
    fig.update_xaxes(rangebreaks=[dict(bounds=[11.5, 13], pattern="hour"), dict(bounds=[15, 9], pattern="hour")])
    fig.update_yaxes(title_text="Điểm VN30")
    return ui.plotly_theme(fig)


def _expert_block(d: E.Demo, row: pd.Series, f_bps: float, thr: float) -> None:
    tc, cal = d.tc, d.bundle["calibration"]
    with st.expander("Chi tiết kỹ thuật của dự báo này"):
        fee, slip, tax = cost_per_side(float(row["ref_price"]), tc)
        notional = float(row["ref_price"]) * tc["multiplier"]
        st.markdown(
            f"- r̂ (log-return VN30 dự báo): `{row['r_hat']:.6f}`\n"
            f"- f̂ = a + b·r̂ = `{cal['a']:.2e}` + `{cal['b']:.4f}`·r̂ = **{ui.num(f_bps, 2)} bps** "
            f"(calibration trên Val-Calibration, R² = {ui.num(cal['r2'], 4)})\n"
            f"- Giá tham chiếu VN30F1M: {ui.num(row['ref_price'], 1)}\n"
            f"- Chi phí mỗi chiều / hợp đồng: phí {ui.vnd(fee)}, trượt giá {ui.vnd(slip)}, thuế {ui.vnd(tax)} "
            f"→ round-trip {ui.num(2 * (fee + slip + tax) / notional * 1e4, 2)} bps\n"
            f"- Ngưỡng = round-trip + đệm {tc['safety_buffer_bps']} bps + z·σ (z = {d.bundle['z']}, "
            f"σ = {ui.num(cal['resid_std_bps'], 1)} bps) = **{ui.num(thr, 2)} bps**")
        st.caption("Chi phí đúng như paper hiện tại (gồm phí VSDC mỗi lượt). "
                   "Xem trang Hiệu quả chiến lược để thử các giả định chi phí khác.")


# ----------------------------------------------------------------------------- trang
def render():
    ui.setup_page()
    try:
        _page()
    except Exception:  # noqa: BLE001
        st.error("Không dựng được trang Dự báo lúc này. Vui lòng tải lại trang.")


def _page():
    d = ui.demo()
    ui.sidebar(d)

    live_hint = ui.is_live(d) and E.next_bar_time(d, d.last_bar) is not None
    subtitle = ("Dữ liệu live, quyết định lúc "
                f"{ui.hhmm(d.last_bar + BAR)} cho nến {ui.hhmm(E.next_bar_time(d, d.last_bar))} {ui.dmy(d.last_bar)}. "
                "Trang tự cập nhật khi có nến mới." if live_hint else
                "Chế độ phát lại: chọn một phiên và thời điểm ra quyết định để xem đúng những gì mô hình đã thấy "
                "lúc đó.")
    ui.page_header("Dự báo VN30", subtitle,
                   chips=[(f"Nến 5 phút mới nhất: {ui.hhmm(d.last_bar)} · {ui.dmy(d.last_bar)}", "info"),
                          ("Khung dự báo: 5 phút", "info"),
                          ui.market_status(d)])

    row, prior, _live = pick_decision(d)
    sig = int(row["signal"])
    dec_ts = pd.Timestamp(row["dec_ts"])
    closes = d.spot[d.spot["Date"] + BAR <= dec_ts]["Close"]
    close = float(closes.iloc[-1]) if len(closes) else float(row["prev_close"])
    chg, chg_pct = _session_change(d, dec_ts, close)

    # 3 · giá trị hiện tại
    st.subheader("Giá trị hiện tại")
    c1, c2 = st.columns(2)
    c1.metric(f"VN30 đóng cửa nến {ui.hhmm(dec_ts - BAR)}", ui.num(close, 1),
              f"{ui.num(chg, 1)} điểm ({ui.pct(chg_pct, 2, sign=True)})")
    c2.metric("VN30F1M tham chiếu", ui.num(row["ref_price"], 1))
    st.caption("VN30F1M tham chiếu là giá đóng cửa của hợp đồng đã biết đúng lúc ra quyết định; "
               "mô hình dùng nó để tính ngưỡng chi phí, không dùng giá của nến tương lai.")

    # 4 · khoảng dự báo
    st.subheader("Khoảng dự báo")
    labels = {m: cfg["label"] for m, cfg in H.all_options().items()}
    active = next(m for m, cfg in H.all_options().items() if cfg["ready"])
    st.caption(f"Trang này là mô hình của bài báo: **{labels[active]}**, chuỗi dự báo nến 5 phút của bước 5. "
               "Ba khung 5 / 30 / 60 phút của module 5 (ba kiến trúc khác nhau) nằm ở trang riêng.")
    try:
        st.page_link("da-khung", label="Xem ba khung 5 · 30 · 60 phút của module 5")
    except Exception:                                     # noqa: BLE001
        pass

    # 5 · dự báo của AI
    st.subheader("Dự báo của AI")
    tag = (ui.pill("Ngoài giai đoạn kiểm định", "#B45309") if bool(row.get("after_test", False))
           else ui.pill("Giai đoạn Test 06–12/2026", ui.TEAL))
    st.markdown(tag, unsafe_allow_html=True)
    up = float(row["pred_close"]) - float(row["prev_close"])
    st.metric(f"VN30 dự báo cho nến {labels[active]} tới", ui.num(row["pred_close"], 1),
              f"{ui.num(up, 1)} điểm ({ui.pct(100 * float(row['r_hat']), 3, sign=True)})")


    # 6 · biểu đồ
    st.subheader("Biểu đồ dự báo")
    st.plotly_chart(_chart(d, row), use_container_width=True)
    st.caption("Đường liền: giá VN30 thực tế của phiên đang chọn. Đường nét đứt: giá VN30 mô hình dự báo "
               "cho từng nến. Điểm kim cương: nến đang xét.")

    # 7 · thời điểm dự báo
    st.subheader("Thời điểm dự báo")
    st.caption(f"Quyết định được ra lúc {ui.hhmm(dec_ts)} {ui.dmy(dec_ts)} cho nến VN30 "
               f"{ui.hhmm(row['Date'])} {ui.dmy(row['Date'])}. Nguyên tắc: mô hình chỉ dùng thông tin đã đóng "
               "tại thời điểm quyết định, không dùng giá hay khối lượng của nến tương lai.")

    # 8 · vì sao
    f_bps, thr = float(row["f_hat_bps"]), float(row["threshold_bps"])
    snap = E.snapshot(d, dec_ts)
    rs = E.reasons(snap, f_bps, thr, sig)
    st.subheader("Vì sao?")
    ui.card("<ul style='margin:.2rem 0 0 1rem'>" + "".join(f"<li>{ui.esc(r)}</li>" for r in rs) + "</ul>")
    f_max = abs(f_bps) if np.isfinite(f_bps) else 0.0
    vmax = max(f_max, thr if np.isfinite(thr) else 0.0, 1e-9) * 1.15
    ui.card(
        "<b>f̂ so với ngưỡng chi phí</b>"
        + ui.bar("Dự báo biến động VN30F1M", f_bps, vmax, ui.TEAL, f"{ui.num(abs(f_bps), 1)} bps")
        + ui.bar("Ngưỡng để vào lệnh (phí + đệm)", thr, vmax, "#94A3B8", f"{ui.num(thr, 1)} bps")
        + f"<div class='vf-muted'>f̂ là biến động dự báo của {ui.term('VN30F1M')} sau khi quy đổi từ dự báo "
          f"log-return của VN30. {ui.term('bps')} càng lớn so với ngưỡng thì tín hiệu càng rõ.</div>")

    if ui.expert():
        _expert_block(d, row, f_bps, thr)

    if _live:
        v0 = ui.data_version()

        @st.fragment(run_every=60)
        def _auto():
            ui.maybe_update()
            if ui.data_version() != v0:
                st.rerun(scope="app")
        _auto()
    ui.footer()
