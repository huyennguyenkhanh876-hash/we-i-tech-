"""Trang "Hôm nay": tín hiệu cho nến kế tiếp, vì sao, và mô hình chính xác đến đâu."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import streamlit as st

from vn30.m2_5_giao_dich.strategy import cost_per_side
from vn30.m2_6_web_demo import engine as E
from vn30.m2_6_web_demo import ui


def _contracts(price: float, tc: dict, capital: float) -> int:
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


def render():
    ui.setup_page()
    d = ui.demo()
    ui.sidebar(d)
    tc, cal = d.tc, d.bundle["calibration"]

    st.title("Tín hiệu AI theo từng thời điểm")
    live = ui.is_live(d)
    nxt = E.forecast_next(d) if live else None

    if nxt is not None:
        row = pd.Series({**nxt, "entry_price": np.nan, "actual_close": np.nan, "after_test": True,
                         "in_test": False})
        prior = int(d.table["position"].iloc[-1]) if d.table["day"].iloc[-1] == d.last_bar.normalize() else 0
        st.caption(f"Dữ liệu live · quyết định lúc {ui.hhmm(nxt['dec_ts'])} cho nến VN30 {ui.hhmm(nxt['Date'])}. "
                   "Trang tự cập nhật mỗi 5 phút.")
    else:
        st.caption("Ngoài giờ giao dịch: chọn một phiên và thời điểm để phát lại đúng những gì mô hình đã thấy lúc đó.")
        row, prior = _replay_row(d)

    sig = int(row["signal"])
    label, color, desc = ui.action_of(sig, prior)
    f_bps, thr = float(row["f_hat_bps"]), float(row["threshold_bps"])
    vmax = max(abs(f_bps), thr if np.isfinite(thr) else 0, 1e-9) * 1.15
    tag = ui.pill("Ngoài giai đoạn kiểm định", "#B45309") if bool(row.get("after_test", False)) else \
        ui.pill("Giai đoạn Test 06–12/2026", "#2563EB")

    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.card(
            f"<div class='vf-muted'>Tín hiệu {ui.term('VN30F1M')} cho nến {ui.hhmm(row['Date'])} "
            f"· {ui.dmy(row['Date'])} &nbsp; {tag}</div>"
            f"<div style='margin:.5rem 0 .6rem 0'><span class='vf-badge' style='background:{color}1f; color:{color}'>"
            f"{ui.esc(label)}</span></div>"
            f"<div style='margin-bottom:.8rem'>{ui.esc(desc)}</div>"
            + ui.bar("Dự báo biến động VN30F1M", f_bps, vmax, "#2563EB", f"{ui.num(abs(f_bps), 1)} bps")
            + ui.bar("Ngưỡng để vào lệnh (phí + đệm)", thr, vmax, "#9CA3AF", f"{ui.num(thr, 1)} bps")
        )
        snap = E.snapshot(d, pd.Timestamp(row["dec_ts"]))
        rs = E.reasons(snap, f_bps, thr, sig)
        ui.card("<b>Vì sao?</b><ul style='margin:.4rem 0 0 1rem'>" + "".join(f"<li>{ui.esc(r)}</li>" for r in rs)
                + "</ul>")
        if sig != 0:
            px = row["entry_price"] if np.isfinite(row.get("entry_price", np.nan)) else row["ref_price"]
            k = _contracts(float(px), tc, tc["initial_capital"])
            ui.card(f"<b>Nếu làm theo tín hiệu</b><br>Vào lệnh: giá mở nến VN30F1M kế tiếp "
                    f"(≈ {ui.num(px, 1)}) · Số hợp đồng với vốn 100 triệu: {k} · Thoát: cuối phiên."
                    f"<div class='vf-muted' style='margin-top:.3rem'>Chiến lược trong nghiên cứu không dùng "
                    f"Stop-loss / Take-profit.</div>")
    with right:
        up = row["pred_close"] - row["prev_close"]
        st.metric("VN30 dự báo cho nến tới", ui.num(row["pred_close"], 2),
                  f"{ui.num(up, 2)} điểm ({ui.pct(100 * row['r_hat'], 3, sign=True)})")
        if np.isfinite(row.get("actual_close", np.nan)):
            real = row["actual_close"] - row["prev_close"]
            right_dir = np.sign(real) == np.sign(up) if real != 0 else None
            note = "đúng hướng" if right_dir else ("sai hướng" if right_dir is not None else "không đổi")
            st.metric("VN30 thực tế", ui.num(row["actual_close"], 2), f"{ui.num(real, 2)} điểm · {note}",
                      delta_color="off")
        pt = ui.paper_tables()
        sm = pt["spot_metrics"]
        da_spot = float(sm[(sm["model"] == "BiLSTM_full") & (sm["segment"] == "Test")]["DA"].iloc[0])
        f1 = pt["f1m_da"]
        da_f1m = float(f1[f1["segment"] == "Test"]["F1M_DA_pct"].iloc[0])
        ui.card(f"<div class='vf-muted'>Độ chính xác trên Test 01/06–04/12/2026 (5.913 nến)</div>"
                f"<div style='display:flex; gap:1.5rem; margin-top:.3rem'>"
                f"<div><div style='font-size:1.6rem; font-weight:600'>{round(da_spot)}/100</div>"
                f"<div class='vf-muted'>nến đoán đúng hướng {ui.term('VN30')}</div></div>"
                f"<div><div style='font-size:1.6rem; font-weight:600'>{round(da_f1m)}/100</div>"
                f"<div class='vf-muted'>nến đoán đúng hướng {ui.term('VN30F1M')}</div></div></div>")
        st.info("Mô hình đoán VN30 tốt hơn ngẫu nhiên vì VN30 đi sau hợp đồng tương lai vài phút. "
                "Nhưng lợi thế đó gần như biến mất trên chính hợp đồng tương lai và nhỏ hơn phí giao dịch, "
                "nên phần lớn thời gian mô hình khuyên đứng ngoài.")

    if ui.expert():
        with st.expander("Chi tiết kỹ thuật của quyết định này", expanded=True):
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
            st.caption("Chi phí ở đây đúng như paper hiện tại (gồm phí VSDC 2.550 đ mỗi lượt). "
                       "Xem trang Hiệu quả chiến lược để thử các giả định chi phí khác.")

    if live:
        @st.fragment(run_every=300)
        def _auto():
            if ui.now_vn() - d.last_bar > pd.Timedelta(minutes=10):
                ok, _ = ui.update_data()
                if ok:
                    st.rerun(scope="app")
        _auto()
    ui.footer()
