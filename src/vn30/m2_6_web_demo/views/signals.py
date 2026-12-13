"""Trang "Tín hiệu giao dịch": tín hiệu VN30F1M, giá vào lệnh tham chiếu, giải thích và lịch sử tín hiệu.

Quy tắc chốt trước: dự báo biến động VN30F1M vượt ngưỡng chi phí thì vào lệnh, ngược lại đứng ngoài.
Nghiên cứu không có chốt lời, stop-loss hay tỷ lệ risk/reward; vị thế đóng ở cuối phiên.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from vn30.m2_6_web_demo import engine as E
from vn30.m2_6_web_demo import levels
from vn30.m2_6_web_demo import ui
from vn30.m2_6_web_demo.views.home import _contracts, pick_decision

SCOPES = ("Phiên đang chọn", "Toàn bộ từ 01/06/2026")


def _bars(row: pd.Series) -> str:
    f_bps, thr = float(row["f_hat_bps"]), float(row["threshold_bps"])
    f_max = abs(f_bps) if np.isfinite(f_bps) else 0.0
    vmax = max(f_max, thr if np.isfinite(thr) else 0.0, 1e-9) * 1.15
    return (
        "<b>f̂ so với ngưỡng chi phí</b>"
        + ui.bar("Dự báo biến động VN30F1M", f_bps, vmax, "#2563EB", f"{ui.num(abs(f_bps), 1)} bps")
        + ui.bar("Ngưỡng để vào lệnh (phí + đệm)", thr, vmax, "#9CA3AF", f"{ui.num(thr, 1)} bps")
        + f"<div class='vf-muted'>Chỉ khi f̂ vượt ngưỡng theo một trong hai chiều thì mới có lệnh; "
          f"còn lại là đứng ngoài.</div>"
    )


def _history(d: E.Demo, row: pd.Series) -> pd.DataFrame:
    scope = st.radio("Phạm vi", SCOPES, index=0, horizontal=True, key="sig_scope")
    if scope == SCOPES[0]:
        h = d.table[d.table["day"] == pd.Timestamp(row["day"])]
    else:
        h = d.table
    h = h[h["signal"] != 0]
    if h.empty:
        st.info("Không có tín hiệu MUA/BÁN trong phạm vi này: dự báo biến động luôn nhỏ hơn ngưỡng chi phí.")
        return pd.DataFrame()
    return pd.DataFrame({
        "Thời điểm quyết định": h["dec_ts"].dt.strftime("%d/%m/%Y %H:%M"),
        "Tín hiệu": h["signal"].map({1: "MUA", -1: "BÁN", 0: "—"}),
        "Dự báo F1M (bps)": [ui.num(x, 1) for x in h["f_hat_bps"]],
        "Ngưỡng (bps)": [ui.num(x, 1) for x in h["threshold_bps"]],
        "Giá vào F1M": [ui.num(x, 1) for x in h["entry_price"]],
        "VN30 dự báo": [ui.num(x, 1) for x in h["pred_close"]],
        "VN30 thực tế": [ui.num(x, 1) for x in h["actual_close"]],
    })


def _paper_trades() -> None:
    trades = ui.paper_tables()["trades"]
    with st.expander(f"Các lệnh đã đóng trên tập Test (theo paper): {len(trades)} lệnh"):
        tv = pd.DataFrame({
            "Hướng": trades["dir"].map({1: "Long", -1: "Short"}),
            "Số HĐ": trades["contracts"],
            "Vào": trades["entry_date"],
            "Giá vào": [ui.num(x, 1) for x in trades["entry"]],
            "Ra": trades["exit_date"],
            "Giá ra": [ui.num(x, 1) for x in trades["exit"]],
            "Lãi lỗ": [ui.money(x) for x in trades["pnl"]],
        })
        st.dataframe(tv, hide_index=True, use_container_width=True)
        st.caption("Đọc từ kết quả đã lưu của bước 5 (danh sách lệnh trên tập Test). "
                   "Lãi/lỗ đã trừ phí, thuế và trượt giá.")


def render():
    ui.setup_page()
    try:
        _page()
    except Exception:  # noqa: BLE001
        st.caption("Không dựng được trang Tín hiệu lúc này. Vui lòng thử tải lại trang.")


def _page():
    d = ui.demo()
    ui.sidebar(d)
    tc = d.tc

    st.title("Tín hiệu giao dịch")
    st.caption("Tín hiệu cho hợp đồng tương lai VN30F1M, quy tắc chốt trước: dự báo biến động vượt ngưỡng "
               "chi phí thì vào lệnh, ngược lại đứng ngoài.")

    row, prior, live = pick_decision(d)
    sig = int(row["signal"])
    dec_ts = pd.Timestamp(row["dec_ts"])
    label, color, desc = ui.action_of(sig, prior)
    tag = (ui.pill("Ngoài giai đoạn kiểm định", "#B45309") if bool(row.get("after_test", False))
           else ui.pill("Giai đoạn Test 06–12/2026", "#2563EB"))

    # 3 · hướng giao dịch
    st.subheader("Hướng giao dịch")
    ui.card(
        f"<div class='vf-muted'>Tín hiệu {ui.term('VN30F1M')} cho nến {ui.hhmm(row['Date'])} "
        f"· {ui.dmy(row['Date'])} &nbsp; {tag}</div>"
        f"<div style='margin:.5rem 0 .6rem 0'><span class='vf-badge' style='background:{color}1f; color:{color}'>"
        f"{ui.esc(label)}</span></div>"
        f"<div>{ui.esc(desc)}</div>")
    if live:
        st.caption(f"Dữ liệu live · quyết định lúc {ui.hhmm(dec_ts)} cho nến {ui.hhmm(row['Date'])}.")

    # 4 · giá vào lệnh tham chiếu
    st.subheader("Giá vào lệnh tham chiếu")
    px = row["entry_price"] if np.isfinite(row.get("entry_price", np.nan)) else row["ref_price"]
    k = _contracts(float(px), tc, tc["initial_capital"])
    c1, c2 = st.columns(2)
    c1.metric("Giá vào lệnh VN30F1M", ui.num(px, 1))
    c2.metric("Số hợp đồng ước tính với vốn 100 triệu", k if sig != 0 else 0)
    if sig != 0:
        st.caption("Vào lệnh ở giá mở nến VN30F1M kế tiếp; số hợp đồng làm tròn xuống theo ký quỹ và "
                   "hệ số an toàn. Vị thế đóng ở cuối phiên.")
    else:
        st.caption("Chưa có tín hiệu nên không mở vị thế; số hợp đồng để 0.")

    # 5 · chốt lời / stop-loss / risk-reward
    st.subheader("Chốt lời / Stop-loss / Risk-Reward")
    lv = levels.for_signal(dec_ts, sig)
    if lv:
        c1, c2, c3 = st.columns(3)
        c1.metric("Chốt lời tham khảo", ui.num(lv["tp"], 1))
        c2.metric("Stop-loss tham khảo", ui.num(lv["sl"], 1))
        c3.metric("Risk/reward", ui.num(lv["rr"], 2) if lv["rr"] is not None else "–")
        st.caption("Mức giá do nhóm cung cấp trong results/m2_6_web_demo/muc_giao_dich.csv; "
                   "chiến lược trong paper vẫn đóng vị thế ở cuối phiên.")
    else:
        st.info("Nghiên cứu chưa có chốt lời và stop-loss; vị thế được đóng ở cuối phiên. "
                "Vì vậy tỷ lệ risk/reward không áp dụng. Khi nhóm có quy tắc, chỉ cần xuất "
                "results/m2_6_web_demo/muc_giao_dich.csv là trang này tự hiện các mức giá.")

    # 6 · giải thích tín hiệu
    st.subheader("Giải thích tín hiệu")
    f_bps, thr = float(row["f_hat_bps"]), float(row["threshold_bps"])
    snap = E.snapshot(d, dec_ts)
    rs = E.reasons(snap, f_bps, thr, sig)
    ui.card("<b>Vì sao?</b><ul style='margin:.4rem 0 0 1rem'>"
            + "".join(f"<li>{ui.esc(r)}</li>" for r in rs) + "</ul>")
    ui.card(_bars(row))

    # 7 · lịch sử tín hiệu
    st.subheader("Lịch sử tín hiệu")
    view = _history(d, row)
    if not view.empty:
        st.dataframe(view, hide_index=True, use_container_width=True)

    # 8 · các lệnh đã đóng trên tập Test
    _paper_trades()

    ui.footer()
